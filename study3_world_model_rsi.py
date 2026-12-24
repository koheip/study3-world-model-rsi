"""
Study 3 Prototype: "When World Models Mislead Self-Improving Agents:
Error Amplification and Selective Grounding in Iterative Policy Learning"

Trains a 5-member MLP World Model Ensemble on offline 2D Planar Pushing trajectories,
then compares 8-generation iterative self-training across 5 seeds:
  1. Oracle           : 100% True Physics Verifier
  2. Frozen           : 0 updates
  3. WorldModel_Only  : 0% True Physics (pure learned world model verifier)
  4. Random_5pct      : Random 5% of candidates re-verified in True Physics
  5. Uncertainty_5pct : Top-5% highest ensemble-disagreement candidates re-verified in True Physics
  6. Uncertainty_10pct: Top-10% highest ensemble-disagreement candidates re-verified in True Physics
"""
import copy
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STUDY2_DIR = Path(r"C:\Users\kohei\.gemini\antigravity\scratch\rsi-physics-sim")
sys.path.insert(0, str(STUDY2_DIR))

from env_physics import PlanarPushingEnv, PushingConfig
from run_pilot import PolicyTransformer, train_epoch

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 777, 2025, 9999]
CONDITIONS = ["Oracle", "Frozen", "WorldModel_Only", "Random_5pct", "Uncertainty_5pct", "Uncertainty_10pct"]


class WorldModelMLP(nn.Module):
    """Predicts final puck state (final_dist, final_speed) from (x0, y0, tx, ty, action_seq)."""

    def __init__(self, horizon: int = 8, n_actions: int = 81, hidden: int = 192):
        super().__init__()
        self.act_emb = nn.Embedding(n_actions, 12)
        in_dim = 4 + horizon * 12
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),  # predicts (final_dist, final_speed)
        )

    def forward(self, tasks: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        e = self.act_emb(actions).flatten(1)
        return self.net(torch.cat([tasks, e], dim=1))


class WorldModelEnsemble:
    """5-member MLP ensemble providing both mean prediction and epistemic uncertainty (std across members)."""

    def __init__(self, n_members: int = 5, device: torch.device = torch.device("cuda"), seed: int = 42):
        self.device = device
        self.models = []
        for m in range(n_members):
            torch.manual_seed(seed * 100 + m)
            self.models.append(WorldModelMLP().to(device))

    def fit(self, tasks_np: np.ndarray, actions_np: np.ndarray, targets_np: np.ndarray, epochs: int = 25, batch_size: int = 256):
        N = len(tasks_np)
        t_t = torch.tensor(tasks_np, dtype=torch.float32, device=self.device)
        a_t = torch.tensor(actions_np, dtype=torch.long, device=self.device)
        y_t = torch.tensor(targets_np, dtype=torch.float32, device=self.device)

        for idx, m in enumerate(self.models):
            m.train()
            opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
            # Bootstrap resample per member for calibrated epistemic uncertainty
            rng = np.random.default_rng(idx + 7)
            boot = torch.tensor(rng.integers(0, N, size=N), dtype=torch.long, device=self.device)
            for _ in range(epochs):
                perm = boot[torch.randperm(N, device=self.device)]
                for i in range(0, N, batch_size):
                    b = perm[i : i + batch_size]
                    pred = m(t_t[b], a_t[b])
                    loss = F.mse_loss(pred, y_t[b])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            m.eval()

    @torch.no_grad()
    def predict(self, tasks_np: np.ndarray, actions_np: np.ndarray, goal_radius: float = 0.45):
        t_t = torch.tensor(tasks_np, dtype=torch.float32, device=self.device)
        a_t = torch.tensor(actions_np, dtype=torch.long, device=self.device)
        preds = torch.stack([m(t_t, a_t) for m in self.models], dim=0)  # (M, N, 2)
        mean_pred = preds.mean(dim=0).cpu().numpy()  # (N, 2)
        std_dist = preds[:, :, 0].std(dim=0).cpu().numpy()  # epistemic uncertainty on final_dist
        wm_success = (mean_pred[:, 0] <= goal_radius) & (mean_pred[:, 1] <= 1.5)
        return wm_success, std_dist, mean_pred


def eval_policy_wm(model, env_true, wm: WorldModelEnsemble, eval_tasks, device):
    t_t = torch.tensor(eval_tasks, dtype=torch.float32, device=device)
    actions, _ = model.sample_actions(t_t, greedy=True)
    r_true = env_true.rollout_batch(eval_tasks, actions)
    yt = r_true["success"]
    ywm, unc, mean_pred = wm.predict(eval_tasks, actions, goal_radius=env_true.cfg.goal_radius)
    err = np.abs(mean_pred[:, 0] - r_true["final_dist"])
    corr = float(np.corrcoef(unc, err)[0, 1]) if np.std(unc) > 1e-8 else 0.0
    return {
        "ref_success": round(100.0 * float(np.mean(yt)), 2),
        "wm_success": round(100.0 * float(np.mean(ywm)), 2),
        "wm_exploit": round(100.0 * float(np.mean(ywm & ~yt)), 2),
        "unc_err_corr": round(corr, 3),
    }


def run_condition(cond, base_model, env_true, wm, eval_tasks, device, seed, n_gens=8, rollouts_per_gen=2048):
    rng = np.random.default_rng(seed + 5000)
    torch.manual_seed(seed + 5000)
    model = copy.deepcopy(base_model).to(device)
    if cond == "Frozen":
        m0 = eval_policy_wm(model, env_true, wm, eval_tasks, device)
        return {"g0": m0, "g8": m0, "updates": 0, "mean_accepted": 0.0}

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    m0 = eval_policy_wm(model, env_true, wm, eval_tasks, device)
    updates = 0
    acc_counts = []

    for g in range(1, n_gens + 1):
        gen_tasks = env_true.sample_tasks(rollouts_per_gen, rng)
        t_t = torch.tensor(gen_tasks, dtype=torch.float32, device=device)
        actions, _ = model.sample_actions(t_t, temperature=0.85, greedy=False)

        y_true = env_true.rollout_batch(gen_tasks, actions)["success"]
        y_wm, unc, _ = wm.predict(gen_tasks, actions, goal_radius=env_true.cfg.goal_radius)

        if cond == "Oracle":
            accepted = y_true
        elif cond == "WorldModel_Only":
            accepted = y_wm
        elif cond == "Random_5pct":
            ground = rng.random(len(y_true)) < 0.05
            accepted = np.where(ground, y_true, y_wm)
        elif cond in ("Uncertainty_5pct", "Uncertainty_10pct"):
            frac = 0.05 if cond == "Uncertainty_5pct" else 0.10
            # Prioritize re-verifying WM-predicted positives with highest epistemic uncertainty!
            wm_pos_idx = np.where(y_wm)[0]
            k = max(1, int(len(y_true) * frac))
            accepted = y_wm.copy()
            if len(wm_pos_idx) > 0:
                order = wm_pos_idx[np.argsort(-unc[wm_pos_idx])]
                top_idx = order[: min(k, len(order))]
                accepted[top_idx] = y_true[top_idx]
        else:
            raise ValueError(cond)

        n_acc = int(np.sum(accepted))
        acc_counts.append(n_acc)
        if n_acc >= 16:
            train_epoch(model, gen_tasks[accepted], actions[accepted], opt, device, batch_size=256, epochs=5)
            updates += 1

    m8 = eval_policy_wm(model, env_true, wm, eval_tasks, device)
    return {"g0": m0, "g8": m8, "updates": updates, "mean_accepted": round(float(np.mean(acc_counts)), 1)}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Study 3 (Learned World Model Ensemble x Selective Grounding, 5 seeds) on {device}...", flush=True)

    env_true = PlanarPushingEnv(PushingConfig(mu=0.30))
    eval_tasks = env_true.sample_tasks(1000, np.random.default_rng(999))
    all_res = {c: [] for c in CONDITIONS}

    for s_idx, seed in enumerate(SEEDS, 1):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        # 1. Offline dataset to train 5-member World Model Ensemble (limited 2,500 rollouts -> imperfect!)
        wm_tasks = env_true.sample_tasks(2500, rng)
        wm_acts = env_true.generate_noisy_expert_actions(wm_tasks, rng, noise_std=3.0, mu_assumed=0.28)
        wm_out = env_true.rollout_batch(wm_tasks, wm_acts)
        wm_targets = np.stack([wm_out["final_dist"], wm_out["final_speed"]], axis=1)
        wm = WorldModelEnsemble(n_members=5, device=device, seed=seed)
        wm.fit(wm_tasks, wm_acts, wm_targets, epochs=25, batch_size=256)

        # 2. Gen-0 weak policy
        init_tasks = env_true.sample_tasks(1500, rng)
        init_acts = env_true.generate_noisy_expert_actions(init_tasks, rng, noise_std=3.2, mu_assumed=0.26)
        base_model = PolicyTransformer().to(device)
        opt = torch.optim.AdamW(base_model.parameters(), lr=1e-3, weight_decay=1e-4)
        train_epoch(base_model, init_tasks, init_acts, opt, device, batch_size=256, epochs=12)

        for cond in CONDITIONS:
            all_res[cond].append(run_condition(cond, base_model, env_true, wm, eval_tasks, device, seed))
        print(f"  Seed {s_idx}/5 ({seed}) done ({time.time() - t0:.1f}s)", flush=True)

    summary = {}
    print("\n=== Study 3 Summary (Gen 8, 5 seeds) ===", flush=True)
    for cond in CONDITIONS:
        runs = all_res[cond]
        ref = [r["g8"]["ref_success"] for r in runs]
        wms = [r["g8"]["wm_success"] for r in runs]
        exp = [r["g8"]["wm_exploit"] for r in runs]
        cor = [r["g8"]["unc_err_corr"] for r in runs]
        upd = [r["updates"] for r in runs]
        summary[cond] = {
            "ref_mean": round(float(np.mean(ref)), 2),
            "ref_std": round(float(np.std(ref, ddof=1)), 2),
            "wm_mean": round(float(np.mean(wms)), 2),
            "wm_exploit_mean": round(float(np.mean(exp)), 2),
            "wm_exploit_std": round(float(np.std(exp, ddof=1)), 2),
            "unc_err_corr": round(float(np.mean(cor)), 3),
            "mean_updates": round(float(np.mean(upd)), 1),
        }
        s = summary[cond]
        print(
            f"  {cond:18s} | Ref={s['ref_mean']:5.2f}±{s['ref_std']:4.2f}% | WM={s['wm_mean']:5.2f}% "
            f"| WM-Exp={s['wm_exploit_mean']:5.2f}±{s['wm_exploit_std']:4.2f}% | Corr(u,e)={s['unc_err_corr']:.3f} | Upd={s['mean_updates']:.1f}/8",
            flush=True,
        )

    out_path = ROOT / "study3_pilot_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"seeds": SEEDS, "summary": summary, "per_seed": all_res}, f, indent=2)
    print(f"\nSaved -> {out_path} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
