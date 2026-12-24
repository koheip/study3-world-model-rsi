"""
Study 3 v2: Autoregressive Step-by-Step Transition World Model Ensemble x Selective Grounding!
Each of 5 MLP ensemble members learns the single-step dynamics:
    (vx_t, vy_t, fx_t, fy_t) -> (dx_t, dy_t, dvx_t, dvy_t)
and rolls out autoregressively over H=8 control steps, yielding calibrated multi-step epistemic uncertainty.

Compares 6 conditions across 5 seeds x 8 generations:
  1. Oracle             : 100% True Physics Verifier
  2. Frozen             : 0 updates
  3. WorldModel_Only    : 0% True Physics (fixed learned autoregressive WM)
  4. Random_5pct        : Random 5% re-verified in True Physics
  5. Uncertainty_5pct   : Top-5% highest multi-step uncertainty WM-positives re-verified
  6. Unc5pct_WMUpdate   : Top-5% re-verified AND used to fine-tune the World Model each generation!
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STUDY2_DIR = Path(r"C:\Users\kohei\.gemini\antigravity\scratch\rsi-physics-sim")
sys.path.insert(0, str(STUDY2_DIR))

from env_physics import PlanarPushingEnv, PushingConfig
from run_pilot import PolicyTransformer, train_epoch

ROOT = Path(__file__).resolve().parent
SEEDS = [42, 123, 777, 2025, 9999]
CONDITIONS = ["Oracle", "Frozen", "WorldModel_Only", "Random_5pct", "Uncertainty_5pct", "Unc5pct_WMUpdate"]


def collect_step_transitions(env: PlanarPushingEnv, tasks: np.ndarray, actions: np.ndarray):
    """Collect exact single-step (vx, vy, fx, fy) -> (dx, dy, dvx, dvy) transitions."""
    cfg = env.cfg
    N, H = actions.shape
    x = tasks[:, 0].astype(np.float64).copy()
    y = tasks[:, 1].astype(np.float64).copy()
    vx = np.zeros(N, dtype=np.float64)
    vy = np.zeros(N, dtype=np.float64)
    f_c = cfg.mu * cfg.mass * cfg.gravity

    xs_in, ys_out = [], []
    for t in range(H):
        fx, fy = env.decode_action(actions[:, t])
        x0, y0, vx0, vy0 = x.copy(), y.copy(), vx.copy(), vy.copy()
        sub_dt = cfg.dt / 4.0
        for _ in range(4):
            sp = np.hypot(vx, vy)
            moving = sp > 1e-4
            fm = np.hypot(fx, fy)
            fric_x = np.where(moving, -f_c * (vx / np.maximum(sp, 1e-8)), 0.0)
            fric_y = np.where(moving, -f_c * (vy / np.maximum(sp, 1e-8)), 0.0)
            nfx = np.where(moving, fx + fric_x - cfg.drag * vx, np.where(fm > f_c, fx * (1.0 - f_c / np.maximum(fm, 1e-8)), 0.0))
            nfy = np.where(moving, fy + fric_y - cfg.drag * vy, np.where(fm > f_c, fy * (1.0 - f_c / np.maximum(fm, 1e-8)), 0.0))
            vx_n = vx + (nfx / cfg.mass) * sub_dt
            vy_n = vy + (nfy / cfg.mass) * sub_dt
            stopped = moving & ((vx * vx_n + vy * vy_n) < 0.0) & (fm <= f_c)
            vx = np.where(stopped, 0.0, vx_n)
            vy = np.where(stopped, 0.0, vy_n)
            x += vx * sub_dt
            y += vy * sub_dt
        xs_in.append(np.stack([vx0, vy0, fx, fy], axis=1))
        ys_out.append(np.stack([x - x0, y - y0, vx - vx0, vy - vy0], axis=1))
    return np.concatenate(xs_in, axis=0).astype(np.float32), np.concatenate(ys_out, axis=0).astype(np.float32)


class StepDynamicsMLP(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AutoregressiveWorldModel:
    """5-member autoregressive step-transition MLP ensemble."""

    def __init__(self, env: PlanarPushingEnv, n_members: int = 5, device: torch.device = torch.device("cuda"), seed: int = 42):
        self.env = env
        self.device = device
        self.force_grid = torch.tensor(env.force_grid, dtype=torch.float32, device=device)
        self.n_bins = env.cfg.n_bins
        self.models = []
        for m in range(n_members):
            torch.manual_seed(seed * 100 + m)
            self.models.append(StepDynamicsMLP().to(device))

    def fit(self, X_np: np.ndarray, Y_np: np.ndarray, epochs: int = 20, lr: float = 2e-3, batch_size: int = 512):
        N = len(X_np)
        X = torch.tensor(X_np, dtype=torch.float32, device=self.device)
        Y = torch.tensor(Y_np, dtype=torch.float32, device=self.device)
        for idx, m in enumerate(self.models):
            m.train()
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            rng = np.random.default_rng(idx + 17)
            boot = torch.tensor(rng.integers(0, N, size=N), dtype=torch.long, device=self.device)
            for _ in range(epochs):
                perm = boot[torch.randperm(N, device=self.device)]
                for i in range(0, N, batch_size):
                    b = perm[i : i + batch_size]
                    loss = F.mse_loss(m(X[b]), Y[b])
                    opt.zero_grad(); loss.backward(); opt.step()
            m.eval()

    @torch.no_grad()
    def rollout_predict(self, tasks_np: np.ndarray, actions_np: np.ndarray):
        N, H = actions_np.shape
        act_t = torch.tensor(actions_np, dtype=torch.long, device=self.device)
        fx_all = self.force_grid[act_t // self.n_bins]
        fy_all = self.force_grid[act_t % self.n_bins]
        tx = torch.tensor(tasks_np[:, 2], dtype=torch.float32, device=self.device)
        ty = torch.tensor(tasks_np[:, 3], dtype=torch.float32, device=self.device)

        dists, speeds = [], []
        for m in self.models:
            x = torch.tensor(tasks_np[:, 0], dtype=torch.float32, device=self.device)
            y = torch.tensor(tasks_np[:, 1], dtype=torch.float32, device=self.device)
            vx = torch.zeros(N, dtype=torch.float32, device=self.device)
            vy = torch.zeros(N, dtype=torch.float32, device=self.device)
            for t in range(H):
                inp = torch.stack([vx, vy, fx_all[:, t], fy_all[:, t]], dim=1)
                delta = m(inp)
                x = x + delta[:, 0]
                y = y + delta[:, 1]
                vx = vx + delta[:, 2]
                vy = vy + delta[:, 3]
            dists.append(torch.hypot(x - tx, y - ty))
            speeds.append(torch.hypot(vx, vy))

        dists_t = torch.stack(dists, dim=0)   # (M, N)
        speeds_t = torch.stack(speeds, dim=0) # (M, N)
        mean_dist = dists_t.mean(dim=0).cpu().numpy()
        std_dist = dists_t.std(dim=0).cpu().numpy()
        mean_speed = speeds_t.mean(dim=0).cpu().numpy()
        wm_success = (mean_dist <= self.env.cfg.goal_radius) & (mean_speed <= 1.5)
        return wm_success, std_dist, mean_dist


def eval_policy_ar(model, env_true, wm: AutoregressiveWorldModel, eval_tasks, device):
    t_t = torch.tensor(eval_tasks, dtype=torch.float32, device=device)
    actions, _ = model.sample_actions(t_t, greedy=True)
    r_true = env_true.rollout_batch(eval_tasks, actions)
    yt = r_true["success"]
    ywm, unc, mean_dist = wm.rollout_predict(eval_tasks, actions)
    err = np.abs(mean_dist - r_true["final_dist"])
    corr = float(np.corrcoef(unc, err)[0, 1]) if np.std(unc) > 1e-8 else 0.0
    return {
        "ref_success": round(100.0 * float(np.mean(yt)), 2),
        "wm_success": round(100.0 * float(np.mean(ywm)), 2),
        "wm_exploit": round(100.0 * float(np.mean(ywm & ~yt)), 2),
        "unc_err_corr": round(corr, 3),
    }


def run_cond(cond, base_model, env_true, base_wm, eval_tasks, device, seed, n_gens=8, rollouts_per_gen=2048):
    rng = np.random.default_rng(seed + 6000)
    torch.manual_seed(seed + 6000)
    model = copy.deepcopy(base_model).to(device)
    wm = copy.deepcopy(base_wm)

    if cond == "Frozen":
        m0 = eval_policy_ar(model, env_true, wm, eval_tasks, device)
        return {"g0": m0, "g8": m0, "updates": 0}

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    m0 = eval_policy_ar(model, env_true, wm, eval_tasks, device)
    updates = 0

    for g in range(1, n_gens + 1):
        gen_tasks = env_true.sample_tasks(rollouts_per_gen, rng)
        t_t = torch.tensor(gen_tasks, dtype=torch.float32, device=device)
        actions, _ = model.sample_actions(t_t, temperature=0.85, greedy=False)

        y_true = env_true.rollout_batch(gen_tasks, actions)["success"]
        y_wm, unc, _ = wm.rollout_predict(gen_tasks, actions)

        if cond == "Oracle":
            accepted = y_true
        elif cond == "WorldModel_Only":
            accepted = y_wm
        elif cond == "Random_5pct":
            ground = rng.random(len(y_true)) < 0.05
            accepted = np.where(ground, y_true, y_wm)
        elif cond in ("Uncertainty_5pct", "Unc5pct_WMUpdate"):
            wm_pos_idx = np.where(y_wm)[0]
            k = max(1, int(len(y_true) * 0.05))
            accepted = y_wm.copy()
            if len(wm_pos_idx) > 0:
                order = wm_pos_idx[np.argsort(-unc[wm_pos_idx])]
                top_idx = order[: min(k, len(order))]
                accepted[top_idx] = y_true[top_idx]
                if cond == "Unc5pct_WMUpdate":
                    X_new, Y_new = collect_step_transitions(env_true, gen_tasks[top_idx], actions[top_idx])
                    wm.fit(X_new, Y_new, epochs=4, lr=5e-4, batch_size=256)
        else:
            raise ValueError(cond)

        if int(np.sum(accepted)) >= 16:
            train_epoch(model, gen_tasks[accepted], actions[accepted], opt, device, batch_size=256, epochs=5)
            updates += 1

    m8 = eval_policy_ar(model, env_true, wm, eval_tasks, device)
    return {"g0": m0, "g8": m8, "updates": updates}


def main():
    t0 = time.time()
    device = torch.device("cuda")
    print("Running Study 3 v2 (Autoregressive Step-Transition WM Ensemble, 5 seeds)...", flush=True)

    env_true = PlanarPushingEnv(PushingConfig(mu=0.30))
    # Train WM on slightly biased / scarce offline data (only 300 trajectories, low-force regime -> OOD errors!)
    eval_tasks = env_true.sample_tasks(1000, np.random.default_rng(999))
    all_res = {c: [] for c in CONDITIONS}

    for s_idx, seed in enumerate(SEEDS, 1):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        wm_tasks = env_true.sample_tasks(300, rng)
        wm_acts = env_true.generate_noisy_expert_actions(wm_tasks, rng, noise_std=2.5, mu_assumed=0.22)
        X_wm, Y_wm = collect_step_transitions(PlanarPushingEnv(PushingConfig(mu=0.24)), wm_tasks, wm_acts)
        wm = AutoregressiveWorldModel(env_true, n_members=5, device=device, seed=seed)
        wm.fit(X_wm, Y_wm, epochs=25, lr=2e-3, batch_size=256)

        init_tasks = env_true.sample_tasks(1500, rng)
        init_acts = env_true.generate_noisy_expert_actions(init_tasks, rng, noise_std=3.2, mu_assumed=0.26)
        base_model = PolicyTransformer().to(device)
        opt = torch.optim.AdamW(base_model.parameters(), lr=1e-3, weight_decay=1e-4)
        train_epoch(base_model, init_tasks, init_acts, opt, device, batch_size=256, epochs=12)

        for cond in CONDITIONS:
            all_res[cond].append(run_cond(cond, base_model, env_true, wm, eval_tasks, device, seed))
        print(f"  Seed {s_idx}/5 ({seed}) done ({time.time() - t0:.1f}s)", flush=True)

    summary = {}
    print("\n=== Study 3 v2 Summary (Autoregressive WM, Gen 8, 5 seeds) ===", flush=True)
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
            "unc_err_corr": round(float(np.mean(cor)), 3),
            "mean_updates": round(float(np.mean(upd)), 1),
        }
        s = summary[cond]
        print(
            f"  {cond:18s} | Ref={s['ref_mean']:5.2f}±{s['ref_std']:4.2f}% | WM={s['wm_mean']:5.2f}% "
            f"| WM-Exp={s['wm_exploit_mean']:5.2f}% | Corr(u,e)={s['unc_err_corr']:.3f} | Upd={s['mean_updates']:.1f}/8",
            flush=True,
        )

    out_path = ROOT / "study3_v2_ar_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"seeds": SEEDS, "summary": summary, "per_seed": all_res}, f, indent=2)
    print(f"\nSaved -> {out_path} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
