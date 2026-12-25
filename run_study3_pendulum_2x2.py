"""
Study 3 — Environment 2 (Nonlinear Pendulum Swing-Up) 2x2 Factorial Experiment (10 Seeds):
Up to ~5% reference-simulator trajectory selection budget + separated RNGs (rng_tasks vs rng_selection).

Logs separately per seed:
  - queried_trajectories (actual trajectories evaluated in reference simulator)
  - positive_adopted_count (queried trajectories verified as positive)
  - training_samples_used (total accepted trajectories used for policy updates)
  - wm_updates & policy_updates

Computes:
  - 6 pairwise exact 2^10 paired sign-flip tests with Holm-Bonferroni correction
  - 2x2 factorial contrasts (Positive-Only main effect, Uncertainty main effect, Interaction) with 3-test Holm correction
"""
import copy
import itertools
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

from env_physics import PendulumSwingUpEnv, PendulumConfig
from run_pilot import PolicyTransformer, train_epoch

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 777, 2025, 9999, 1001, 2002, 3003, 4004, 5005]
CONDS = [
    "Oracle",
    "WorldModel_Only",
    "Random_All",
    "Random_Positive",
    "Uncertainty_All",
    "Uncertainty_Positive",
]


def exact_sign_flip_p(diff):
    diff = np.array(diff, dtype=np.float64)
    n = len(diff)
    obs = abs(float(np.mean(diff)))
    if obs < 1e-12:
        return 1.0
    cnt = sum(
        1
        for s in itertools.product([-1.0, 1.0], repeat=n)
        if abs(float(np.mean(diff * np.array(s)))) >= obs - 1e-12
    )
    return round(cnt / (2 ** n), 5)


def holm_bonferroni(p_dict):
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running_max = max(running_max, adj)
        out[k] = round(running_max, 5)
    return out


def collect_pendulum_transitions(env: PendulumSwingUpEnv, tasks: np.ndarray, actions: np.ndarray):
    cfg = env.cfg
    N, H = actions.shape
    theta = tasks[:, 3].astype(np.float64).copy()
    omega = tasks[:, 2].astype(np.float64).copy()
    I = cfg.mass * (cfg.length ** 2)

    xs_in, ys_out = [], []
    for t in range(H):
        tau = env.torque_grid[actions[:, t]]
        th0, om0 = theta.copy(), omega.copy()
        d_th_acc = np.zeros(N, dtype=np.float64)
        sub_dt = cfg.dt / 4.0
        for _ in range(4):
            alpha = (cfg.gravity / cfg.length) * np.sin(theta) + (tau - cfg.damping * omega) / I
            omega = omega + alpha * sub_dt
            d_th_acc += omega * sub_dt
            theta = (theta + omega * sub_dt + np.pi) % (2.0 * np.pi) - np.pi
        xs_in.append(np.stack([np.cos(th0), np.sin(th0), om0, tau], axis=1))
        ys_out.append(np.stack([d_th_acc, omega - om0], axis=1))
    return np.concatenate(xs_in, axis=0).astype(np.float32), np.concatenate(ys_out, axis=0).astype(np.float32)


class PendulumStepMLP(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PendulumAutoregressiveWM:
    def __init__(self, env: PendulumSwingUpEnv, n_members: int = 5, device=torch.device("cuda"), seed: int = 42):
        self.env = env
        self.device = device
        self.torque_grid = torch.tensor(env.torque_grid, dtype=torch.float32, device=device)
        self.models = []
        for m in range(n_members):
            torch.manual_seed(seed * 100 + m)
            self.models.append(PendulumStepMLP().to(device))

    def fit(self, X_np: np.ndarray, Y_np: np.ndarray, epochs: int = 25, lr: float = 2e-3, batch_size: int = 256):
        N = len(X_np)
        X = torch.tensor(X_np, dtype=torch.float32, device=self.device)
        Y = torch.tensor(Y_np, dtype=torch.float32, device=self.device)
        for idx, m in enumerate(self.models):
            m.train()
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            rng = np.random.default_rng(idx + 31)
            boot = torch.tensor(rng.integers(0, N, size=N), dtype=torch.long, device=self.device)
            for _ in range(epochs):
                perm = boot[torch.randperm(N, device=self.device)]
                for i in range(0, N, batch_size):
                    b = perm[i : i + batch_size]
                    loss = F.mse_loss(m(X[b]), Y[b])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            m.eval()

    @torch.no_grad()
    def rollout_predict(self, tasks_np: np.ndarray, actions_np: np.ndarray):
        N, H = actions_np.shape
        act_t = torch.tensor(actions_np, dtype=torch.long, device=self.device)
        tau_all = self.torque_grid[act_t]

        angles, vels = [], []
        for m in self.models:
            theta = torch.tensor(tasks_np[:, 3], dtype=torch.float32, device=self.device)
            omega = torch.tensor(tasks_np[:, 2], dtype=torch.float32, device=self.device)
            for t in range(H):
                inp = torch.stack([torch.cos(theta), torch.sin(theta), omega, tau_all[:, t]], dim=1)
                delta = m(inp)
                theta = torch.remainder(theta + delta[:, 0] + np.pi, 2.0 * np.pi) - np.pi
                omega = omega + delta[:, 1]
            angles.append(torch.abs(theta))
            vels.append(torch.abs(omega))

        ang_t = torch.stack(angles, dim=0)
        vel_t = torch.stack(vels, dim=0)
        mean_ang = ang_t.mean(dim=0).cpu().numpy()
        std_ang = ang_t.std(dim=0).cpu().numpy()
        mean_vel = vel_t.mean(dim=0).cpu().numpy()
        wm_success = (mean_ang <= self.env.cfg.goal_angle) & (mean_vel <= self.env.cfg.goal_vel)
        return wm_success, std_ang, mean_ang


def eval_policy_pendulum(model, env_true, wm: PendulumAutoregressiveWM, eval_tasks, device):
    t_t = torch.tensor(eval_tasks, dtype=torch.float32, device=device)
    actions, _ = model.sample_actions(t_t, greedy=True)
    r_true = env_true.rollout_batch(eval_tasks, actions)
    yt = r_true["success"]
    ywm, unc, mean_ang = wm.rollout_predict(eval_tasks, actions)
    err = np.abs(mean_ang - r_true["final_angle"])
    corr = float(np.corrcoef(unc, err)[0, 1]) if np.std(unc) > 1e-8 else 0.0
    return {
        "ref_success": round(100.0 * float(np.mean(yt)), 2),
        "wm_success": round(100.0 * float(np.mean(ywm)), 2),
        "wm_exploit": round(100.0 * float(np.mean(ywm & ~yt)), 2),
        "unc_err_corr": round(corr, 3),
    }


def run_cond(cond, base_model, env_true, base_wm, eval_tasks, device, seed, n_gens=8, rollouts_per_gen=2048):
    rng_tasks = np.random.default_rng(seed + 7000)
    rng_sel = np.random.default_rng(seed + 9000)
    torch.manual_seed(seed + 7000)

    model = copy.deepcopy(base_model).to(device)
    wm = copy.deepcopy(base_wm)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)

    k = max(1, int(rollouts_per_gen * 0.05))  # 102 / 2048 = 4.98%
    queried_trajs = 0
    positive_adopted = 0
    train_samples_used = 0
    wm_updates = 0
    policy_updates = 0

    for g in range(1, n_gens + 1):
        gen_tasks = env_true.sample_tasks(rollouts_per_gen, rng_tasks)
        t_t = torch.tensor(gen_tasks, dtype=torch.float32, device=device)
        actions, _ = model.sample_actions(t_t, temperature=0.85, greedy=False)

        if cond == "Oracle":
            y_true = env_true.rollout_batch(gen_tasks, actions)["success"]
            queried_trajs += len(gen_tasks)
            positive_adopted += int(np.sum(y_true))
            accepted = y_true
        elif cond == "WorldModel_Only":
            y_wm, _, _ = wm.rollout_predict(gen_tasks, actions)
            accepted = y_wm
        else:
            y_wm, unc, _ = wm.rollout_predict(gen_tasks, actions)
            accepted = y_wm.copy()

            if cond == "Random_All":
                sel_idx = rng_sel.choice(len(gen_tasks), size=k, replace=False)
            elif cond == "Random_Positive":
                pos_idx = np.where(y_wm)[0]
                sel_idx = rng_sel.choice(pos_idx, size=min(k, len(pos_idx)), replace=False) if len(pos_idx) > 0 else np.array([], dtype=np.int64)
            elif cond == "Uncertainty_All":
                sel_idx = np.argsort(-unc)[:k]
            elif cond == "Uncertainty_Positive":
                pos_idx = np.where(y_wm)[0]
                if len(pos_idx) > 0:
                    order = pos_idx[np.argsort(-unc[pos_idx])]
                    sel_idx = order[: min(k, len(order))]
                else:
                    sel_idx = np.array([], dtype=np.int64)
            else:
                raise ValueError(cond)

            if len(sel_idx) > 0:
                y_true_sel = env_true.rollout_batch(gen_tasks[sel_idx], actions[sel_idx])["success"]
                queried_trajs += len(sel_idx)
                positive_adopted += int(np.sum(y_true_sel))
                accepted[sel_idx] = y_true_sel

                X_new, Y_new = collect_pendulum_transitions(env_true, gen_tasks[sel_idx], actions[sel_idx])
                wm.fit(X_new, Y_new, epochs=4, lr=5e-4, batch_size=256)
                wm_updates += 1

        n_acc = int(np.sum(accepted))
        if n_acc >= 16:
            train_epoch(model, gen_tasks[accepted], actions[accepted], opt, device, batch_size=256, epochs=5)
            train_samples_used += n_acc
            policy_updates += 1

    return {
        "g8": eval_policy_pendulum(model, env_true, wm, eval_tasks, device),
        "queried_trajectories": queried_trajs,
        "positive_adopted_count": positive_adopted,
        "training_samples_used": train_samples_used,
        "wm_updates": wm_updates,
        "policy_updates": policy_updates,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda")
    env_true = PendulumSwingUpEnv(PendulumConfig(damping=0.25))
    env_init_wm = PendulumSwingUpEnv(PendulumConfig(damping=0.05))
    eval_tasks = env_true.sample_tasks(1000, np.random.default_rng(999))
    all_res = {c: [] for c in CONDS}

    for s_idx, seed in enumerate(SEEDS, 1):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        # Initial world model (300 trajectories in mismatched damping=0.05 env)
        wm_tasks = env_true.sample_tasks(300, rng)
        wm_acts = env_true.generate_noisy_expert_actions(wm_tasks, rng, noise_std=2.0, b_assumed=0.10)
        X_wm, Y_wm = collect_pendulum_transitions(env_init_wm, wm_tasks, wm_acts)
        wm = PendulumAutoregressiveWM(env_true, n_members=5, device=device, seed=seed)
        wm.fit(X_wm, Y_wm, epochs=25, lr=2e-3, batch_size=256)

        # Initial policy (1,500 noisy expert trajectories)
        init_tasks = env_true.sample_tasks(1500, rng)
        init_acts = env_true.generate_noisy_expert_actions(init_tasks, rng, noise_std=2.2, b_assumed=0.18)
        base_model = PolicyTransformer(n_actions=env_true.n_actions, horizon=env_true.cfg.horizon).to(device)
        opt = torch.optim.AdamW(base_model.parameters(), lr=1e-3, weight_decay=1e-4)
        train_epoch(base_model, init_tasks, init_acts, opt, device, batch_size=256, epochs=12)

        for c in CONDS:
            all_res[c].append(run_cond(c, base_model, env_true, wm, eval_tasks, device, seed))
        print(f"  Seed {s_idx:2d}/10 ({seed}) done ({time.time() - t0:.1f}s)", flush=True)

    summary = {}
    print("\n=== Study 3 Pendulum 2x2 Factorial 10-Seed Summary (Gen 8) ===", flush=True)
    for c in CONDS:
        ref = [r["g8"]["ref_success"] for r in all_res[c]]
        exp = [r["g8"]["wm_exploit"] for r in all_res[c]]
        summary[c] = {
            "ref_mean": round(float(np.mean(ref)), 2),
            "ref_std": round(float(np.std(ref, ddof=1)), 2),
            "exp_mean": round(float(np.mean(exp)), 2),
            "exp_std": round(float(np.std(exp, ddof=1)), 2),
            "avg_queried_trajectories": round(float(np.mean([r["queried_trajectories"] for r in all_res[c]])), 1),
            "avg_positive_adopted": round(float(np.mean([r["positive_adopted_count"] for r in all_res[c]])), 1),
            "avg_training_samples": round(float(np.mean([r["training_samples_used"] for r in all_res[c]])), 1),
            "avg_wm_updates": round(float(np.mean([r["wm_updates"] for r in all_res[c]])), 2),
            "avg_policy_updates": round(float(np.mean([r["policy_updates"] for r in all_res[c]])), 2),
            "per_seed_ref": ref,
            "per_seed_exp": exp,
        }
        s = summary[c]
        print(
            f"  {c:22s} | Ref={s['ref_mean']:5.2f}±{s['ref_std']:4.2f}% | "
            f"Exp={s['exp_mean']:5.2f}±{s['exp_std']:4.2f}% | Q={s['avg_queried_trajectories']:6.1f} | "
            f"Pos={s['avg_positive_adopted']:6.1f} | Train={s['avg_training_samples']:7.1f}",
            flush=True,
        )

    # 6 Pairwise tests + Holm
    pairs = [
        ("Random_All", "WorldModel_Only"),
        ("Uncertainty_All", "WorldModel_Only"),
        ("Random_Positive", "Random_All"),
        ("Uncertainty_Positive", "Uncertainty_All"),
        ("Uncertainty_All", "Random_All"),
        ("Uncertainty_Positive", "Random_Positive"),
    ]
    raw_p = {}
    pair_tests = {}
    for a, b in pairs:
        k_t = f"{a} vs {b}"
        diff_arr = np.array(summary[a]["per_seed_ref"]) - np.array(summary[b]["per_seed_ref"])
        p = exact_sign_flip_p(diff_arr)
        raw_p[k_t] = p
        pair_tests[k_t] = {"diff_pt": round(float(np.mean(diff_arr)), 2), "p_raw": p}
    holm_p = holm_bonferroni(raw_p)
    for k_t in pair_tests:
        pair_tests[k_t]["p_holm"] = holm_p[k_t]

    # 2x2 Factorial contrasts (main effects & interaction) + 3-test Holm
    ra = np.array(summary["Random_All"]["per_seed_ref"])
    rp = np.array(summary["Random_Positive"]["per_seed_ref"])
    ua = np.array(summary["Uncertainty_All"]["per_seed_ref"])
    up = np.array(summary["Uncertainty_Positive"]["per_seed_ref"])
    contrasts_diff = {
        "MainEffect_PositiveOnly": 0.5 * ((rp - ra) + (up - ua)),
        "MainEffect_Uncertainty": 0.5 * ((ua - ra) + (up - rp)),
        "Interaction_Unc_x_Pos": (up - ua) - (rp - ra),
    }
    raw_fc = {k_c: exact_sign_flip_p(v_c) for k_c, v_c in contrasts_diff.items()}
    holm_fc = holm_bonferroni(raw_fc)
    factorial_tests = {
        k_c: {
            "effect_pt": round(float(np.mean(contrasts_diff[k_c])), 2),
            "p_raw": raw_fc[k_c],
            "p_holm": holm_fc[k_c],
        }
        for k_c in contrasts_diff
    }

    print("\n=== 2x2 Factorial Contrasts (3-Test Holm) ===", flush=True)
    for k_c, v_c in factorial_tests.items():
        print(f"  {k_c:26s}: effect={v_c['effect_pt']:+6.2f}pt | p_raw={v_c['p_raw']:.5f} | p_holm={v_c['p_holm']:.5f}", flush=True)

    print("\n=== 6 Pairwise Sign-Flip Tests (6-Test Holm) ===", flush=True)
    for k_t, v_t in pair_tests.items():
        print(f"  {k_t:40s}: diff={v_t['diff_pt']:+6.2f}pt | p_raw={v_t['p_raw']:.5f} | p_holm={v_t['p_holm']:.5f}", flush=True)

    out_path = ROOT / "study3_pendulum_2x2_factorial.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "env": "Nonlinear Pendulum Swing-Up (b_true=0.25, b_init_wm=0.05)",
                "seeds": SEEDS,
                "summary": summary,
                "factorial_tests": factorial_tests,
                "pairwise_tests": pair_tests,
            },
            f,
            indent=2,
        )

    # Plot
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    x = np.arange(len(CONDS))
    w = 0.36
    labels = ["Oracle\n(100%)", "WM Only\n(0%)", "Random\nAll (~5%)", "Random\nPos-Only", "Uncert.\nAll (~5%)", "Uncert.\nPos-Only"]
    ax.bar(x - w / 2, [summary[c]["ref_mean"] for c in CONDS], w, yerr=[summary[c]["ref_std"] for c in CONDS], capsize=3, color="#1f77b4", label="Reference Success (%)")
    ax.bar(x + w / 2, [summary[c]["exp_mean"] for c in CONDS], w, yerr=[summary[c]["exp_std"] for c in CONDS], capsize=3, color="#d62728", label="World-Model Exploit (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Study 3 — Pendulum 2×2 Factorial (10 Seeds, ~5% Trajectory Budget)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_study3_pendulum_2x2.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_study3_pendulum_2x2.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_path.name} & fig_study3_pendulum_2x2.png ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
