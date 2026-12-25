"""
Study 3 — Step 2: 2-Environment Grounding Budget Sweep (0%, 1%, 2.5%, 5%, 100%)
Compares Random_All vs Uncertainty_All across budgets {1%, 2.5%, 5%} on both:
  - 2D Planar Pushing (mu_true=0.30, mu_init_wm=0.24)
  - Nonlinear Pendulum Swing-Up (b_true=0.25, b_init_wm=0.05)
across 5 seeds x 8 generations (separated rng_tasks / rng_sel).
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

STUDY2_DIR = Path(r"C:\Users\kohei\.gemini\antigravity\scratch\rsi-physics-sim")
sys.path.insert(0, str(STUDY2_DIR))

from env_physics import PlanarPushingEnv, PushingConfig, PendulumSwingUpEnv, PendulumConfig
from run_pilot import PolicyTransformer, train_epoch
from study3_autoregressive_wm import collect_step_transitions, AutoregressiveWorldModel, eval_policy_ar
from run_study3_pendulum_2x2 import collect_pendulum_transitions, PendulumAutoregressiveWM, eval_policy_pendulum

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 777, 2025, 9999]
BUDGETS = [0.01, 0.025, 0.05]  # 1% (k=20), 2.5% (k=51), 5% (k=102)


def run_single(env_kind, mode, budget, base_model, env_true, base_wm, eval_tasks, device, seed, n_gens=8, rollouts_per_gen=2048):
    rng_tasks = np.random.default_rng(seed + 7000)
    rng_sel = np.random.default_rng(seed + 9000)
    torch.manual_seed(seed + 7000)

    model = copy.deepcopy(base_model).to(device)
    wm = copy.deepcopy(base_wm)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    k = max(1, int(rollouts_per_gen * budget)) if budget > 0 else 0
    collect_fn = collect_step_transitions if env_kind == "pushing" else collect_pendulum_transitions
    eval_fn = eval_policy_ar if env_kind == "pushing" else eval_policy_pendulum

    for _ in range(1, n_gens + 1):
        gen_tasks = env_true.sample_tasks(rollouts_per_gen, rng_tasks)
        t_t = torch.tensor(gen_tasks, dtype=torch.float32, device=device)
        actions, _ = model.sample_actions(t_t, temperature=0.85, greedy=False)

        if mode == "Oracle":
            accepted = env_true.rollout_batch(gen_tasks, actions)["success"]
        elif mode == "WM_Only":
            accepted, _, _ = wm.rollout_predict(gen_tasks, actions)
        else:
            y_wm, unc, _ = wm.rollout_predict(gen_tasks, actions)
            accepted = y_wm.copy()
            if mode == "Random_All":
                sel_idx = rng_sel.choice(len(gen_tasks), size=k, replace=False)
            elif mode == "Uncertainty_All":
                sel_idx = np.argsort(-unc)[:k]
            else:
                raise ValueError(mode)
            y_true_sel = env_true.rollout_batch(gen_tasks[sel_idx], actions[sel_idx])["success"]
            accepted[sel_idx] = y_true_sel
            X_new, Y_new = collect_fn(env_true, gen_tasks[sel_idx], actions[sel_idx])
            wm.fit(X_new, Y_new, epochs=4, lr=5e-4, batch_size=256)

        if int(np.sum(accepted)) >= 16:
            train_epoch(model, gen_tasks[accepted], actions[accepted], opt, device, batch_size=256, epochs=5)

    return eval_fn(model, env_true, wm, eval_tasks, device)


def run_env(env_kind, device, t0):
    print(f"\n--- Running Budget Sweep: {env_kind.upper()} (5 seeds) ---", flush=True)
    if env_kind == "pushing":
        env_true = PlanarPushingEnv(PushingConfig(mu=0.30))
        env_wm = PlanarPushingEnv(PushingConfig(mu=0.24))
    else:
        env_true = PendulumSwingUpEnv(PendulumConfig(damping=0.25))
        env_wm = PendulumSwingUpEnv(PendulumConfig(damping=0.05))
    eval_tasks = env_true.sample_tasks(1000, np.random.default_rng(999))

    keys = ["WM_Only", "Oracle"] + [f"{m}_{b}" for m in ("Random_All", "Uncertainty_All") for b in BUDGETS]
    res = {k: [] for k in keys}

    for s_idx, seed in enumerate(SEEDS, 1):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        wm_tasks = env_true.sample_tasks(300, rng)
        init_tasks = env_true.sample_tasks(1500, rng)
        if env_kind == "pushing":
            wm_acts = env_true.generate_noisy_expert_actions(wm_tasks, rng, noise_std=2.5, mu_assumed=0.22)
            X_wm, Y_wm = collect_step_transitions(env_wm, wm_tasks, wm_acts)
            wm = AutoregressiveWorldModel(env_true, n_members=5, device=device, seed=seed)
            wm.fit(X_wm, Y_wm, epochs=25, lr=2e-3, batch_size=256)
            init_acts = env_true.generate_noisy_expert_actions(init_tasks, rng, noise_std=3.2, mu_assumed=0.26)
            base_model = PolicyTransformer().to(device)
        else:
            wm_acts = env_true.generate_noisy_expert_actions(wm_tasks, rng, noise_std=2.0, b_assumed=0.10)
            X_wm, Y_wm = collect_pendulum_transitions(env_wm, wm_tasks, wm_acts)
            wm = PendulumAutoregressiveWM(env_true, n_members=5, device=device, seed=seed)
            wm.fit(X_wm, Y_wm, epochs=25, lr=2e-3, batch_size=256)
            init_acts = env_true.generate_noisy_expert_actions(init_tasks, rng, noise_std=2.2, b_assumed=0.18)
            base_model = PolicyTransformer(n_actions=env_true.n_actions, horizon=env_true.cfg.horizon).to(device)

        opt = torch.optim.AdamW(base_model.parameters(), lr=1e-3, weight_decay=1e-4)
        train_epoch(base_model, init_tasks, init_acts, opt, device, batch_size=256, epochs=12)

        res["WM_Only"].append(run_single(env_kind, "WM_Only", 0.0, base_model, env_true, wm, eval_tasks, device, seed))
        res["Oracle"].append(run_single(env_kind, "Oracle", 1.0, base_model, env_true, wm, eval_tasks, device, seed))
        for m in ("Random_All", "Uncertainty_All"):
            for b in BUDGETS:
                res[f"{m}_{b}"].append(run_single(env_kind, m, b, base_model, env_true, wm, eval_tasks, device, seed))
        print(f"  [{env_kind}] Seed {s_idx}/5 ({seed}) done ({time.time() - t0:.1f}s)", flush=True)

    summary = {}
    for k in keys:
        ref = [r["ref_success"] for r in res[k]]
        exp = [r["wm_exploit"] for r in res[k]]
        summary[k] = {
            "ref_mean": round(float(np.mean(ref)), 2),
            "ref_std": round(float(np.std(ref, ddof=1)), 2),
            "exp_mean": round(float(np.mean(exp)), 2),
            "exp_std": round(float(np.std(exp, ddof=1)), 2),
        }
        print(f"  {k:24s} | Ref={summary[k]['ref_mean']:5.2f}±{summary[k]['ref_std']:4.2f}% | Exp={summary[k]['exp_mean']:5.2f}%", flush=True)
    return summary


def main():
    t0 = time.time()
    device = torch.device("cuda")
    out = {
        "seeds": SEEDS,
        "budgets": BUDGETS,
        "pushing": run_env("pushing", device, t0),
        "pendulum": run_env("pendulum", device, t0),
    }
    out_path = ROOT / "study3_budget_sweep.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # 2-panel budget-efficiency figure
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    xs = [0.0, 1.0, 2.5, 5.0]
    for ax, env_k, title in zip(axes, ["pushing", "pendulum"], ["2D Planar Pushing", "Nonlinear Pendulum Swing-Up"]):
        s = out[env_k]
        rand_y = [s["WM_Only"]["ref_mean"]] + [s[f"Random_All_{b}"]["ref_mean"] for b in BUDGETS]
        rand_e = [s["WM_Only"]["ref_std"]] + [s[f"Random_All_{b}"]["ref_std"] for b in BUDGETS]
        unc_y = [s["WM_Only"]["ref_mean"]] + [s[f"Uncertainty_All_{b}"]["ref_mean"] for b in BUDGETS]
        unc_e = [s["WM_Only"]["ref_std"]] + [s[f"Uncertainty_All_{b}"]["ref_std"] for b in BUDGETS]

        ax.errorbar(xs, rand_y, yerr=rand_e, marker="o", capsize=3, lw=2, color="#1f77b4", label="Random_All + WM Update")
        ax.errorbar(xs, unc_y, yerr=unc_e, marker="s", capsize=3, lw=2, color="#ff7f0e", label="Uncertainty_All + WM Update")
        ax.axhline(s["Oracle"]["ref_mean"], ls="--", color="#2ca02c", lw=1.6, label=f"Oracle 100% ({s['Oracle']['ref_mean']:.1f}%)")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Reference-Simulator Trajectory Budget (%)")
        ax.set_ylabel("Reference Success Rate (%)")
        ax.set_xticks(xs)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5, loc="lower right")

    fig.suptitle("Study 3: Grounding Budget Efficiency (0% → 5% vs. 100% Oracle, 5 Seeds)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_study3_budget_sweep.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_study3_budget_sweep.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_path.name} & fig_study3_budget_sweep.png ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
