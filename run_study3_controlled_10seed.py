"""
Study 3 Controlled 10-Seed Comparison:
Isolates BOTH:
  (1) World-Model Updating vs. Filtering-Only (Unc5pct_WMUpdate vs Uncertainty_5pct)
  (2) Uncertainty-Selected vs. Random-Selected World-Model Updating (Unc5pct_WMUpdate vs Random5pct_WMUpdate)
Computes exact 2^10 paired sign-flip permutation p-values and generates publication figure.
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

STUDY2_DIR = Path(r"C:\Users\kohei\.gemini\antigravity\scratch\rsi-physics-sim")
sys.path.insert(0, str(STUDY2_DIR))

from env_physics import PlanarPushingEnv, PushingConfig
from run_pilot import PolicyTransformer, train_epoch
from study3_autoregressive_wm import (
    collect_step_transitions,
    AutoregressiveWorldModel,
    eval_policy_ar,
)

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 777, 2025, 9999, 1001, 2002, 3003, 4004, 5005]
CONDS = ["Oracle", "Frozen", "WorldModel_Only", "Random_5pct_Filter", "Random_5pct_WMUpdate", "Unc_5pct_WMUpdate"]


def exact_sign_flip_p(a, b):
    diff = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    n = len(diff)
    obs = abs(float(np.mean(diff)))
    if obs < 1e-12:
        return 1.0
    cnt = sum(1 for s in itertools.product([-1.0, 1.0], repeat=n) if abs(float(np.mean(diff * np.array(s)))) >= obs - 1e-12)
    return round(cnt / (2 ** n), 5)


def run_cond(cond, base_model, env_true, base_wm, eval_tasks, device, seed, n_gens=8, rollouts_per_gen=2048):
    rng = np.random.default_rng(seed + 7000)
    torch.manual_seed(seed + 7000)
    model = copy.deepcopy(base_model).to(device)
    wm = copy.deepcopy(base_wm)

    if cond == "Frozen":
        m0 = eval_policy_ar(model, env_true, wm, eval_tasks, device)
        return {"g8": m0, "updates": 0}

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    updates = 0
    k = max(1, int(rollouts_per_gen * 0.05))  # exact 5% budget = 102 rollouts/gen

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
        elif cond in ("Random_5pct_Filter", "Random_5pct_WMUpdate"):
            idx = rng.choice(len(y_true), size=k, replace=False)
            accepted = y_wm.copy()
            accepted[idx] = y_true[idx]
            if cond == "Random_5pct_WMUpdate":
                X_new, Y_new = collect_step_transitions(env_true, gen_tasks[idx], actions[idx])
                wm.fit(X_new, Y_new, epochs=4, lr=5e-4, batch_size=256)
        elif cond == "Unc_5pct_WMUpdate":
            wm_pos_idx = np.where(y_wm)[0]
            accepted = y_wm.copy()
            if len(wm_pos_idx) > 0:
                order = wm_pos_idx[np.argsort(-unc[wm_pos_idx])]
                top_idx = order[: min(k, len(order))]
                accepted[top_idx] = y_true[top_idx]
                X_new, Y_new = collect_step_transitions(env_true, gen_tasks[top_idx], actions[top_idx])
                wm.fit(X_new, Y_new, epochs=4, lr=5e-4, batch_size=256)
        else:
            raise ValueError(cond)

        if int(np.sum(accepted)) >= 16:
            train_epoch(model, gen_tasks[accepted], actions[accepted], opt, device, batch_size=256, epochs=5)
            updates += 1

    return {"g8": eval_policy_ar(model, env_true, wm, eval_tasks, device), "updates": updates}


def main():
    t0 = time.time()
    device = torch.device("cuda")
    env_true = PlanarPushingEnv(PushingConfig(mu=0.30))
    eval_tasks = env_true.sample_tasks(1000, np.random.default_rng(999))
    all_res = {c: [] for c in CONDS}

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

        for c in CONDS:
            all_res[c].append(run_cond(c, base_model, env_true, wm, eval_tasks, device, seed))
        print(f"  Seed {s_idx:2d}/10 ({seed}) done ({time.time() - t0:.1f}s)", flush=True)

    summary = {}
    print("\n=== Study 3 Controlled 10-Seed Summary (Gen 8) ===", flush=True)
    for c in CONDS:
        ref = [r["g8"]["ref_success"] for r in all_res[c]]
        exp = [r["g8"]["wm_exploit"] for r in all_res[c]]
        summary[c] = {
            "ref_mean": round(float(np.mean(ref)), 2),
            "ref_std": round(float(np.std(ref, ddof=1)), 2),
            "exp_mean": round(float(np.mean(exp)), 2),
            "exp_std": round(float(np.std(exp, ddof=1)), 2),
            "per_seed_ref": ref,
            "per_seed_exp": exp,
        }
        s = summary[c]
        print(f"  {c:22s} | Ref={s['ref_mean']:5.2f}±{s['ref_std']:4.2f}% | WM-Exp={s['exp_mean']:5.2f}±{s['exp_std']:4.2f}%", flush=True)

    tests = {
        "Unc_WMUpd vs WM_Only (Ref)": {
            "diff": round(summary["Unc_5pct_WMUpdate"]["ref_mean"] - summary["WorldModel_Only"]["ref_mean"], 2),
            "p_signflip": exact_sign_flip_p(summary["Unc_5pct_WMUpdate"]["per_seed_ref"], summary["WorldModel_Only"]["per_seed_ref"]),
        },
        "Rand_WMUpd vs Rand_Filter (Ref)": {
            "diff": round(summary["Random_5pct_WMUpdate"]["ref_mean"] - summary["Random_5pct_Filter"]["ref_mean"], 2),
            "p_signflip": exact_sign_flip_p(summary["Random_5pct_WMUpdate"]["per_seed_ref"], summary["Random_5pct_Filter"]["per_seed_ref"]),
        },
        "Unc_WMUpd vs Rand_WMUpd (Ref)": {
            "diff": round(summary["Unc_5pct_WMUpdate"]["ref_mean"] - summary["Random_5pct_WMUpdate"]["ref_mean"], 2),
            "p_signflip": exact_sign_flip_p(summary["Unc_5pct_WMUpdate"]["per_seed_ref"], summary["Random_5pct_WMUpdate"]["per_seed_ref"]),
        },
        "Unc_WMUpd vs Rand_WMUpd (Exp)": {
            "diff": round(summary["Unc_5pct_WMUpdate"]["exp_mean"] - summary["Random_5pct_WMUpdate"]["exp_mean"], 2),
            "p_signflip": exact_sign_flip_p(summary["Unc_5pct_WMUpdate"]["per_seed_exp"], summary["Random_5pct_WMUpdate"]["per_seed_exp"]),
        },
    }
    print("\n=== Exact 2^10 Paired Sign-Flip Tests ===", flush=True)
    for k_t, v_t in tests.items():
        print(f"  {k_t:34s}: diff={v_t['diff']:+6.2f}pt | p={v_t['p_signflip']:.5f}", flush=True)

    out_path = ROOT / "study3_10seed_controlled.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"seeds": SEEDS, "summary": summary, "tests": tests}, f, indent=2)

    # Plot
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    x = np.arange(len(CONDS)); w = 0.36
    short = ["Oracle\n(100%)", "Frozen\n(0%)", "WM Only\n(0%)", "Rand 5%\nFilter", "Rand 5%\nWM-Upd", "Unc 5%\nWM-Upd"]
    ax.bar(x - w/2, [summary[c]["ref_mean"] for c in CONDS], w, yerr=[summary[c]["ref_std"] for c in CONDS], capsize=3, color="#1f77b4", label="Reference Success (%)")
    ax.bar(x + w/2, [summary[c]["exp_mean"] for c in CONDS], w, yerr=[summary[c]["exp_std"] for c in CONDS], capsize=3, color="#d62728", label="World-Model Exploit (%)")
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=9)
    ax.set_ylabel("Rate (%)"); ax.set_title("Study 3 (10 Seeds): World-Model Updating vs. Filtering-Only under 5% Grounding Budget")
    ax.grid(axis="y", alpha=0.25); ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_study3_selective_grounding.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_study3_selective_grounding.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved JSON & Figure ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
