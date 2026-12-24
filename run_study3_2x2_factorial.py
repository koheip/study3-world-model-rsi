"""
Study 3 — 2x2 Factorial Controlled Experiment (10 Seeds):
Strict 5% Grounding Budget Enforcement + Separated RNGs (rng_tasks vs rng_selection).

Isolates:
  Factor A (Selection Policy): Random vs. Ensemble Uncertainty
  Factor B (Candidate Pool):   All Candidates vs. WM-Predicted Positives Only

Conditions (all 5% budget = k=102 actual env_true queries/gen, ~4.98% of 2,048):
  - Oracle               (100% env_true queries)
  - WorldModel_Only      (0% env_true queries)
  - Random_All           (5% random from all 2,048 + WM update)
  - Random_Positive      (5% random from WM-predicted positives + WM update)
  - Uncertainty_All      (5% top uncertainty from all 2,048 + WM update)
  - Uncertainty_Positive (5% top uncertainty from WM-predicted positives + WM update)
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
CONDS = [
    "Oracle",
    "WorldModel_Only",
    "Random_All",
    "Random_Positive",
    "Uncertainty_All",
    "Uncertainty_Positive",
]


def exact_sign_flip_p(a, b):
    diff = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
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


def run_cond(cond, base_model, env_true, base_wm, eval_tasks, device, seed, n_gens=8, rollouts_per_gen=2048):
    # Strictly separate task RNG and selection RNG so every condition sees identical tasks per generation
    rng_tasks = np.random.default_rng(seed + 7000)
    rng_sel = np.random.default_rng(seed + 9000)
    torch.manual_seed(seed + 7000)

    model = copy.deepcopy(base_model).to(device)
    wm = copy.deepcopy(base_wm)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)

    k = max(1, int(rollouts_per_gen * 0.05))  # 102 / 2048 = 4.98%
    total_env_queries = 0
    total_transitions = 0
    wm_updates = 0
    policy_updates = 0

    for g in range(1, n_gens + 1):
        gen_tasks = env_true.sample_tasks(rollouts_per_gen, rng_tasks)
        t_t = torch.tensor(gen_tasks, dtype=torch.float32, device=device)
        actions, _ = model.sample_actions(t_t, temperature=0.85, greedy=False)

        if cond == "Oracle":
            y_true = env_true.rollout_batch(gen_tasks, actions)["success"]
            total_env_queries += len(gen_tasks)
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
                if len(pos_idx) > 0:
                    sel_idx = rng_sel.choice(pos_idx, size=min(k, len(pos_idx)), replace=False)
                else:
                    sel_idx = np.array([], dtype=np.int64)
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

            # Strict budget enforcement: ONLY query env_true on sel_idx
            if len(sel_idx) > 0:
                y_true_sel = env_true.rollout_batch(gen_tasks[sel_idx], actions[sel_idx])["success"]
                total_env_queries += len(sel_idx)
                accepted[sel_idx] = y_true_sel

                X_new, Y_new = collect_step_transitions(env_true, gen_tasks[sel_idx], actions[sel_idx])
                total_transitions += len(X_new)
                wm.fit(X_new, Y_new, epochs=4, lr=5e-4, batch_size=256)
                wm_updates += 1

        if int(np.sum(accepted)) >= 16:
            train_epoch(model, gen_tasks[accepted], actions[accepted], opt, device, batch_size=256, epochs=5)
            policy_updates += 1

    return {
        "g8": eval_policy_ar(model, env_true, wm, eval_tasks, device),
        "env_true_queries": total_env_queries,
        "transitions_collected": total_transitions,
        "wm_updates": wm_updates,
        "policy_updates": policy_updates,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda")
    env_true = PlanarPushingEnv(PushingConfig(mu=0.30))
    eval_tasks = env_true.sample_tasks(1000, np.random.default_rng(999))
    all_res = {c: [] for c in CONDS}

    for s_idx, seed in enumerate(SEEDS, 1):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        # Initial world model (300 trajectories in mismatched mu=0.24 env)
        wm_tasks = env_true.sample_tasks(300, rng)
        wm_acts = env_true.generate_noisy_expert_actions(wm_tasks, rng, noise_std=2.5, mu_assumed=0.22)
        X_wm, Y_wm = collect_step_transitions(PlanarPushingEnv(PushingConfig(mu=0.24)), wm_tasks, wm_acts)
        wm = AutoregressiveWorldModel(env_true, n_members=5, device=device, seed=seed)
        wm.fit(X_wm, Y_wm, epochs=25, lr=2e-3, batch_size=256)

        # Initial policy (1,500 noisy expert trajectories)
        init_tasks = env_true.sample_tasks(1500, rng)
        init_acts = env_true.generate_noisy_expert_actions(init_tasks, rng, noise_std=3.2, mu_assumed=0.26)
        base_model = PolicyTransformer().to(device)
        opt = torch.optim.AdamW(base_model.parameters(), lr=1e-3, weight_decay=1e-4)
        train_epoch(base_model, init_tasks, init_acts, opt, device, batch_size=256, epochs=12)

        for c in CONDS:
            all_res[c].append(run_cond(c, base_model, env_true, wm, eval_tasks, device, seed))
        print(f"  Seed {s_idx:2d}/10 ({seed}) done ({time.time() - t0:.1f}s)", flush=True)

    summary = {}
    print("\n=== Study 3 2x2 Factorial 10-Seed Summary (Gen 8) ===", flush=True)
    for c in CONDS:
        ref = [r["g8"]["ref_success"] for r in all_res[c]]
        exp = [r["g8"]["wm_exploit"] for r in all_res[c]]
        q_mean = float(np.mean([r["env_true_queries"] for r in all_res[c]]))
        wm_u = float(np.mean([r["wm_updates"] for r in all_res[c]]))
        pol_u = float(np.mean([r["policy_updates"] for r in all_res[c]]))
        summary[c] = {
            "ref_mean": round(float(np.mean(ref)), 2),
            "ref_std": round(float(np.std(ref, ddof=1)), 2),
            "exp_mean": round(float(np.mean(exp)), 2),
            "exp_std": round(float(np.std(exp, ddof=1)), 2),
            "avg_env_true_queries": round(q_mean, 1),
            "avg_wm_updates": round(wm_u, 2),
            "avg_policy_updates": round(pol_u, 2),
            "per_seed_ref": ref,
            "per_seed_exp": exp,
        }
        s = summary[c]
        print(
            f"  {c:22s} | Ref={s['ref_mean']:5.2f}±{s['ref_std']:4.2f}% | "
            f"Exp={s['exp_mean']:5.2f}±{s['exp_std']:4.2f}% | Queries={s['avg_env_true_queries']:6.1f}",
            flush=True,
        )

    pairs = [
        ("Uncertainty_All", "Random_All"),
        ("Uncertainty_Positive", "Random_Positive"),
        ("Random_Positive", "Random_All"),
        ("Uncertainty_Positive", "Uncertainty_All"),
        ("Uncertainty_All", "WorldModel_Only"),
        ("Random_All", "WorldModel_Only"),
    ]
    tests = {}
    print("\n=== Exact 2^10 Paired Sign-Flip Tests (Ref Success) ===", flush=True)
    for a, b in pairs:
        diff = round(summary[a]["ref_mean"] - summary[b]["ref_mean"], 2)
        p = exact_sign_flip_p(summary[a]["per_seed_ref"], summary[b]["per_seed_ref"])
        key = f"{a} vs {b}"
        tests[key] = {"diff_pt": diff, "p_signflip": p}
        print(f"  {key:42s}: diff={diff:+6.2f}pt | p={p:.5f}", flush=True)

    out_path = ROOT / "study3_2x2_factorial.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "seeds": SEEDS,
                "protocol": {
                    "n_gens": 8,
                    "rollouts_per_gen": 2048,
                    "budget_k_per_gen": 102,
                    "budget_pct": 4.98,
                    "init_wm_trajectories": 300,
                    "init_policy_trajectories": 1500,
                    "strict_env_true_query_enforcement": True,
                    "separated_rng_tasks_and_selection": True,
                },
                "summary": summary,
                "tests": tests,
            },
            f,
            indent=2,
        )

    # Plot
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    x = np.arange(len(CONDS))
    w = 0.36
    labels = [
        "Oracle\n(100%)",
        "WM Only\n(0%)",
        "Random\nAll (5%)",
        "Random\nPos-Only",
        "Uncert.\nAll (5%)",
        "Uncert.\nPos-Only",
    ]
    ax.bar(x - w / 2, [summary[c]["ref_mean"] for c in CONDS], w, yerr=[summary[c]["ref_std"] for c in CONDS], capsize=3, color="#1f77b4", label="Reference Success (%)")
    ax.bar(x + w / 2, [summary[c]["exp_mean"] for c in CONDS], w, yerr=[summary[c]["exp_std"] for c in CONDS], capsize=3, color="#d62728", label="World-Model Exploit (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Study 3 2×2 Factorial (10 Seeds, Strict 5% Query Budget): Selection Policy × Candidate Pool")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_study3_2x2_factorial.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_study3_2x2_factorial.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_path.name} & fig_study3_2x2_factorial.png ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
