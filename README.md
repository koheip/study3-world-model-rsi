# Study 3: World-Model Updating & Selection Bias under 5% Grounding Budgets

**Independent Research (In Progress)** — Extending [Study 2 (`rsi-physics-sim`)](https://github.com/koheip/rsi-physics-sim) from fixed-parameter physics mismatch to a **learned 5-MLP autoregressive step-transition World Model Ensemble** under strict 5% true-environment grounding budgets (`816` vs. `16,384` Oracle queries over 8 generations, 10 seeds, separated task/selection RNGs).

![Study 3 2x2 Factorial Results](figures/fig_study3_2x2_factorial.png)

---

## Key Results (2×2 Factorial, 10 Seeds, 2D Planar Pushing, Gen 8)

All ~5% conditions enforce **up to ~5% trajectory selection budgets** (`k=102 / 2,048 = 4.98%` per generation; the reference simulator is invoked *only* on selected indices) with separated `rng_tasks` and `rng_selection`.

| Condition | Candidate Pool | Selection | Ref Success (Gen 8) ↑ | WM-Exploit ↓ | Selected Trajectories (8 Gens) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Oracle** | All | 100% | `50.01 ± 5.51%` | `10.33 ± 3.42%` | `16,384.0` |
| **WorldModel_Only** | — | 0% | `24.62 ± 2.94%` | `20.88 ± 5.09%` | `0.0` |
| **Random_All (~5%)** | All | Random | **`45.68 ± 6.39%`** | `2.90 ± 1.38%` | `816.0` |
| **Random_Positive (~5%)** | WM Positives | Random | `37.27 ± 7.24%` | `2.13 ± 0.85%` | `810.8` |
| **Uncertainty_All (~5%)** | All | Top Ensemble Std | `42.75 ± 6.91%` | `3.34 ± 0.93%` | `816.0` |
| **Uncertainty_Positive (~5%)** | WM Positives | Top Ensemble Std | `39.01 ± 6.51%` | `2.33 ± 0.63%` | `810.8` |

### Exact $2^{10}$ Paired Sign-Flip Permutation Tests (Ref Success, 6-Test Holm Correction)
- **`Random_All` vs. `WorldModel_Only`**: **`+21.06 pt`** (`p = 0.00195`, **`p_holm = 0.01172`**) — updating the world model with ~5% reference-simulator trajectories significantly improves performance over `WorldModel_Only`.
- **`Uncertainty_All` vs. `WorldModel_Only`**: **`+18.13 pt`** (`p = 0.00195`, **`p_holm = 0.01172`**).
- **`Random_Positive` vs. `Random_All`**: `-8.41 pt` (`p = 0.02930`, `p_holm = 0.11719`) — restricting acquisition to predicted-positive candidates was associated with lower reference success rates under both selection strategies, though pairwise differences did not remain statistically significant after Holm correction.
- **`Uncertainty_All` vs. `Random_All`**: `-2.93 pt` (`p = 0.10352`, `p_holm = 0.31055`, n.s.) — once candidate pools are matched, uncertainty sampling did not significantly outperform random sampling in this setting.

---

## Reproduction
```bash
python run_study3_2x2_factorial.py   # 10-seed 2x2 factorial with strict 5% budget (~95s on RTX 4070 Ti)
```
