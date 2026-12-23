# Spend It Right — Day 7 Baseline & First Model Results (Tuning Data Only)

> **Data Discipline:** All models below were trained **strictly on the training split** (`< 2026-08-03 UTC`, seen creators only) and evaluated on the **tuning split** (`2026-08-03` to `< 2026-09-28 UTC`, seen creators only).
> The **final test set** (`2026-09-28` to `2026-11-23 UTC`) and all **50 unseen creators (10%)** remain **100% untouched** until Day 12 freeze.
> Follower counts are **never** used as model inputs.

---

## 1. Influencer Intel (Performance Prediction + 80% Range)

- **Target:** `log((views + 1) / (usual_result + 1))` where `usual_result` = median views of the latest 10 allowed earlier posts (`publishedAt <= t - 7 days`).
- **Training set:** `37,220` posts across `350` seen creators.
- **Tuning set:** `9,225` posts across `346` seen creators.
- **Features:** Allowed history ratios/volatility/trend (`<= t - 7 days`), upload cadence, calendar time, title cues, and 5-fold GroupKFold out-of-fold TF-IDF + Ridge title signal.

| Model | Tuning MAE | Improvement vs Baseline | 95% Bootstrap CI (1,000 creator resamples) | 80% Range Coverage | Avg Range Width |
|---|---:|---:|---:|---:|---:|
| **Baseline (usual result = 0)** | `1.0342` | — | — | `80.04%` | `3.2762` |
| **Ridge regression** | `0.9947` | `+0.0391` | `[+0.0225, +0.0575]` (**Clear win**) | — | — |
| **HistGradientBoosting (MAE + Quantile)** | **`0.9805`** | **`+0.0536`** | **`[+0.0369, +0.0724]` (Clear win)** | **`76.75%`** (in 75–85%) | **`2.9019`** (**11.4% narrower**) |

### MAE Breakdown by Creator Size Quartile (Tuning)
| Quartile | Baseline MAE | HGB MAE | Improvement |
|---|---:|---:|---:|
| `Q1_small` | `1.1815` | `1.1036` | `+0.0779` |
| `Q2_mid_low` | `0.9934` | `0.9513` | `+0.0421` |
| `Q3_mid_high` | `0.9766` | `0.9665` | `+0.0101` |
| `Q4_large` | `0.9844` | `0.9000` | `+0.0844` |

---

## 2. Trend Scout (4-Week Topic Growth Forecasting)

- **Fixed topics:** `60` gaming/tech keyword topics saved in `models/topics.json` (`56–57` eligible with ≥ 10 posts in prior 8 weeks).
- **Training panel:** `2,714` topic-week rows (`2025-07-07` to `2026-07-06`, 53 weeks — target windows end strictly before tuning).
- **Tuning evaluation:** 5 weekly dates (`2026-08-03`, `2026-08-10`, `2026-08-17`, `2026-08-24`, `2026-08-31`; all `+28d` target windows end strictly before final test).

| Method | Avg Hits in Top 10 (out of fastest 20%) |
|---|---:|
| **Random choice baseline** (200 draws) | `2.15 / 10` |
| **Last month's fastest growers baseline** | `2.20 / 10` |
| **Ridge time-series forecaster (ours)** | **`3.20 / 10`** (**Beats both baselines**) |

Per-date hits (ours / last-month / random): `2026-08-03` (`3 / 3 / 2.13`), `2026-08-10` (`4 / 2 / 2.23`), `2026-08-17` (`5 / 2 / 2.06`), `2026-08-24` (`3 / 1 / 2.15`), `2026-08-31` (`1 / 3 / 2.17`).

---

## 3. Campaign Auditor (Planted Anomaly Detection)

- **Protocol:** Exact Appendix procedure (20 random draws × 50 seen creators from `train + tuning`, 378 eligible creators with ≥ 30 posts). In each draw, 10 creators are altered: `3` `spike_5x`, `3` `gap_third`, `4` `topic_swap`.

| Method | Total Caught (out of 10) | `spike_5x` (/3) | `gap_third` (/3) | `topic_swap` (/4) |
|---|---:|---:|---:|---:|
| **Jump baseline** | `1.90 / 10` | `0.55` | `0.60` | `0.75` |
| **Campaign Auditor v1** | `3.15 / 10` | `0.40` | `2.00` | `0.75` |
| **Campaign Auditor v2 (self-calibrated)** | **`4.20 / 10`** | **`0.55`** | **`2.35`** | **`1.30`** |

**Result:** More than **2.2× better than the baseline** (`4.20` vs `1.90`). Gap detection is already strong (`2.35 / 3`); before Day 12 we will focus on lifting **`spike_5x`** and **`topic_swap`** to reach the **6+ / 10** full-points target.

---

## Next Steps (Before Day 12 Freeze)
1. **Upgrade Campaign Auditor** (`spike_5x` + `topic_swap` using tighter semantic embeddings / char n-grams + exact p-value burst test) to push toward `6+ / 10`.
2. **Add LightGBM/hyperparameter tuning & conformal range calibration** for Influencer Intel on tuning data.
3. **Add the LLM baseline script** (ready to run on 200 final-test posts after Day 12 freeze).
4. **Build the Spending Plan optimizer, disagreement-settling LLM layer, and web prototype.**
