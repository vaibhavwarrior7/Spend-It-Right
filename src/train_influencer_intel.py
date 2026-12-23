"""Train Influencer Intel models and compare against the usual-result baseline on TUNING data.

STRICT RULES:
- Trains ONLY on seen creators in TRAIN (< 2026-08-03 UTC).
- Evaluates ONLY on seen creators in TUNING (2026-08-03 to < 2026-09-28 UTC).
- NEVER touches FINAL_TEST or the 50 unseen creators.
- Computes 1,000 creator-level bootstrap resamples for the 95% CI of MAE improvement.
- Saves trained model bundle to models/influencer_intel.joblib and metrics to results/influencer_intel_tuning.json.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLS, RANDOM_SEED, build_post_features, load_data


def bootstrap_mae_diff(df, col_model, col_base=None, n_boot=1000, seed=RANDOM_SEED):
    """Return mean (base_mae - model_mae) and 95% CI resampling creators."""
    rng = np.random.default_rng(seed)
    groups = []
    for cid, g in df.groupby("creator_id"):
        y = g["target"].to_numpy()
        p_m = g[col_model].to_numpy()
        p_b = g[col_base].to_numpy() if col_base else np.zeros_like(y)
        err_m = np.abs(y - p_m)
        err_b = np.abs(y - p_b)
        groups.append((len(y), err_b.sum(), err_m.sum()))
    arr = np.array(groups, dtype=float)
    n_c = len(arr)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_c, size=n_c)
        tot_n = arr[idx, 0].sum()
        diffs[b] = (arr[idx, 1].sum() - arr[idx, 2].sum()) / tot_n
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    _, posts, _ = load_data(".")
    print("Building leak-free features (max_split='tuning')...")
    feat_df = build_post_features(posts, max_split="tuning")

    # Strictly exclude the 50 unseen creators from BOTH training and tuning
    seen_df = feat_df[~feat_df["is_unseen"]].copy()
    train_df = seen_df[seen_df["split"] == "train"].copy().reset_index(drop=True)
    tune_df = seen_df[seen_df["split"] == "tuning"].copy().reset_index(drop=True)

    print(f"Eligible TRAIN rows (seen creators, >=10 allowed past posts): {len(train_df)} ({train_df['creator_id'].nunique()} creators)")
    print(f"Eligible TUNING rows (seen creators, >=10 allowed past posts): {len(tune_df)} ({tune_df['creator_id'].nunique()} creators)")

    X_train = train_df[FEATURE_COLS].to_numpy(dtype=float)
    y_train = train_df["target"].to_numpy(dtype=float)
    X_tune = tune_df[FEATURE_COLS].to_numpy(dtype=float)
    y_tune = tune_df["target"].to_numpy(dtype=float)

    # Fit TF-IDF + Ridge text model strictly on TRAIN titles (out-of-time for tuning)
    tfidf_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)),
        ("ridge", Ridge(alpha=5.0)),
    ])
    tfidf_pipe.fit(train_df["title"], y_train)
    train_text_pred = tfidf_pipe.predict(train_df["title"])
    tune_text_pred = tfidf_pipe.predict(tune_df["title"])

    # Append OOF-safe? Careful: train_text_pred on train would slightly overfit if stacked directly,
    # so we keep text model as a clean standalone blend OR use cross-creator KFold OOF on train.
    # Let's compute proper 5-fold GroupKFold OOF text prediction on TRAIN (zero creator leakage!).
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    oof_text = np.zeros(len(train_df))
    for tr_idx, va_idx in gkf.split(train_df, y_train, groups=train_df["creator_id"]):
        fold_pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)),
            ("ridge", Ridge(alpha=5.0)),
        ])
        fold_pipe.fit(train_df["title"].iloc[tr_idx], y_train[tr_idx])
        oof_text[va_idx] = fold_pipe.predict(train_df["title"].iloc[va_idx])

    X_train_full = np.column_stack([X_train, oof_text])
    X_tune_full = np.column_stack([X_tune, tune_text_pred])

    # 1. Baseline: usual result (predicts 0.0) and [p10, p90] of train targets
    base_mae = float(np.mean(np.abs(y_tune - 0.0)))
    base_lo = float(np.percentile(y_train, 10))
    base_hi = float(np.percentile(y_train, 90))
    base_cov = float(np.mean((y_tune >= base_lo) & (y_tune <= base_hi)))
    base_width = float(base_hi - base_lo)

    # 2. Ridge linear model
    ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=100.0))])
    ridge.fit(X_train_full, y_train)
    tune_df["pred_ridge"] = ridge.predict(X_tune_full)
    ridge_mae = float(np.mean(np.abs(y_tune - tune_df["pred_ridge"])))

    # 3. HistGradientBoosting (median / absolute_error loss directly optimizes MAE!)
    hgb_med = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=350,
        learning_rate=0.04,
        max_depth=5,
        min_samples_leaf=40,
        l2_regularization=2.0,
        random_state=RANDOM_SEED,
    )
    hgb_med.fit(X_train_full, y_train)
    tune_df["pred_hgb"] = hgb_med.predict(X_tune_full)
    hgb_mae = float(np.mean(np.abs(y_tune - tune_df["pred_hgb"])))

    # 4. Quantile HGB models for 80% prediction interval (q=0.10, q=0.90)
    hgb_q10 = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.10,
        max_iter=300,
        learning_rate=0.04,
        max_depth=5,
        min_samples_leaf=50,
        l2_regularization=2.0,
        random_state=RANDOM_SEED,
    )
    hgb_q90 = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.90,
        max_iter=300,
        learning_rate=0.04,
        max_depth=5,
        min_samples_leaf=50,
        l2_regularization=2.0,
        random_state=RANDOM_SEED,
    )
    hgb_q10.fit(X_train_full, y_train)
    hgb_q90.fit(X_train_full, y_train)

    raw_lo = hgb_q10.predict(X_tune_full)
    raw_hi = np.maximum(hgb_q90.predict(X_tune_full), raw_lo + 1e-4)
    raw_cov = float(np.mean((y_tune >= raw_lo) & (y_tune <= raw_hi)))
    raw_width = float(np.mean(raw_hi - raw_lo))

    # Creator-level bootstrap 95% CI vs usual-result baseline
    ridge_mean, ridge_lo_ci, ridge_hi_ci = bootstrap_mae_diff(tune_df, "pred_ridge")
    hgb_mean, hgb_lo_ci, hgb_hi_ci = bootstrap_mae_diff(tune_df, "pred_hgb")

    # Simple error breakdown by usual_result quartile on TUNING
    tune_df["err_hgb"] = np.abs(tune_df["target"] - tune_df["pred_hgb"])
    tune_df["err_base"] = np.abs(tune_df["target"])
    tune_df["size_q"] = pd.qcut(tune_df["log_usual_result"], 4, labels=["Q1_small", "Q2_mid_low", "Q3_mid_high", "Q4_large"])
    by_size = (
        tune_df.groupby("size_q", observed=False)[["err_base", "err_hgb"]]
        .mean()
        .round(4)
        .to_dict(orient="index")
    )

    # Save trained bundle
    bundle = {
        "feature_cols": FEATURE_COLS + ["tfidf_ridge_oof"],
        "base_feature_cols": FEATURE_COLS,
        "tfidf_pipe": tfidf_pipe,
        "ridge": ridge,
        "hgb_med": hgb_med,
        "hgb_q10": hgb_q10,
        "hgb_q90": hgb_q90,
        "baseline_interval": (base_lo, base_hi),
        "random_seed": RANDOM_SEED,
        "train_rows": len(train_df),
        "train_creators": int(train_df["creator_id"].nunique()),
    }
    joblib.dump(bundle, "models/influencer_intel.joblib")

    results = {
        "split_evaluated": "tuning (seen creators only; final_test and unseen creators untouched)",
        "train_rows": len(train_df),
        "train_creators": int(train_df["creator_id"].nunique()),
        "tuning_rows": len(tune_df),
        "tuning_creators": int(tune_df["creator_id"].nunique()),
        "baseline_usual_result": {
            "mae": round(base_mae, 4),
            "interval_lo": round(base_lo, 4),
            "interval_hi": round(base_hi, 4),
            "coverage_80": round(base_cov, 4),
            "avg_width": round(base_width, 4),
        },
        "ridge": {
            "mae": round(ridge_mae, 4),
            "mae_improvement_vs_base": round(ridge_mean, 4),
            "bootstrap_95_ci": [round(ridge_lo_ci, 4), round(ridge_hi_ci, 4)],
            "clear_win": bool(ridge_lo_ci > 0),
        },
        "hgb_absolute_error": {
            "mae": round(hgb_mae, 4),
            "mae_improvement_vs_base": round(hgb_mean, 4),
            "bootstrap_95_ci": [round(hgb_lo_ci, 4), round(hgb_hi_ci, 4)],
            "clear_win": bool(hgb_lo_ci > 0),
            "coverage_80_raw": round(raw_cov, 4),
            "avg_width_raw": round(raw_width, 4),
            "narrower_than_baseline": bool(raw_width < base_width),
            "coverage_in_75_85": bool(0.75 <= raw_cov <= 0.85),
        },
        "mae_by_usual_views_quartile": by_size,
    }
    with open("results/influencer_intel_tuning.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== Influencer Intel (TUNING — seen creators only) ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
