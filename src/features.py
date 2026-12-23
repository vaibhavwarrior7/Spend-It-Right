"""Shared leak-free data loading, split assignment, and feature engineering for Spend It Right.

Strictly enforces all Appendix rules (PDF p. 12-16):
- Single result measure: views
- Frozen calendar split dates from DATA_NOTE.md
- Single-day snapshot rule: allowed earlier posts must satisfy publishedAt <= t - 7 days
- usual_result = median(views) of the latest 10 allowed earlier posts
- Follower counts are NEVER used as model inputs
- Final test set is strictly locked out during training and tuning
"""
import os
import re
from datetime import timedelta

import numpy as np
import pandas as pd

RANDOM_SEED = 42
TRAIN_END_EXCL = pd.Timestamp("2026-08-03T00:00:00Z")
TUNING_END_EXCL = pd.Timestamp("2026-09-28T00:00:00Z")
FINAL_TEST_END_INCL = pd.Timestamp("2026-11-23T00:00:00Z")
SNAPSHOT_LAG = pd.Timedelta(days=7)

PRICE_MAP = {
    "under_10k": 5_000,
    "10k_50k": 12_000,
    "50k_250k": 40_000,
    "250k_1m": 120_000,
    "1m_plus": 300_000,
}

# Precompiled simple title cues (known at publish time)
RE_HASHTAG = re.compile(r"#\w+")
RE_NUMBER = re.compile(r"\d+")
RE_SHORTS = re.compile(r"\bshorts?\b|#shorts?", re.I)
RE_LIVE = re.compile(r"\blive\b|\bstream(ing)?\b", re.I)
RE_REVIEW = re.compile(r"\breview\b|\bunbox(ing)?\b|\bvs\.?\b|\btest\b|\bcompar(e|ison)\b|\bbest\b|\bunder\s*\d+", re.I)


def load_data(base_dir="."):
    creators = pd.read_csv(os.path.join(base_dir, "creators.csv"))
    posts = pd.read_csv(os.path.join(base_dir, "posts.csv"))
    unseen = pd.read_csv(os.path.join(base_dir, "unseen_creators.csv"))
    unseen_ids = set(unseen["creator_id"].astype(str))

    posts["date_dt"] = pd.to_datetime(posts["date"], utc=True)
    posts["title"] = posts["title"].fillna("").astype(str)
    posts["views"] = posts["views"].astype(float)
    posts["is_unseen"] = posts["creator_id"].isin(unseen_ids)

    def _split(dt):
        if dt < TRAIN_END_EXCL:
            return "train"
        if dt < TUNING_END_EXCL:
            return "tuning"
        if dt <= FINAL_TEST_END_INCL:
            return "final_test"
        return "post_cutoff_buffer"

    posts["split"] = posts["date_dt"].apply(_split)
    posts = posts.sort_values(["creator_id", "date_dt", "video_id"]).reset_index(drop=True)
    return creators, posts, unseen_ids


def build_post_features(posts_df, max_split="tuning"):
    """Build leak-free features for every post with >= 10 allowed earlier posts (<= t - 7 days).

    IMPORTANT: By default max_split='tuning', so final_test rows are dropped before
    any computation finishes and can never accidentally leak into tuning.
    """
    allowed_splits = {"train", "tuning"} if max_split == "tuning" else {"train", "tuning", "final_test"}
    df = posts_df[posts_df["split"].isin(allowed_splits | {"train"})].copy()

    rows = []
    # Process creator by creator in chronological order using two-pointer lag window
    for cid, g in df.groupby("creator_id", sort=False):
        dates_ns = g["date_dt"].astype("int64").to_numpy()
        views = g["views"].to_numpy()
        titles = g["title"].to_numpy()
        splits = g["split"].to_numpy()
        is_unseen = bool(g["is_unseen"].iloc[0])
        vids = g["video_id"].to_numpy()
        dt_series = g["date_dt"].to_list()

        lag_ns = int(SNAPSHOT_LAG.value)
        end_idx = 0  # exclusive pointer to posts with date_dt <= current - 7 days
        n = len(g)

        for i in range(n):
            if splits[i] not in allowed_splits:
                continue
            cutoff_ns = dates_ns[i] - lag_ns
            while end_idx < i and dates_ns[end_idx] <= cutoff_ns:
                end_idx += 1
            if end_idx < 10:
                continue

            # Allowed history views (strictly <= t - 7 days)
            hist_views = views[:end_idx]
            last10 = hist_views[-10:]
            usual = float(np.median(last10))
            log_usual = float(np.log1p(usual))
            y = float(np.log((views[i] + 1.0) / (usual + 1.0)))

            # Log ratios of historical views vs usual_result
            lr10 = np.log((last10 + 1.0) / (usual + 1.0))
            lr_last1 = float(lr10[-1])
            lr_last3_med = float(np.median(lr10[-3:]))
            lr_last5_med = float(np.median(lr10[-5:]))
            lr_prev5_med = float(np.median(lr10[:5]))
            lr10_mean = float(np.mean(lr10))
            lr10_std = float(np.std(lr10))
            lr10_iqr = float(np.percentile(lr10, 75) - np.percentile(lr10, 25))
            lr10_min = float(np.min(lr10))
            lr10_max = float(np.max(lr10))
            lr_trend = lr_last5_med - lr_prev5_med

            # Longer history window (up to 30 allowed posts)
            last30 = hist_views[-30:]
            lr30_med = float(np.log((np.median(last30) + 1.0) / (usual + 1.0)))
            lr30_std = float(np.std(np.log((last30 + 1.0) / (usual + 1.0))))
            last3 = hist_views[-3:]
            lr3_std = float(np.std(np.log((last3 + 1.0) / (usual + 1.0))))

            # Cadence (timestamps of earlier posts before t are known at publish time)
            hist_dates_days = np.diff(dates_ns[:i + 1][-11:]) / 86400e9
            days_since_prev = float(hist_dates_days[-1]) if len(hist_dates_days) else 0.0
            gap_med = float(np.median(hist_dates_days[:-1])) if len(hist_dates_days) > 1 else days_since_prev
            gap_ratio = float((days_since_prev + 0.1) / (gap_med + 0.1))

            # Time since last *allowed* (7d+) post
            days_since_allowed = float((dates_ns[i] - dates_ns[end_idx - 1]) / 86400e9)

            # Calendar features (known at publish time)
            dt = dt_series[i]
            dow = dt.dayofweek
            hour = dt.hour

            # Title features (known at publish time)
            t = titles[i]
            tlen = len(t)
            words = len(t.split())
            upper_chars = sum(1 for ch in t if ch.isupper())
            alpha_chars = sum(1 for ch in t if ch.isalpha())

            # Recent upload volume in previous 28 days (timestamps only, known at publish time)
            cut28_ns = dates_ns[i] - int(28 * 86400e9)
            # binary search within [:i]
            idx28 = int(np.searchsorted(dates_ns[:i], cut28_ns, side="left"))
            posts_prev_28d = i - idx28

            # Fraction of last 10 allowed posts that were zero-view
            zero_frac_10 = float(np.mean(last10 == 0))

            # History length in log scale
            log_hist_count = float(np.log1p(end_idx))

            # Short-vs-long title proportion in creator's last 10 allowed titles
            prev10_titles = titles[end_idx - 10:end_idx]
            prev10_shorts_frac = float(np.mean([1.0 if RE_SHORTS.search(pt) else 0.0 for pt in prev10_titles]))
            cur_is_short = 1.0 if RE_SHORTS.search(t) else 0.0

            rows.append({
                "creator_id": cid,
                "video_id": vids[i],
                "date_dt": dt,
                "title": t,
                "split": splits[i],
                "is_unseen": is_unseen,
                "views": views[i],
                "usual_result": usual,
                "target": y,
                # Numeric model features (NO follower count!)
                "log_usual_result": log_usual,
                "log_hist_count": log_hist_count,
                "lr_last1": lr_last1,
                "lr_last3_med": lr_last3_med,
                "lr_last5_med": lr_last5_med,
                "lr_prev5_med": lr_prev5_med,
                "lr10_mean": lr10_mean,
                "lr10_std": lr10_std,
                "lr10_iqr": lr10_iqr,
                "lr10_min": lr10_min,
                "lr10_max": lr10_max,
                "lr_trend": lr_trend,
                "lr30_med": lr30_med,
                "lr30_std": lr30_std,
                "lr3_std": lr3_std,
                "zero_frac_10": zero_frac_10,
                "days_since_prev": np.log1p(max(days_since_prev, 0.0)),
                "gap_med": np.log1p(max(gap_med, 0.0)),
                "gap_ratio": np.log1p(min(max(gap_ratio, 0.0), 100.0)),
                "days_since_allowed": np.log1p(max(days_since_allowed, 0.0)),
                "posts_prev_28d": float(posts_prev_28d),
                "dow": float(dow),
                "hour": float(hour),
                "is_weekend": 1.0 if dow >= 5 else 0.0,
                "month": float(dt.month),
                "title_len": float(tlen),
                "word_count": float(words),
                "has_hashtag": 1.0 if RE_HASHTAG.search(t) else 0.0,
                "has_number": 1.0 if RE_NUMBER.search(t) else 0.0,
                "has_question": 1.0 if "?" in t else 0.0,
                "has_exclam": 1.0 if "!" in t else 0.0,
                "upper_ratio": float(upper_chars / alpha_chars) if alpha_chars > 0 else 0.0,
                "is_short_hint": cur_is_short,
                "prev10_shorts_frac": prev10_shorts_frac,
                "short_mismatch": cur_is_short - prev10_shorts_frac,
                "is_live_hint": 1.0 if RE_LIVE.search(t) else 0.0,
                "is_review_hint": 1.0 if RE_REVIEW.search(t) else 0.0,
            })

    return pd.DataFrame(rows)


FEATURE_COLS = [
    "log_usual_result",
    "log_hist_count",
    "lr_last1",
    "lr_last3_med",
    "lr_last5_med",
    "lr_prev5_med",
    "lr10_mean",
    "lr10_std",
    "lr10_iqr",
    "lr10_min",
    "lr10_max",
    "lr_trend",
    "lr30_med",
    "lr30_std",
    "lr3_std",
    "zero_frac_10",
    "days_since_prev",
    "gap_med",
    "gap_ratio",
    "days_since_allowed",
    "posts_prev_28d",
    "dow",
    "hour",
    "is_weekend",
    "month",
    "title_len",
    "word_count",
    "has_hashtag",
    "has_number",
    "has_question",
    "has_exclam",
    "upper_ratio",
    "is_short_hint",
    "prev10_shorts_frac",
    "short_mismatch",
    "is_live_hint",
    "is_review_hint",
]
