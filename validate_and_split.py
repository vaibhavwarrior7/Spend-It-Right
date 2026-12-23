"""Validate creators.csv and posts.csv against all Spend It Right PDF & Appendix rules,
and compute the frozen split dates and 10% unseen creator list (random seed = 42).
"""
import json
import random
from datetime import timedelta

import pandas as pd

SEED = 42
PRICE_MAP = {
    "under_10k": 5_000,
    "10k_50k": 12_000,
    "50k_250k": 40_000,
    "250k_1m": 120_000,
    "1m_plus": 300_000,
}

creators = pd.read_csv("creators.csv")
posts = pd.read_csv("posts.csv")
seed_verified = pd.read_csv("verified_seed_channels.csv")

posts["date_dt"] = pd.to_datetime(posts["date"], utc=True)
collected_at = pd.to_datetime(creators["collected_at"].iloc[0], utc=True)

# 1. Basic integrity checks
n_creators = len(creators)
n_unique_creators = creators["creator_id"].nunique()
n_posts = len(posts)
n_unique_video_rows = posts.drop_duplicates(["creator_id", "video_id"]).shape[0]
n_dup_video_rows = n_posts - n_unique_video_rows
n_missing_title = int(posts["title"].isna().sum())
n_missing_views = int(posts["views"].isna().sum())
n_zero_views = int((posts["views"] == 0).sum())
n_neg_views = int((posts["views"] < 0).sum())
n_missing_followers = int(creators["followers"].isna().sum())

# 2. Posts per creator
posts_per_creator = posts.groupby("creator_id").size()
min_posts = int(posts_per_creator.min())
median_posts = float(posts_per_creator.median())
max_posts = int(posts_per_creator.max())
creators_below_40 = int((posts_per_creator < 40).sum())

# 3. Date coverage
min_date = posts["date_dt"].min()
max_date = posts["date_dt"].max()
overall_span_days = int((max_date - min_date).days)
creator_spans = posts.groupby("creator_id")["date_dt"].agg(lambda s: (s.max() - s.min()).days)
median_creator_span_days = float(creator_spans.median())
creators_span_365_plus = int((creator_spans >= 365).sum())

# 4. Bands & seed overlap
band_counts = creators["band"].value_counts().to_dict()
seed_ids = set(seed_verified["creator_id"])
seed_in_final = int(creators["creator_id"].isin(seed_ids).sum())

# 5. Unseen creators (10% random, seed 42)
creator_ids_sorted = sorted(creators["creator_id"].unique())
n_unseen = round(0.10 * len(creator_ids_sorted))
rng = random.Random(SEED)
unseen_ids = sorted(rng.sample(creator_ids_sorted, n_unseen))
unseen_set = set(unseen_ids)

unseen_df = creators[creators["creator_id"].isin(unseen_set)].copy()
unseen_df = unseen_df.sort_values(["band", "followers"], ascending=[True, False])
unseen_df[["creator_id", "name", "followers", "band"]].to_csv("unseen_creators.csv", index=False)
unseen_band_counts = unseen_df["band"].value_counts().to_dict()

# 6. Calendar split dates (Appendix rule 2: single-day snapshot -> count back from 30 days before collected_at)
cutoff_date = collected_at.normalize() - timedelta(days=30)          # end of final test (exclusive/inclusive boundary noted below)
final_test_end = cutoff_date                                        # 2026-11-23 UTC
final_test_start = final_test_end - timedelta(days=56)              # 8 weeks before final_test_end
tuning_end = final_test_start                                       # exclusive end for tuning
tuning_start = tuning_end - timedelta(days=56)                      # 8 weeks before tuning_end
# Posts strictly after final_test_end are excluded from scoring (too recent for stable snapshot views)

def assign_split(dt):
    if dt < tuning_start:
        return "train"
    if dt < final_test_start:
        return "tuning"
    if dt <= final_test_end:
        return "final_test"
    return "post_cutoff_buffer"

posts["split"] = posts["date_dt"].apply(assign_split)
posts["is_unseen"] = posts["creator_id"].isin(unseen_set)

split_counts = posts["split"].value_counts().to_dict()
split_seen_unseen = (
    posts.groupby(["split", "is_unseen"]).size().unstack(fill_value=0).to_dict()
)

# Print & save summary
summary = {
    "collected_at_utc": collected_at.isoformat(),
    "random_seed": SEED,
    "n_creators": n_creators,
    "n_unique_creators": n_unique_creators,
    "n_posts": n_posts,
    "n_dup_video_rows": n_dup_video_rows,
    "n_missing_title": n_missing_title,
    "n_missing_views": n_missing_views,
    "n_zero_views": n_zero_views,
    "n_neg_views": n_neg_views,
    "n_missing_followers": n_missing_followers,
    "min_posts_per_creator": min_posts,
    "median_posts_per_creator": median_posts,
    "max_posts_per_creator": max_posts,
    "creators_below_40_posts": creators_below_40,
    "earliest_post_utc": min_date.isoformat(),
    "latest_post_utc": max_date.isoformat(),
    "overall_span_days": overall_span_days,
    "median_creator_span_days": median_creator_span_days,
    "creators_with_12m_plus_span": creators_span_365_plus,
    "band_counts": band_counts,
    "seed_verified_in_final_500": seed_in_final,
    "n_unseen_creators": n_unseen,
    "unseen_band_counts": unseen_band_counts,
    "split_dates_utc": {
        "train_end_exclusive": tuning_start.isoformat(),
        "tuning_start_inclusive": tuning_start.isoformat(),
        "tuning_end_exclusive": final_test_start.isoformat(),
        "final_test_start_inclusive": final_test_start.isoformat(),
        "final_test_end_inclusive": final_test_end.isoformat(),
        "buffer_start_exclusive": final_test_end.isoformat(),
    },
    "split_counts": split_counts,
    "seen_vs_unseen_by_split": {
        "seen": {k: int(v) for k, v in split_seen_unseen.get(False, {}).items()},
        "unseen": {k: int(v) for k, v in split_seen_unseen.get(True, {}).items()},
    },
}

with open("data_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
