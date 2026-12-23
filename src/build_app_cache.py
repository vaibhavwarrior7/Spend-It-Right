"""Precompute the default plan and eligible creator snapshot table for INSTANT (<1s) server startup.

Run once after training: python src/build_app_cache.py
Outputs:
    cache/default_plan.json   (ready-to-serve initial spending plan for 2026-08-31)
    cache/creator_pool.json   (precomputed ML scores + recent posts per eligible creator,
                               so budget/risk/limit edits run in <5 milliseconds!)
"""
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

import pandas as pd  # noqa: E402
from planner import DEFAULT_BRIEF, build_spending_plan, compute_creator_snapshot, load_artifacts  # noqa: E402
from train_trend_scout import FEATURE_COLS as TS_FEATURES, build_panel_for_date, tag_topics  # noqa: E402

PLAN_DATE = "2026-08-31"


def main():
    os.makedirs(os.path.join(BASE_DIR, "cache"), exist_ok=True)
    cache = load_artifacts(BASE_DIR)
    creators, posts, unseen_ids, ii_bundle, ts_bundle, ca_bundle, topics = cache

    # 1. Build default plan
    plan = build_spending_plan(PLAN_DATE, DEFAULT_BRIEF, base_dir=BASE_DIR, cache=cache)
    with open(os.path.join(BASE_DIR, "cache", "default_plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f)

    # 2. Precompute scored eligible creator pool for instant (<5ms) re-optimization
    plan_date = pd.Timestamp(PLAN_DATE, tz="UTC")
    seen_creators = creators[~creators["creator_id"].isin(unseen_ids)].copy()
    pre_posts = posts[(~posts["is_unseen"]) & (posts["date_dt"] < plan_date)].copy()
    dates_arr = pre_posts["date_dt"].astype("int64").to_numpy()
    topic_names, mat = tag_topics(pre_posts["title"].to_list())
    ts_panel = build_panel_for_date(dates_arr, mat, topic_names, plan_date)
    ts_panel["pred_log_growth"] = ts_bundle["model"].predict(ts_panel[TS_FEATURES])
    ts_panel = ts_panel.sort_values("pred_log_growth", ascending=False)
    top10_topics = ts_panel["topic"].head(10).to_list()
    top_topic_scores = [
        {"topic": t, "pred_log_growth": float(s)}
        for t, s in zip(ts_panel["topic"].head(10), ts_panel["pred_log_growth"].head(10).round(4))
    ]

    posts_by_creator = {cid: g for cid, g in pre_posts.groupby("creator_id")}
    pool = []
    for _, row in seen_creators.iterrows():
        cid = row["creator_id"]
        if cid not in posts_by_creator:
            continue
        snap = compute_creator_snapshot(
            row, posts_by_creator[cid], plan_date,
            ii_bundle, ca_bundle, topic_names, topics, top10_topics, DEFAULT_BRIEF["avoid"]
        )
        if snap is not None:
            # Store recent 20 titles text so live brief/topic/avoid edits actually re-score creators!
            rec_titles = posts_by_creator[cid][posts_by_creator[cid]["date_dt"] < plan_date].sort_values("date_dt")["title"].to_list()[-20:]
            snap["recent_titles_text"] = " || ".join(str(t) for t in rec_titles)[:2400]
            snap["recent_title_count"] = max(len(rec_titles), 1)
            pool.append(snap)

    df_c = pd.DataFrame(pool)
    for col in ["raw_spike", "raw_gap", "raw_drift"]:
        med = df_c[col].median()
        mad = (df_c[col] - med).abs().median()
        scale = 1.4826 * mad if mad > 1e-6 else (df_c[col].std() if df_c[col].std() > 1e-6 else 1.0)
        df_c[f"z_{col[4:]}"] = (df_c[col] - med) / scale
    df_c["auditor_z"] = df_c[["z_spike", "z_gap", "z_drift"]].max(axis=1)

    def _risk(r):
        if r["avoid_frac"] > 0.15 or r["auditor_z"] >= 2.5:
            return "high_risk"
        if r["auditor_z"] >= 1.5:
            return "caution"
        return "clean"

    def _reason(r):
        reasons = []
        if r["avoid_frac"] > 0.15:
            reasons.append(f"Avoid-list keywords in {r['avoid_frac']*100:.0f}% of recent titles")
        if r["z_spike"] >= 1.5:
            reasons.append(f"Unusual 2-week view spike (z={r['z_spike']:.1f})")
        if r["z_gap"] >= 1.5:
            reasons.append(f"Large posting gap / missing stretch (z={r['z_gap']:.1f})")
        if r["z_drift"] >= 1.5:
            reasons.append(f"Sudden topic shift in last 5 videos (z={r['z_drift']:.1f})")
        return "; ".join(reasons) if reasons else "Clean posting & topic history"

    df_c["risk_tier"] = df_c.apply(_risk, axis=1)
    df_c["audit_reason"] = df_c.apply(_reason, axis=1)

    bundle = {
        "plan_date": PLAN_DATE,
        "top_rising_topics": top_topic_scores,
        "creators": df_c.to_dict(orient="records"),
    }
    with open(os.path.join(BASE_DIR, "cache", "creator_pool.json"), "w", encoding="utf-8") as f:
        json.dump(bundle, f)

    print(f"Cached instant-boot bundle: {len(pool)} eligible creators, {len(plan['chosen'])} default picks.")


if __name__ == "__main__":
    main()
