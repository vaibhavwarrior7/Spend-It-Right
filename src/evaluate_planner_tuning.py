"""Fast evaluator for Spending Plan on the 5 weekly TUNING dates (seen creators only; final_test untouched).

Computes each creator's leak-free snapshot ONCE per date, then runs:
- Full System (Influencer Intel + Trend Scout + Campaign Auditor)
- Most-followed baseline (Appendix p. 15)
- Planner-only baseline (usual_result + baseline range; no Trend Scout, no Campaign Auditor)
- Agent ablations (removing each agent one at a time)
Saves results to results/spending_plan_tuning.json.
"""
import json
import os

import pandas as pd

from planner import (
    DEFAULT_BRIEF,
    compute_creator_snapshot,
    evaluate_plan_realized_views,
    load_artifacts,
    most_followed_baseline,
    optimize_budget,
)
from train_trend_scout import FEATURE_COLS as TS_FEATURES, build_panel_for_date, tag_topics


def score_and_optimize(df_c, budget, lam=0.15, use_ii=True, use_ts=True, use_ca=True):
    scores = []
    disagreements = 0
    for _, r in df_c.iterrows():
        exp_v = r["pred_views"] if use_ii else r["usual_views"]
        lo_v = r["low_views"] if use_ii else r["base_low_views"]
        hi_v = r["high_views"] if use_ii else r["base_high_views"]
        adj = max(0.0, exp_v - lam * (hi_v - lo_v))
        ts_mult = (1.0 + min(0.18, 0.06 * r["n_rising_topics"])) if use_ts else 1.0
        if use_ca:
            ca_mult = 0.35 if r["risk_tier"] == "high_risk" else (0.72 if r["risk_tier"] == "caution" else 1.0)
        else:
            ca_mult = 1.0
        scores.append(adj * ts_mult * ca_mult)
        if use_ts and use_ca and r["n_rising_topics"] >= 1 and r["risk_tier"] in ("high_risk", "caution"):
            disagreements += 1
        elif use_ii and use_ca and r["pred_log_ratio"] > 0.25 and r["risk_tier"] == "high_risk":
            disagreements += 1

    tmp = df_c.copy()
    tmp["plan_score"] = scores
    chosen_posts, spent = optimize_budget(tmp.to_dict(orient="records"), budget, "plan_score")
    chosen = [{"creator_id": cid, "posts": cnt} for cid, cnt in chosen_posts.items()]
    return chosen, spent, disagreements


def main():
    os.makedirs("results", exist_ok=True)
    creators, posts, unseen_ids, ii_bundle, ts_bundle, ca_bundle, topics = load_artifacts(".")

    tune_dates = ["2026-08-03", "2026-08-10", "2026-08-17", "2026-08-24", "2026-08-31"]
    seen_posts = posts[~posts["is_unseen"]].copy()
    seen_creators = creators[~creators["creator_id"].isin(unseen_ids)].copy()

    # Pre-tag topics once for all seen pre-final-test posts
    pre_all = seen_posts[seen_posts["split"].isin(["train", "tuning"])].copy()
    topic_names, mat_all = tag_topics(pre_all["title"].to_list())
    dates_all = pre_all["date_dt"].astype("int64").to_numpy()

    rows = []
    for ds in tune_dates:
        pd_ts = pd.Timestamp(ds, tz="UTC")
        pre_posts = pre_all[pre_all["date_dt"] < pd_ts]
        posts_by_c = {cid: g for cid, g in pre_posts.groupby("creator_id")}

        ts_panel = build_panel_for_date(dates_all, mat_all, topic_names, pd_ts)
        if len(ts_panel) > 0:
            ts_panel["pred_log_growth"] = ts_bundle["model"].predict(ts_panel[TS_FEATURES])
            top10 = ts_panel.sort_values("pred_log_growth", ascending=False)["topic"].head(10).to_list()
        else:
            top10 = []

        pool = []
        for _, row in seen_creators.iterrows():
            cid = row["creator_id"]
            if cid not in posts_by_c:
                continue
            snap = compute_creator_snapshot(
                row, posts_by_c[cid], pd_ts, ii_bundle, ca_bundle, topic_names, topics, top10, DEFAULT_BRIEF["avoid"]
            )
            if snap is not None:
                pool.append(snap)

        df_c = pd.DataFrame(pool)
        for col in ["raw_spike", "raw_gap", "raw_drift"]:
            med = df_c[col].median()
            mad = (df_c[col] - med).abs().median()
            scale = 1.4826 * mad if mad > 1e-6 else (df_c[col].std() if df_c[col].std() > 1e-6 else 1.0)
            df_c[f"z_{col[4:]}"] = (df_c[col] - med) / scale
        df_c["auditor_z"] = df_c[["z_spike", "z_gap", "z_drift"]].max(axis=1)
        df_c["risk_tier"] = df_c.apply(
            lambda r: "high_risk" if (r["avoid_frac"] > 0.15 or r["auditor_z"] >= 2.5) else ("caution" if r["auditor_z"] >= 1.5 else "clean"),
            axis=1,
        )

        budget = DEFAULT_BRIEF["budget"]
        mf_posts, _ = most_followed_baseline(pool, budget)
        mf_chosen = [{"creator_id": cid, "posts": cnt} for cid, cnt in mf_posts.items()]

        full_c, _, n_dis = score_and_optimize(df_c, budget, use_ii=True, use_ts=True, use_ca=True)
        base_c, _, _ = score_and_optimize(df_c, budget, use_ii=False, use_ts=False, use_ca=False)
        no_ii_c, _, _ = score_and_optimize(df_c, budget, use_ii=False, use_ts=True, use_ca=True)
        no_ts_c, _, _ = score_and_optimize(df_c, budget, use_ii=True, use_ts=False, use_ca=True)
        no_ca_c, _, _ = score_and_optimize(df_c, budget, use_ii=True, use_ts=True, use_ca=False)

        r = {
            "date": ds,
            "eligible_creators": len(df_c),
            "disagreements": n_dis,
            "most_followed_views": round(evaluate_plan_realized_views(mf_chosen, seen_posts, ds)),
            "planner_only_views": round(evaluate_plan_realized_views(base_c, seen_posts, ds)),
            "full_system_views": round(evaluate_plan_realized_views(full_c, seen_posts, ds)),
            "no_influencer_intel_views": round(evaluate_plan_realized_views(no_ii_c, seen_posts, ds)),
            "no_trend_scout_views": round(evaluate_plan_realized_views(no_ts_c, seen_posts, ds)),
            "no_campaign_auditor_views": round(evaluate_plan_realized_views(no_ca_c, seen_posts, ds)),
        }
        rows.append(r)
        print(ds, r, flush=True)

    keys = [
        "most_followed_views",
        "planner_only_views",
        "full_system_views",
        "no_influencer_intel_views",
        "no_trend_scout_views",
        "no_campaign_auditor_views",
    ]
    totals = {k: int(sum(r[k] for r in rows)) for k in keys}
    out = {
        "evaluation": "5 weekly tuning dates (realized views over next 28d; final_test untouched)",
        "budget_per_date": DEFAULT_BRIEF["budget"],
        "totals": totals,
        "per_date": rows,
    }
    with open("results/spending_plan_tuning.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== TOTAL REALIZED VIEWS ACROSS 5 TUNING DATES ===")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
