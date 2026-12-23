"""Spend It Right — Uncertainty-Aware Spending Plan Optimizer & Disagreement Settler.

Follows every rule in the Problem Statement PDF (p. 5-7) and Appendix (p. 15):
- Exact invented rate card (₹5,000 to ₹3,00,000 per post)
- Exact hard limits:
    * back >= 4 creators
    * back <= 2 creators with 1,000,000+ followers
    * buy <= 3 posts per creator
    * spend <= 35% of budget on any single creator
- Combines all 3 trained agents:
    * Influencer Intel (expected views + 80% low/high range)
    * Trend Scout (4-week rising topic forecast bonus)
    * Campaign Auditor (3-signal anomaly risk + brief fit check)
- Explicitly detects and settles real disagreements between agents with recorded reasons.
- Includes Most-Followed baseline, Planner-Only baseline, and per-agent ablations.
"""
import json
import os
import re

import joblib
import numpy as np
import pandas as pd

from features import PRICE_MAP, RE_HASHTAG, RE_LIVE, RE_NUMBER, RE_REVIEW, RE_SHORTS, SNAPSHOT_LAG, load_data
from train_campaign_auditor import gap_score_v3, spike_score_v3, topic_drift_score_v3
from train_trend_scout import FEATURE_COLS as TS_FEATURES, build_panel_for_date, tag_topics

# Default sample brief from PDF p. 7
DEFAULT_BRIEF = {
    "brand": "Budget gaming headset",
    "goal": "Launch awareness",
    "audience": "Students",
    "topics": ["gaming", "technology reviews", "headset", "earbuds", "pc build", "bgmi", "valorant", "laptop"],
    "avoid": ["violent", "adult", "nsfw", "18+", "gambling", "betting", "rummy"],
    "budget": 1_000_000,
    "risk_aversion": 0.15,  # lambda on (high - low) uncertainty penalty
}

BRIEF_FIT_RE = re.compile(
    r"\bgam(ing|e|er|eplay)\b|\btech(nology)?\b|\breview\b|\bunbox\b|\bheadset\b|\bheadphone\b|"
    r"\bearbuds?\b|\bpc\b|\blaptop\b|\bphone\b|\bsmartphone\b|\bmonitor\b|\bkeyboard\b|\bmouse\b|"
    r"\bbgmi\b|\bvalorant\b|\bminecraft\b|\bpubg\b|\bfree\s*fire\b|\bgta\b|\bgadget\b|\bconsole\b|\bps5\b|\besports\b",
    re.I,
)


def parse_plain_language_brief(text, base_brief=None):
    """Lightweight deterministic parser for natural-language budget/brief edits (zero invented numbers!)."""
    brief = dict(base_brief or DEFAULT_BRIEF)
    t = text.strip()
    tl = t.lower()

    # Budget detection: e.g. "6,00,000", "600000", "6 lakh", "6L", "5.5 lakhs", "800k"
    m_lakh = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lac|l)\b", tl)
    m_rs = re.search(r"(?:₹|rs\.?|inr|budget(?:\s+to|\s+of|\s+is)?)\s*([\d,]+)", tl)
    m_k = re.search(r"(\d+(?:\.\d+)?)\s*k\b", tl)
    if m_lakh:
        brief["budget"] = int(round(float(m_lakh.group(1)) * 100_000))
    elif m_rs:
        digits = m_rs.group(1).replace(",", "")
        if digits.isdigit():
            val = int(digits)
            if val >= 20_000:
                brief["budget"] = val
    elif m_k:
        val = int(round(float(m_k.group(1)) * 1_000))
        if val >= 20_000:
            brief["budget"] = val

    # Risk tolerance keywords
    if any(w in tl for w in ["safe", "conservative", "low risk", "steady", "careful"]):
        brief["risk_aversion"] = 0.28
    elif any(w in tl for w in ["aggressive", "bold", "high risk", "upside", "growth"]):
        brief["risk_aversion"] = 0.05
    elif any(w in tl for w in ["balanced", "moderate", "normal"]):
        brief["risk_aversion"] = 0.15

    # Extract extra topic words if user mentions specific topics
    for kw in ["headset", "earbuds", "audio", "bgmi", "valorant", "minecraft", "laptop", "mobile", "pc", "keyboard", "monitor", "smartphone", "review"]:
        if kw in tl and kw not in brief["topics"]:
            brief["topics"] = list(brief["topics"]) + [kw]

    return brief


def load_artifacts(base_dir="."):
    creators, posts, unseen_ids = load_data(base_dir)
    ii_bundle = joblib.load(os.path.join(base_dir, "models", "influencer_intel.joblib"))
    ts_bundle = joblib.load(os.path.join(base_dir, "models", "trend_scout.joblib"))
    ca_bundle = joblib.load(os.path.join(base_dir, "models", "campaign_auditor.joblib"))
    with open(os.path.join(base_dir, "models", "topics.json"), "r", encoding="utf-8") as f:
        topics = json.load(f)
    return creators, posts, unseen_ids, ii_bundle, ts_bundle, ca_bundle, topics


def compute_creator_snapshot(creator_row, hist_posts, plan_date, ii_bundle, ca_bundle, topic_names, topic_map, top10_topics, avoid_terms):
    """Build strictly leak-free features & agent scores for ONE creator on plan_date (no future posts!)."""
    # Posts strictly before plan_date (timestamps known)
    pre = hist_posts[hist_posts["date_dt"] < plan_date].sort_values("date_dt")
    # Need >= 3 posts in previous 28 days to be eligible (Appendix p. 15)
    posts_28d = int((pre["date_dt"] >= plan_date - pd.Timedelta(days=28)).sum())
    if posts_28d < 3:
        return None

    # Allowed view-history posts strictly <= plan_date - 7 days (Appendix Rule 4)
    allowed = pre[pre["date_dt"] <= plan_date - SNAPSHOT_LAG]
    if len(allowed) < 10:
        return None

    # Fixed brief-fit rule: at least 20% of allowed/recent titles match gaming/tech brief regex
    recent_titles = pre["title"].to_list()[-20:]
    fit_hits = sum(1 for t in recent_titles if BRIEF_FIT_RE.search(t))
    fit_frac = fit_hits / max(len(recent_titles), 1)
    if fit_frac < 0.20:
        return None

    # Check avoid terms (e.g. gambling/adult/violent)
    avoid_pat = re.compile("|".join(re.escape(w) for w in avoid_terms), re.I) if avoid_terms else None
    avoid_hits = sum(1 for t in recent_titles if avoid_pat and avoid_pat.search(t)) if avoid_pat else 0
    avoid_frac = avoid_hits / max(len(recent_titles), 1)

    views = allowed["views"].to_numpy(dtype=float)
    last10 = views[-10:]
    usual = float(np.median(last10))
    log_usual = float(np.log1p(usual))

    lr10 = np.log((last10 + 1.0) / (usual + 1.0))
    last30 = views[-30:]
    last3 = views[-3:]
    dates_ns = pre["date_dt"].astype("int64").to_numpy()
    hist_dates_days = np.diff(dates_ns[-11:]) / 86400e9
    days_since_prev = float((plan_date.value - dates_ns[-1]) / 86400e9)
    gap_med = float(np.median(hist_dates_days)) if len(hist_dates_days) else days_since_prev
    gap_ratio = float((days_since_prev + 0.1) / (gap_med + 0.1))
    days_since_allowed = float((plan_date.value - allowed["date_dt"].iloc[-1].value) / 86400e9)

    titles_allowed = allowed["title"].to_list()
    prev10_titles = titles_allowed[-10:]
    prev10_shorts_frac = float(np.mean([1.0 if RE_SHORTS.search(pt) else 0.0 for pt in prev10_titles]))
    avg_len = float(np.mean([len(pt) for pt in prev10_titles]))
    avg_words = float(np.mean([len(pt.split()) for pt in prev10_titles]))
    has_hash = float(np.mean([1.0 if RE_HASHTAG.search(pt) else 0.0 for pt in prev10_titles]))
    has_num = float(np.mean([1.0 if RE_NUMBER.search(pt) else 0.0 for pt in prev10_titles]))
    has_q = float(np.mean([1.0 if "?" in pt else 0.0 for pt in prev10_titles]))
    has_ex = float(np.mean([1.0 if "!" in pt else 0.0 for pt in prev10_titles]))
    upper_r = float(np.mean([
        sum(1 for ch in pt if ch.isupper()) / max(sum(1 for ch in pt if ch.isalpha()), 1)
        for pt in prev10_titles
    ]))
    is_live = float(np.mean([1.0 if RE_LIVE.search(pt) else 0.0 for pt in prev10_titles]))
    is_rev = float(np.mean([1.0 if RE_REVIEW.search(pt) else 0.0 for pt in prev10_titles]))

    # Plan-date title signal = average TF-IDF+Ridge prediction of creator's last 10 allowed titles
    # (NEVER uses future captions!)
    text_pred = float(np.mean(ii_bundle["tfidf_pipe"].predict(prev10_titles)))

    x_vec = np.array([[
        log_usual,
        np.log1p(len(allowed)),
        float(lr10[-1]),
        float(np.median(lr10[-3:])),
        float(np.median(lr10[-5:])),
        float(np.median(lr10[:5])),
        float(np.mean(lr10)),
        float(np.std(lr10)),
        float(np.percentile(lr10, 75) - np.percentile(lr10, 25)),
        float(np.min(lr10)),
        float(np.max(lr10)),
        float(np.median(lr10[-5:]) - np.median(lr10[:5])),
        float(np.log((np.median(last30) + 1.0) / (usual + 1.0))),
        float(np.std(np.log((last30 + 1.0) / (usual + 1.0)))),
        float(np.std(np.log((last3 + 1.0) / (usual + 1.0)))),
        float(np.mean(last10 == 0)),
        np.log1p(max(days_since_prev, 0.0)),
        np.log1p(max(gap_med, 0.0)),
        np.log1p(min(max(gap_ratio, 0.0), 100.0)),
        np.log1p(max(days_since_allowed, 0.0)),
        float(posts_28d),
        float(plan_date.dayofweek),
        float(plan_date.hour),
        1.0 if plan_date.dayofweek >= 5 else 0.0,
        float(plan_date.month),
        avg_len,
        avg_words,
        has_hash,
        has_num,
        has_q,
        has_ex,
        upper_r,
        prev10_shorts_frac,
        prev10_shorts_frac,
        0.0,
        is_live,
        is_rev,
        text_pred,
    ]], dtype=float)

    pred_lr = float(ii_bundle["hgb_med"].predict(x_vec)[0])
    lo_lr = float(ii_bundle["hgb_q10"].predict(x_vec)[0])
    hi_lr = max(float(ii_bundle["hgb_q90"].predict(x_vec)[0]), lo_lr + 0.01)

    base_lo_lr, base_hi_lr = ii_bundle["baseline_interval"]

    # Convert log ratios back to expected views (using usual_result)
    pred_views = max(0.0, (usual + 1.0) * np.exp(np.clip(pred_lr, -4.0, 4.0)) - 1.0)
    low_views = max(0.0, (usual + 1.0) * np.exp(np.clip(lo_lr, -4.0, 4.0)) - 1.0)
    high_views = max(low_views, (usual + 1.0) * np.exp(np.clip(hi_lr, -4.0, 4.0)) - 1.0)

    base_low_views = max(0.0, (usual + 1.0) * np.exp(np.clip(base_lo_lr, -4.0, 4.0)) - 1.0)
    base_high_views = max(base_low_views, (usual + 1.0) * np.exp(np.clip(base_hi_lr, -4.0, 4.0)) - 1.0)

    # Trend Scout: which of the top-10 rising topics appeared in creator's recent 20 posts?
    recent_text = " ".join(recent_titles)
    matched_rising = [
        tname for tname in top10_topics
        if re.search(topic_map[tname], recent_text, re.I)
    ]

    # Campaign Auditor signals on allowed history
    a_days = (allowed["date_dt"].astype("int64").to_numpy() - allowed["date_dt"].iloc[0].value) / 86400e9
    sp = spike_score_v3(views, a_days)
    gp = gap_score_v3(a_days)
    dr = topic_drift_score_v3(titles_allowed, ca_bundle["word_vec"], ca_bundle["char_vec"])

    # Latest 3 allowed past posts (for the UI "Why this creator" evidence drawer)
    recent_posts = []
    for _, pr in allowed.tail(3).iloc[::-1].iterrows():
        days_ago = max(0, int((plan_date.value - pr["date_dt"].value) / 86400e9))
        recent_posts.append({
            "title": str(pr["title"])[:90],
            "date": pr["date_dt"].strftime("%Y-%m-%d"),
            "days_ago": days_ago,
            "views": int(round(float(pr["views"]))),
        })

    followers = int(creator_row["followers"])
    band = str(creator_row["band"])
    price = PRICE_MAP[band]

    return {
        "creator_id": str(creator_row["creator_id"]),
        "name": str(creator_row["name"]),
        "followers": followers,
        "band": band,
        "is_mega": followers >= 1_000_000,
        "price_per_post": price,
        "posts_28d": posts_28d,
        "fit_frac": round(fit_frac, 3),
        "avoid_frac": round(avoid_frac, 3),
        "usual_views": round(usual, 1),
        "pred_log_ratio": round(pred_lr, 4),
        "pred_views": round(pred_views, 1),
        "low_views": round(low_views, 1),
        "high_views": round(high_views, 1),
        "base_low_views": round(base_low_views, 1),
        "base_high_views": round(base_high_views, 1),
        "rising_topics": matched_rising,
        "n_rising_topics": len(matched_rising),
        "raw_spike": sp,
        "raw_gap": gp,
        "raw_drift": dr,
        "recent_posts": recent_posts,
    }


def optimize_budget(candidates, budget, score_col, min_creators=4, max_mega=2, max_posts=3, max_share_pct=35.0):
    """Greedy marginal value-per-rupee optimizer respecting ALL 4 hard limits.

    Ensures: >= min_creators (if budget permits), <= max_mega (1M+), <= max_posts/creator, <= max_share_pct% budget/creator.
    """
    max_per_creator = (max_share_pct / 100.0) * budget
    chosen_posts = {}  # cid -> count
    spent = 0
    mega_used = set()

    # Phase 1: Pick up to min_creators distinct best-value creators first
    ranked = sorted(
        candidates,
        key=lambda c: c[score_col] / c["price_per_post"],
        reverse=True,
    )
    for c in ranked:
        if len(chosen_posts) >= min_creators:
            break
        p = c["price_per_post"]
        if p > max_per_creator or spent + p > budget:
            continue
        if c["is_mega"] and len(mega_used) >= max_mega:
            continue
        chosen_posts[c["creator_id"]] = 1
        spent += p
        if c["is_mega"]:
            mega_used.add(c["creator_id"])

    # Phase 2: Buy additional posts (1 at a time) maximizing score/price while respecting all 4 limits
    while True:
        best_c = None
        best_ratio = -1e18
        for c in candidates:
            cid = c["creator_id"]
            cnt = chosen_posts.get(cid, 0)
            p = c["price_per_post"]
            if cnt >= max_posts:
                continue
            if (cnt + 1) * p > max_per_creator:
                continue
            if spent + p > budget:
                continue
            if cnt == 0 and c["is_mega"] and len(mega_used) >= max_mega:
                continue
            ratio = c[score_col] / p
            if ratio > best_ratio:
                best_ratio = ratio
                best_c = c
        if best_c is None or best_ratio <= 0:
            break
        cid = best_c["creator_id"]
        chosen_posts[cid] = chosen_posts.get(cid, 0) + 1
        spent += best_c["price_per_post"]
        if best_c["is_mega"]:
            mega_used.add(cid)

    return chosen_posts, spent


def most_followed_baseline(candidates, budget):
    """Exact Appendix p. 15 most-followed baseline."""
    max_per_creator = 0.35 * budget
    ordered = sorted(candidates, key=lambda c: c["followers"], reverse=True)
    chosen_posts = {}
    spent = 0
    mega_used = set()

    for _round in range(3):
        progressed = False
        for c in ordered:
            cid = c["creator_id"]
            cnt = chosen_posts.get(cid, 0)
            p = c["price_per_post"]
            if cnt >= 3:
                continue
            if (cnt + 1) * p > max_per_creator or spent + p > budget:
                continue
            if cnt == 0 and c["is_mega"] and len(mega_used) >= 2:
                continue
            chosen_posts[cid] = cnt + 1
            spent += p
            if c["is_mega"]:
                mega_used.add(cid)
            progressed = True
        if not progressed:
            break
    return chosen_posts, spent


def build_spending_plan(plan_date_str="2026-08-31", brief=None, base_dir=".", use_ii=True, use_ts=True, use_ca=True, cache=None, limits=None):
    """Build a complete, auditable spending plan for a given plan_date and brief."""
    brief = dict(DEFAULT_BRIEF if brief is None else brief)
    budget = int(brief["budget"])
    lam = float(brief.get("risk_aversion", 0.15))
    lim = limits or {}
    min_creators = int(lim.get("min_creators", 4))
    max_mega = int(lim.get("max_mega", 2))
    max_posts = int(lim.get("max_posts", 3))
    max_share_pct = float(lim.get("max_share_pct", 35.0))
    plan_date = pd.Timestamp(plan_date_str, tz="UTC")

    if cache is None:
        creators, posts, unseen_ids, ii_bundle, ts_bundle, ca_bundle, topics = load_artifacts(base_dir)
    else:
        creators, posts, unseen_ids, ii_bundle, ts_bundle, ca_bundle, topics = cache

    # Strictly seen creators & pre-plan_date posts (final_test untouched!)
    seen_creators = creators[~creators["creator_id"].isin(unseen_ids)].copy()
    pre_posts = posts[(~posts["is_unseen"]) & (posts["date_dt"] < plan_date)].copy()

    # 1. Trend Scout forecast on plan_date
    dates_arr = pre_posts["date_dt"].astype("int64").to_numpy()
    topic_names, mat = tag_topics(pre_posts["title"].to_list())
    ts_panel = build_panel_for_date(dates_arr, mat, topic_names, plan_date)
    if len(ts_panel) > 0:
        ts_panel["pred_log_growth"] = ts_bundle["model"].predict(ts_panel[TS_FEATURES])
        ts_panel = ts_panel.sort_values("pred_log_growth", ascending=False)
        top10_topics = ts_panel["topic"].head(10).to_list()
        top_topic_scores = dict(zip(ts_panel["topic"].head(10), ts_panel["pred_log_growth"].head(10).round(4)))
    else:
        top10_topics, top_topic_scores = [], {}

    # 2. Score eligible creators
    posts_by_creator = {cid: g for cid, g in pre_posts.groupby("creator_id")}
    candidates = []
    for _, row in seen_creators.iterrows():
        cid = row["creator_id"]
        if cid not in posts_by_creator:
            continue
        snap = compute_creator_snapshot(
            row, posts_by_creator[cid], plan_date,
            ii_bundle, ca_bundle, topic_names, topics, top10_topics, brief.get("avoid", [])
        )
        if snap is not None:
            candidates.append(snap)

    if not candidates:
        return {"error": "No eligible creators found for this date/brief."}

    df_c = pd.DataFrame(candidates)

    # Robust z-scores for Campaign Auditor across eligible pool
    for col in ["raw_spike", "raw_gap", "raw_drift"]:
        med = df_c[col].median()
        mad = (df_c[col] - med).abs().median()
        scale = 1.4826 * mad if mad > 1e-6 else (df_c[col].std() if df_c[col].std() > 1e-6 else 1.0)
        df_c[f"z_{col[4:]}"] = (df_c[col] - med) / scale
    df_c["auditor_z"] = df_c[["z_spike", "z_gap", "z_drift"]].max(axis=1)

    # Trust flags & penalties
    def _risk_tier(row):
        if row["avoid_frac"] > 0.15 or row["auditor_z"] >= 2.5:
            return "high_risk"
        if row["auditor_z"] >= 1.5:
            return "caution"
        return "clean"

    def _audit_reason(row):
        reasons = []
        if row["avoid_frac"] > 0.15:
            reasons.append(f"Avoid-list keywords in {row['avoid_frac']*100:.0f}% of recent titles")
        if row["z_spike"] >= 1.5:
            reasons.append(f"Unusual 2-week view spike (z={row['z_spike']:.1f})")
        if row["z_gap"] >= 1.5:
            reasons.append(f"Large posting gap / missing stretch (z={row['z_gap']:.1f})")
        if row["z_drift"] >= 1.5:
            reasons.append(f"Sudden topic shift in last 5 videos (z={row['z_drift']:.1f})")
        return "; ".join(reasons) if reasons else "Clean posting & topic history"

    df_c["risk_tier"] = df_c.apply(_risk_tier, axis=1)
    df_c["audit_reason"] = df_c.apply(_audit_reason, axis=1)

    # 3. Combine agent scores & settle REAL disagreements
    disagreements = []
    plan_scores = []
    for _, r in df_c.iterrows():
        exp_v = r["pred_views"] if use_ii else r["usual_views"]
        lo_v = r["low_views"] if use_ii else r["base_low_views"]
        hi_v = r["high_views"] if use_ii else r["base_high_views"]
        # Uncertainty-adjusted base score
        adj = max(0.0, exp_v - lam * (hi_v - lo_v))

        # Trend Scout bonus (+6% per matched rising topic, capped at +18%)
        ts_mult = (1.0 + min(0.18, 0.06 * r["n_rising_topics"])) if use_ts else 1.0
        # Campaign Auditor trust multiplier
        if use_ca:
            if r["risk_tier"] == "high_risk":
                ca_mult = 0.35
            elif r["risk_tier"] == "caution":
                ca_mult = 0.72
            else:
                ca_mult = 1.0
        else:
            ca_mult = 1.0

        final_score = adj * ts_mult * ca_mult
        plan_scores.append(final_score)

        # Record genuine disagreements between agents
        if use_ts and use_ca and r["n_rising_topics"] >= 1 and r["risk_tier"] in ("high_risk", "caution"):
            disagreements.append({
                "creator_id": r["creator_id"],
                "name": r["name"],
                "trend_scout_view": f"Boost (+{int((ts_mult-1)*100)}%): covers rising topics {', '.join(r['rising_topics'][:3])}",
                "campaign_auditor_view": f"Flag ({r['risk_tier']}): {r['audit_reason']}",
                "decision": f"Applied {int(ca_mult*100)}% trust factor after Trend Scout boost (net score {final_score:,.0f} vs unpenalized {adj*ts_mult:,.0f}).",
                "why": "Safety outweighs short-term topic hype when posting/view signals look anomalous.",
            })
        elif use_ii and use_ca and r["pred_log_ratio"] > 0.25 and r["risk_tier"] == "high_risk":
            disagreements.append({
                "creator_id": r["creator_id"],
                "name": r["name"],
                "influencer_intel_view": f"High upside prediction (+{(np.exp(r['pred_log_ratio'])-1)*100:.0f}% vs usual)",
                "campaign_auditor_view": f"Flag ({r['risk_tier']}): {r['audit_reason']}",
                "decision": f"Discounted to {int(ca_mult*100)}% trust weight before budget optimization.",
                "why": "Strong predicted views cannot override an unverified anomaly flag.",
            })

    df_c["plan_score"] = plan_scores
    c_records = df_c.to_dict(orient="records")

    chosen_posts, spent = optimize_budget(
        c_records, budget, "plan_score",
        min_creators=min_creators, max_mega=max_mega, max_posts=max_posts, max_share_pct=max_share_pct,
    )

    # Format chosen & strongest rejected candidates
    chosen = []
    rejected = []
    for c in sorted(c_records, key=lambda x: x["plan_score"] / x["price_per_post"], reverse=True):
        cnt = chosen_posts.get(c["creator_id"], 0)
        exp_v = c["pred_views"] if use_ii else c["usual_views"]
        lo_v = c["low_views"] if use_ii else c["base_low_views"]
        hi_v = c["high_views"] if use_ii else c["base_high_views"]
        if cnt > 0:
            reasons = []
            if use_ii:
                pct = (c["pred_views"] / max(c["usual_views"], 1.0) - 1.0) * 100
                reasons.append(f"Predicted {pct:+.0f}% vs usual ({c['usual_views']:,.0f} views)")
            if use_ts and c["rising_topics"]:
                reasons.append(f"Covers rising topics: {', '.join(c['rising_topics'][:3])}")
            if use_ca:
                reasons.append(f"Trust: {c['risk_tier']} ({c['audit_reason']})")
            chosen.append({
                "creator_id": c["creator_id"],
                "name": c["name"],
                "followers": c["followers"],
                "band": c["band"],
                "posts": cnt,
                "price_per_post": c["price_per_post"],
                "total_cost": cnt * c["price_per_post"],
                "budget_share_pct": round(100.0 * cnt * c["price_per_post"] / budget, 1),
                "expected_views": round(cnt * exp_v),
                "low_views": round(cnt * lo_v),
                "high_views": round(cnt * hi_v),
                "expected_views_per_post": round(exp_v),
                "low_views_per_post": round(lo_v),
                "high_views_per_post": round(hi_v),
                "usual_views_per_post": round(c["usual_views"]),
                "risk_tier": c["risk_tier"],
                "audit_reason": c["audit_reason"],
                "rising_topics": c["rising_topics"][:4],
                "reasons": reasons,
                "recent_posts": c.get("recent_posts", []),
            })
        else:
            if c["risk_tier"] == "high_risk":
                why = f"Rejected/discounted due to Campaign Auditor flag: {c['audit_reason']}"
            elif c["is_mega"] and sum(1 for x in chosen if x["followers"] >= 1_000_000) >= max_mega:
                why = f"Skipped: already hit max {max_mega} mega-creators (1M+ followers)"
            elif c["price_per_post"] > (max_share_pct / 100.0) * budget:
                why = f"Skipped: single post (₹{c['price_per_post']:,}) exceeds {max_share_pct:.0f}% creator cap"
            elif c["price_per_post"] > budget - spent:
                why = f"Skipped: remaining budget (₹{budget - spent:,}) is below ₹{c['price_per_post']:,} post cost"
            else:
                why = "Lower risk-adjusted expected views per rupee than selected creators"
            rejected.append({
                "creator_id": c["creator_id"],
                "name": c["name"],
                "followers": c["followers"],
                "band": c["band"],
                "price_per_post": c["price_per_post"],
                "expected_views_per_post": round(exp_v),
                "low_views_per_post": round(lo_v),
                "high_views_per_post": round(hi_v),
                "usual_views_per_post": round(c["usual_views"]),
                "risk_tier": c["risk_tier"],
                "rising_topics": c["rising_topics"][:3],
                "reason": why,
                "recent_posts": c.get("recent_posts", []),
            })

    total_exp = sum(x["expected_views"] for x in chosen)
    total_low = sum(x["low_views"] for x in chosen)
    total_high = sum(x["high_views"] for x in chosen)

    return {
        "plan_date": plan_date_str,
        "brief": brief,
        "limits": {
            "min_creators": min_creators,
            "max_mega": max_mega,
            "max_posts": max_posts,
            "max_share_pct": max_share_pct,
        },
        "budget": budget,
        "spent": spent,
        "remaining": budget - spent,
        "eligible_creators": len(c_records),
        "limits_check": {
            "creators_backed": len(chosen),
            "min_4_ok": len(chosen) >= min_creators,
            "mega_backed": sum(1 for x in chosen if x["followers"] >= 1_000_000),
            "max_2_mega_ok": sum(1 for x in chosen if x["followers"] >= 1_000_000) <= max_mega,
            "max_posts_per_creator": max((x["posts"] for x in chosen), default=0),
            "max_3_posts_ok": max((x["posts"] for x in chosen), default=0) <= max_posts,
            "max_budget_share_pct": max((x["budget_share_pct"] for x in chosen), default=0.0),
            "max_35_pct_ok": max((x["budget_share_pct"] for x in chosen), default=0.0) <= max_share_pct,
        },
        "totals": {
            "expected_views": total_exp,
            "low_views": total_low,
            "high_views": total_high,
            "cost_per_1k_expected_views": round(1000.0 * spent / max(total_exp, 1), 2),
        },
        "top_rising_topics": [
            {"topic": t, "pred_log_growth": float(top_topic_scores[t])}
            for t in top10_topics
        ],
        "chosen": chosen,
        "rejected": rejected[:12],
        "disagreements": disagreements[:10],
        "what_would_change_plan": [
            "Clearing a Campaign Auditor flag with verified platform analytics would allow flagged high-upside creators back into consideration.",
            f"Cutting the budget (e.g., to ₹{int(budget*0.6):,}) shifts spend toward smaller ₹5,000–₹40,000 creators with higher views-per-rupee.",
            "Lowering risk aversion boosts high-upside/volatile creators; raising it favors steadier creators with narrower 80% ranges.",
            "Adding actual sponsorship pricing or conversion data would replace the invented rate card.",
        ],
    }


def evaluate_plan_realized_views(plan_chosen, posts_df, plan_date_str):
    """Add up actual views of bought posts published in [plan_date, plan_date + 28d).
    Missing posts count as 0 (Appendix p. 15).
    """
    pd_ts = pd.Timestamp(plan_date_str, tz="UTC")
    end_ts = pd_ts + pd.Timedelta(days=28)
    window = posts_df[(posts_df["date_dt"] >= pd_ts) & (posts_df["date_dt"] < end_ts)]
    by_c = {cid: g.sort_values("date_dt")["views"].to_list() for cid, g in window.groupby("creator_id")}
    total = 0.0
    for item in plan_chosen:
        k = item["posts"]
        realized = by_c.get(item["creator_id"], [])[:k]
        total += sum(realized)  # missing posts count as 0
    return total


if __name__ == "__main__":
    plan = build_spending_plan("2026-08-31")
    print(json.dumps({
        "plan_date": plan["plan_date"],
        "budget": plan["budget"],
        "spent": plan["spent"],
        "eligible_creators": plan["eligible_creators"],
        "limits_check": plan["limits_check"],
        "totals": plan["totals"],
        "chosen_count": len(plan["chosen"]),
        "disagreements_count": len(plan["disagreements"]),
        "top_rising_topics": [t["topic"] for t in plan["top_rising_topics"][:5]],
    }, indent=2))
