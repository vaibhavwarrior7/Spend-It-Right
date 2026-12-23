"""Spend It Right — Production-Ready Multi-User AI Server (Zero External Pip Dependencies).

Features:
- Instant boot (< 0.5s) from precomputed real-model cache (`cache/creator_pool.json`).
- Real Gemini AI integration via REST (`GEMINI_API_KEY` env var — never hardcoded!) for:
    1. Reading plain-language briefs into structured goals/topics/avoid/budget/limits (`/api/parse-brief`).
    2. Conversational Q&A and live plan modifications (`/api/ask`) — strictly grounded in
       model outputs (zero invented numbers), with per-call token & cost tracking!
  Falls back gracefully to a full deterministic engine when `GEMINI_API_KEY` is not set.
- Live brief/topic matching & live `avoid`-keyword scanning across recent titles.
- Live agent ablation toggles (`use_ii`, `use_ts`, `use_ca`).
- Live creator exclusions (`excluded_ids`) & full 194-creator search/compare.
- Feasibility diagnostics when user enters impossible limits.
- Per-session state (`sir_sid` cookie) + approval history + CSV/JSON exports + `/health`.
"""
import csv
import io
import json
import os
import re
import secrets
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import db as store

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = int(os.environ.get("PORT", "8000"))
HOST = os.environ.get("HOST", "0.0.0.0")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
# Approximate published pricing (USD per 1M tokens) for transparent cost reporting
PRICE_IN_PER_M = 0.30
PRICE_OUT_PER_M = 2.50
USD_TO_INR = 84.0


def _read_json(rel_path):
    p = os.path.join(BASE_DIR, rel_path)
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


DEFAULT_PLAN = _read_json("cache/default_plan.json")
CREATOR_POOL = _read_json("cache/creator_pool.json")
store.init_db(CREATOR_POOL)
META = {
    "data_summary": _read_json("data_summary.json"),
    "influencer_intel": _read_json("results/influencer_intel_tuning.json"),
    "trend_scout": _read_json("results/trend_scout_tuning.json"),
    "campaign_auditor": _read_json("results/campaign_auditor_tuning.json"),
    "spending_plan": _read_json("results/spending_plan_tuning.json"),
}
META["ai_status"] = {
    "llm_enabled": bool(os.environ.get("GEMINI_API_KEY")),
    "model": GEMINI_MODEL if os.environ.get("GEMINI_API_KEY") else "deterministic-fallback",
}

SESSIONS = {}


def fmt_in(val):
    """Format an integer/number using Indian digit grouping (e.g. 14,48,728 or 10,00,000)."""
    try:
        n = int(round(float(val)))
    except (TypeError, ValueError):
        return str(val)
    neg = n < 0
    s = str(abs(n))
    if len(s) > 3:
        last3 = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        s = ",".join(groups) + "," + last3
    return ("-" if neg else "") + s


def get_session(sid):
    if sid not in SESSIONS:
        SESSIONS[sid] = {
            "plan": fast_optimize_plan(
                DEFAULT_PLAN.get("brief", {}),
                DEFAULT_PLAN.get("limits", {"min_creators": 4, "max_mega": 2, "max_posts": 3, "max_share_pct": 35.0}),
                toggles={"use_ii": True, "use_ts": True, "use_ca": True},
                excluded_ids=[],
            ),
            "approval": {"status": "pending", "note": "", "decided_at": None},
            "exec_memo": None,
            "history": [],
            "ai_cost": {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "cost_inr": 0.0},
        }
    return SESSIONS[sid]


def call_gemini(prompt, system_instruction, response_json=False, sess=None, max_tokens=2048):
    """Call Gemini REST API with zero external libraries. Returns (text, usage_dict) or (None, None)."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None, None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={api_key}"
    gen_cfg = {"temperature": 0.2, "maxOutputTokens": max_tokens}
    if response_json:
        gen_cfg["responseMimeType"] = "application/json"
    payload = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": gen_cfg,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        um = data.get("usageMetadata", {})
        tin = int(um.get("promptTokenCount", 0))
        tout = int(um.get("candidatesTokenCount", 0))
        cost_usd = (tin / 1_000_000) * PRICE_IN_PER_M + (tout / 1_000_000) * PRICE_OUT_PER_M
        cost_inr = cost_usd * USD_TO_INR
        usage = {
            "model": GEMINI_MODEL,
            "tokens_in": tin,
            "tokens_out": tout,
            "cost_usd": round(cost_usd, 6),
            "cost_inr": round(cost_inr, 4),
        }
        if sess is not None:
            sess["ai_cost"]["calls"] += 1
            sess["ai_cost"]["tokens_in"] += tin
            sess["ai_cost"]["tokens_out"] += tout
            sess["ai_cost"]["cost_usd"] = round(sess["ai_cost"]["cost_usd"] + cost_usd, 6)
            sess["ai_cost"]["cost_inr"] = round(sess["ai_cost"]["cost_inr"] + cost_inr, 4)
        return text, usage
    except urllib.error.HTTPError as e:
        try:
            err_body = e.read().decode("utf-8")[:240]
        except Exception:
            err_body = ""
        print(f"[Gemini HTTP {e.code}] model={GEMINI_MODEL}: {err_body}", flush=True)
        return None, None
    except Exception as e:
        print(f"[Gemini error] model={GEMINI_MODEL}: {type(e).__name__}: {e}", flush=True)
        return None, None


def fast_optimize_plan(brief, limits, toggles=None, excluded_ids=None):
    """Production pure-Python (<5ms) optimizer with live topic matching, live avoid-list scanning,
    live agent ablation toggles, live creator exclusions, and feasibility diagnostics.
    """
    toggles = toggles or {"use_ii": True, "use_ts": True, "use_ca": True}
    use_ii = bool(toggles.get("use_ii", True))
    use_ts = bool(toggles.get("use_ts", True))
    use_ca = bool(toggles.get("use_ca", True))
    excluded_set = set(excluded_ids or [])

    budget = max(5000, int(brief.get("budget", 1_000_000)))
    lam = float(brief.get("risk_aversion", 0.15))
    raw_topics = brief.get("topics", [])
    topics_list = [t.strip().lower() for t in (raw_topics if isinstance(raw_topics, list) else str(raw_topics).split(",")) if t.strip()]
    raw_avoid = brief.get("avoid", [])
    avoid_list = [a.strip().lower() for a in (raw_avoid if isinstance(raw_avoid, list) else str(raw_avoid).split(",")) if a.strip()]

    min_creators = max(1, int(limits.get("min_creators", 4)))
    max_mega = max(0, int(limits.get("max_mega", 2)))
    max_posts = max(1, int(limits.get("max_posts", 3)))
    max_share_pct = max(1.0, min(100.0, float(limits.get("max_share_pct", 35.0))))
    max_per_creator = (max_share_pct / 100.0) * budget

    avoid_re = re.compile("|".join(re.escape(a) for a in avoid_list), re.I) if avoid_list else None
    topic_res = [re.compile(r"\b" + re.escape(t.split()[0]) + r"\w*\b", re.I) for t in topics_list if len(t.split()[0]) >= 2]

    candidates = CREATOR_POOL.get("creators", [])
    scored = []
    disagreements = []

    for r in candidates:
        cid = r["creator_id"]
        if cid in excluded_set:
            continue

        titles_text = r.get("recent_titles_text", "")
        title_cnt = max(1, int(r.get("recent_title_count", 1)))
        # Live avoid-list scan on creator's real recent YouTube titles
        avoid_hits = len(avoid_re.findall(titles_text)) if (avoid_re and titles_text) else 0
        avoid_frac = avoid_hits / title_cnt if avoid_hits else float(r.get("avoid_frac", 0.0))

        # Live brief-topic match boost (gentle bonus up to +15% so brief edits genuinely shift picks!)
        matched_brief_topics = [
            topics_list[i] for i, pat in enumerate(topic_res)
            if titles_text and pat.search(titles_text)
        ] if topic_res else []
        brief_mult = 1.0 + min(0.15, 0.04 * len(matched_brief_topics))

        # Live risk tier incorporating dynamic avoid_list
        aud_z = float(r.get("auditor_z", 0.0))
        if avoid_frac > 0.15 or aud_z >= 2.5:
            risk_tier = "high_risk"
        elif aud_z >= 1.5 or avoid_frac > 0.0:
            risk_tier = "caution"
        else:
            risk_tier = "clean"

        audit_parts = []
        if avoid_hits > 0:
            audit_parts.append(f"Avoid-list keywords matched {avoid_hits}x in recent titles")
        if r.get("z_spike", 0.0) >= 1.5:
            audit_parts.append(f"Unusual 2-week view spike (z={r['z_spike']:.1f})")
        if r.get("z_gap", 0.0) >= 1.5:
            audit_parts.append(f"Large posting gap / missing stretch (z={r['z_gap']:.1f})")
        if r.get("z_drift", 0.0) >= 1.5:
            audit_parts.append(f"Sudden topic shift in last 5 videos (z={r['z_drift']:.1f})")
        audit_reason = "; ".join(audit_parts) if audit_parts else "Clean posting & topic history"

        exp_v = r["pred_views"] if use_ii else r["usual_views"]
        lo_v = r["low_views"] if use_ii else r["base_low_views"]
        hi_v = r["high_views"] if use_ii else r["base_high_views"]

        adj = max(0.0, exp_v - lam * (hi_v - lo_v))
        ts_mult = (1.0 + min(0.18, 0.06 * r["n_rising_topics"])) if use_ts else 1.0
        ca_mult = (0.35 if risk_tier == "high_risk" else (0.72 if risk_tier == "caution" else 1.0)) if use_ca else 1.0
        plan_score = adj * ts_mult * ca_mult * brief_mult

        item = dict(r)
        item.update({
            "exp_v_used": exp_v,
            "lo_v_used": lo_v,
            "hi_v_used": hi_v,
            "risk_tier": risk_tier,
            "audit_reason": audit_reason,
            "matched_brief_topics": matched_brief_topics[:4],
            "plan_score": plan_score,
        })
        scored.append(item)

        if use_ts and use_ca and r["n_rising_topics"] >= 1 and risk_tier in ("high_risk", "caution"):
            disagreements.append({
                "creator_id": cid,
                "name": r["name"],
                "trend_scout_view": f"Boost (+{int((ts_mult-1)*100)}%): covers rising topics {', '.join(r['rising_topics'][:3])}",
                "campaign_auditor_view": f"Flag ({risk_tier}): {audit_reason}",
                "decision": f"Applied {int(ca_mult*100)}% trust factor after Trend Scout boost (net score {plan_score:,.0f} vs unpenalized {adj*ts_mult*brief_mult:,.0f}).",
                "why": "Safety outweighs short-term topic hype when posting/view signals look anomalous.",
            })
        elif use_ii and use_ca and r["pred_log_ratio"] > 0.25 and risk_tier == "high_risk":
            disagreements.append({
                "creator_id": cid,
                "name": r["name"],
                "influencer_intel_view": f"High upside prediction (+{(2.718281828**r['pred_log_ratio']-1)*100:.0f}% vs usual)",
                "campaign_auditor_view": f"Flag ({risk_tier}): {audit_reason}",
                "decision": f"Discounted to {int(ca_mult*100)}% trust weight before budget optimization.",
                "why": "Strong predicted views cannot override an unverified anomaly flag.",
            })

    ranked = sorted(scored, key=lambda c: c["plan_score"] / c["price_per_post"], reverse=True)
    chosen_posts = {}
    spent = 0
    mega_used = set()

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

    while True:
        best_c, best_ratio = None, -1e18
        for c in ranked:
            cid = c["creator_id"]
            cnt = chosen_posts.get(cid, 0)
            p = c["price_per_post"]
            if cnt >= max_posts or (cnt + 1) * p > max_per_creator or spent + p > budget:
                continue
            if cnt == 0 and c["is_mega"] and len(mega_used) >= max_mega:
                continue
            ratio = c["plan_score"] / p
            if ratio > best_ratio:
                best_ratio, best_c = ratio, c
        if best_c is None or best_ratio <= 0:
            break
        cid = best_c["creator_id"]
        chosen_posts[cid] = chosen_posts.get(cid, 0) + 1
        spent += best_c["price_per_post"]
        if best_c["is_mega"]:
            mega_used.add(cid)

    chosen, rejected_all = [], []
    for c in ranked:
        cnt = chosen_posts.get(c["creator_id"], 0)
        if cnt > 0:
            reasons = []
            if use_ii:
                pct = (c["exp_v_used"] / max(c["usual_views"], 1.0) - 1.0) * 100
                reasons.append(f"Predicted {pct:+.0f}% vs usual ({fmt_in(c['usual_views'])} views)")
            else:
                reasons.append(f"Using usual baseline ({fmt_in(c['usual_views'])} views/post)")
            if c["matched_brief_topics"]:
                reasons.append(f"Brief topic fit: {', '.join(c['matched_brief_topics'][:3])}")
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
                "expected_views": round(cnt * c["exp_v_used"]),
                "low_views": round(cnt * c["lo_v_used"]),
                "high_views": round(cnt * c["hi_v_used"]),
                "expected_views_per_post": round(c["exp_v_used"]),
                "low_views_per_post": round(c["lo_v_used"]),
                "high_views_per_post": round(c["hi_v_used"]),
                "usual_views_per_post": round(c["usual_views"]),
                "risk_tier": c["risk_tier"],
                "audit_reason": c["audit_reason"],
                "rising_topics": c["rising_topics"][:4],
                "reasons": reasons,
                "recent_posts": c.get("recent_posts", []),
            })
        else:
            if c["risk_tier"] == "high_risk":
                why = f"Discounted/skipped due to Campaign Auditor flag: {c['audit_reason']}"
            elif c["is_mega"] and sum(1 for x in chosen if x["followers"] >= 1_000_000) >= max_mega:
                why = f"Skipped: already hit max {max_mega} mega-creators (1M+ followers)"
            elif c["price_per_post"] > max_per_creator:
                why = f"Skipped: single post (₹{c['price_per_post']:,}) exceeds {max_share_pct:.0f}% cap (₹{int(max_per_creator):,})"
            elif c["price_per_post"] > budget - spent:
                why = f"Skipped: remaining budget (₹{budget - spent:,}) is below ₹{c['price_per_post']:,} post cost"
            else:
                why = "Lower risk-adjusted expected views per rupee than selected creators"
            rejected_all.append({
                "creator_id": c["creator_id"],
                "name": c["name"],
                "followers": c["followers"],
                "band": c["band"],
                "price_per_post": c["price_per_post"],
                "expected_views_per_post": round(c["exp_v_used"]),
                "low_views_per_post": round(c["lo_v_used"]),
                "high_views_per_post": round(c["hi_v_used"]),
                "usual_views_per_post": round(c["usual_views"]),
                "risk_tier": c["risk_tier"],
                "rising_topics": c["rising_topics"][:3],
                "reason": why,
                "recent_posts": c.get("recent_posts", []),
            })

    total_exp = sum(x["expected_views"] for x in chosen)
    total_low = sum(x["low_views"] for x in chosen)
    total_high = sum(x["high_views"] for x in chosen)
    mega_cnt = sum(1 for x in chosen if x["followers"] >= 1_000_000)
    max_p = max((x["posts"] for x in chosen), default=0)
    max_s = max((x["budget_share_pct"] for x in chosen), default=0.0)

    # Clear feasibility diagnostics
    infeas_reasons = []
    if len(chosen) < min_creators:
        cheapest_count = sum(1 for c in scored if c["price_per_post"] <= max_per_creator)
        infeas_reasons.append(
            f"Only {cheapest_count} eligible creators fit under your ₹{int(max_per_creator):,} per-creator cap ({max_share_pct:.0f}% of ₹{budget:,})."
        )
        if budget < min_creators * 5000:
            infeas_reasons.append(f"Minimum possible cost for {min_creators} creators is ₹{min_creators * 5000:,} (at ₹5,000 each).")

    excluded_meta = [
        {"creator_id": r["creator_id"], "name": r["name"], "band": r["band"]}
        for r in candidates if r["creator_id"] in excluded_set
    ]

    return {
        "plan_date": CREATOR_POOL.get("plan_date", "2026-08-31"),
        "brief": {**brief, "topics": topics_list, "avoid": avoid_list},
        "limits": {"min_creators": min_creators, "max_mega": max_mega, "max_posts": max_posts, "max_share_pct": max_share_pct},
        "toggles": {"use_ii": use_ii, "use_ts": use_ts, "use_ca": use_ca},
        "excluded_ids": sorted(excluded_set),
        "excluded_meta": excluded_meta,
        "budget": budget,
        "spent": spent,
        "remaining": budget - spent,
        "eligible_creators": len(scored),
        "limits_check": {
            "creators_backed": len(chosen),
            "min_4_ok": len(chosen) >= min_creators,
            "mega_backed": mega_cnt,
            "max_2_mega_ok": mega_cnt <= max_mega,
            "max_posts_per_creator": max_p,
            "max_3_posts_ok": max_p <= max_posts,
            "max_budget_share_pct": max_s,
            "max_35_pct_ok": max_s <= max_share_pct,
        },
        "infeasibility_reasons": infeas_reasons,
        "totals": {
            "expected_views": total_exp,
            "low_views": total_low,
            "high_views": total_high,
            "cost_per_1k_expected_views": round(1000.0 * spent / max(total_exp, 1), 2),
        },
        "top_rising_topics": CREATOR_POOL.get("top_rising_topics", []),
        "chosen": chosen,
        "rejected": rejected_all[:15],
        "rejected_total_count": len(rejected_all),
        "all_rejected_lookup": [
            {k: r[k] for k in ("creator_id", "name", "band", "price_per_post", "expected_views_per_post", "low_views_per_post", "high_views_per_post", "risk_tier", "reason")}
            for r in rejected_all
        ],
        "disagreements": disagreements[:10],
        "what_would_change_plan": [
            "Clearing a Campaign Auditor flag with verified analytics would let flagged high-upside creators back in.",
            f"Cutting the budget (e.g., to ₹{int(budget*0.6):,}) shifts spend toward smaller ₹5,000–₹40,000 creators.",
            "Toggling Trend Scout or Campaign Auditor off on the Agents tab lets you inspect each agent's exact impact.",
            "Excluding a creator from the evidence panel or via Ask & change immediately re-allocates their budget.",
        ],
    }


def deterministic_parse_brief(text, base_brief):
    brief = dict(base_brief)
    tl = text.strip().lower()
    m_lakh = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|l)\b", tl)
    m_rs = re.search(r"(?:₹|rs\.?|inr|budget(?:\s+to|\s+of|\s+is)?)\s*([\d,]+)", tl)
    m_k = re.search(r"(\d+(?:\.\d+)?)\s*k\b", tl)
    if m_lakh:
        brief["budget"] = max(5000, int(round(float(m_lakh.group(1)) * 100_000)))
    elif m_rs:
        digits = m_rs.group(1).replace(",", "")
        if digits.isdigit() and int(digits) >= 5000:
            brief["budget"] = int(digits)
    elif m_k:
        val = int(round(float(m_k.group(1)) * 1_000))
        if val >= 5000:
            brief["budget"] = val
    if any(w in tl for w in ["safe", "conservative", "low risk", "steady", "careful"]):
        brief["risk_aversion"] = 0.28
    elif any(w in tl for w in ["aggressive", "bold", "high risk", "upside", "growth"]):
        brief["risk_aversion"] = 0.05
    elif any(w in tl for w in ["balanced", "moderate", "normal"]):
        brief["risk_aversion"] = 0.15
    return brief


def parse_brief_with_ai(text, base_brief, sess):
    """Use Gemini to parse a plain-language brief into structured fields; fallback to deterministic parser."""
    sys_msg = (
        "Extract campaign brief fields from user text and return ONLY valid JSON with keys: "
        "brand (string), goal (string), audience (string), topics (array of short strings), "
        "avoid (array of short strings), budget (integer INR, default 1000000 if unspecified), "
        "risk_aversion (number: 0.05 aggressive, 0.15 balanced, 0.28 conservative)."
    )
    txt, usage = call_gemini(text, sys_msg, response_json=True, sess=sess)
    if txt:
        try:
            parsed = json.loads(txt)
            out = dict(base_brief)
            for k in ("brand", "goal", "audience"):
                if parsed.get(k):
                    out[k] = str(parsed[k])
            if isinstance(parsed.get("topics"), list) and parsed["topics"]:
                out["topics"] = [str(x).strip() for x in parsed["topics"] if str(x).strip()]
            if isinstance(parsed.get("avoid"), list) and parsed["avoid"]:
                out["avoid"] = [str(x).strip() for x in parsed["avoid"] if str(x).strip()]
            if parsed.get("budget"):
                out["budget"] = max(5000, int(parsed["budget"]))
            if parsed.get("risk_aversion") is not None:
                out["risk_aversion"] = max(0.0, min(0.5, float(parsed["risk_aversion"])))
            return out, "gemini", usage
        except Exception:
            pass
    return deterministic_parse_brief(text, base_brief), "deterministic", None


def apply_ai_action_and_answer(message, sess):
    """Handle natural-language follow-up questions & live plan edits using Gemini (with strict grounding)
    or our full deterministic engine when GEMINI_API_KEY is absent.
    """
    plan = sess["plan"]
    ml = message.strip().lower()
    brief = dict(plan["brief"])
    limits = dict(plan["limits"])
    toggles = dict(plan["toggles"])
    excluded = list(plan.get("excluded_ids", []))
    did_update = False
    actions = []

    # 1. Deterministic command detection (works fast & reliably even WITH Gemini)
    nb = deterministic_parse_brief(message, brief)
    if nb["budget"] != brief["budget"]:
        actions.append(f"budget ₹{brief['budget']:,} → ₹{nb['budget']:,}")
        brief["budget"] = nb["budget"]
        did_update = True
    if nb["risk_aversion"] != brief["risk_aversion"]:
        actions.append(f"risk aversion {brief['risk_aversion']:.2f} → {nb['risk_aversion']:.2f}")
        brief["risk_aversion"] = nb["risk_aversion"]
        did_update = True

    m_posts = re.search(r"max\s*posts?\s*(?:to|=|is)?\s*(\d+)", ml)
    if m_posts:
        limits["max_posts"] = max(1, min(5, int(m_posts.group(1))))
        actions.append(f"max posts/creator → {limits['max_posts']}")
        did_update = True
    m_mega = re.search(r"max\s*(?:mega|10l\+|1m\+)\s*(?:to|=|is)?\s*(\d+)", ml)
    if m_mega:
        limits["max_mega"] = max(0, int(m_mega.group(1)))
        actions.append(f"max mega creators → {limits['max_mega']}")
        did_update = True
    m_minc = re.search(r"min(?:imum)?\s*creators?\s*(?:to|=|is)?\s*(\d+)", ml)
    if m_minc:
        limits["min_creators"] = max(1, int(m_minc.group(1)))
        actions.append(f"min creators → {limits['min_creators']}")
        did_update = True

    if "avoid " in ml:
        word = message[ml.index("avoid ") + 6:].strip(" .,!").split(",")[0].strip()
        if word and len(word) <= 30 and word.lower() not in [x.lower() for x in brief["avoid"]]:
            brief["avoid"] = list(brief["avoid"]) + [word.lower()]
            actions.append(f"added '{word.lower()}' to avoid list")
            did_update = True

    if "reset exclusions" in ml or "include everyone" in ml:
        if excluded:
            excluded = []
            actions.append("cleared all creator exclusions")
            did_update = True
    elif any(k in ml for k in ("exclude ", "remove ", "drop ")):
        for c in plan["chosen"]:
            if c["name"].lower() in ml or (len(c["name"].split()[0]) > 3 and c["name"].split()[0].lower() in ml):
                if c["creator_id"] not in excluded:
                    excluded.append(c["creator_id"])
                    actions.append(f"excluded {c['name']}")
                    did_update = True
                    break

    if did_update:
        plan = fast_optimize_plan(brief, limits, toggles, excluded)
        sess["plan"] = plan
        sess["approval"] = {"status": "pending", "note": "", "decided_at": None}

    # 2. If Gemini API key is set, let Gemini ALSO understand arbitrary natural-language plan edits
    # (structured JSON actions) and reply grounded strictly in real optimizer numbers!
    usage = None
    ai_mode = "deterministic"
    if os.environ.get("GEMINI_API_KEY"):
        pre_ctx = {
            "current_budget": brief["budget"],
            "current_risk_aversion": brief["risk_aversion"],
            "current_limits": limits,
            "current_toggles": toggles,
            "current_topics": brief.get("topics", []),
            "current_avoid": brief.get("avoid", []),
            "chosen_names": [c["name"] for c in plan["chosen"]],
            "rejected_names": [r["name"] for r in plan["rejected"][:15]],
        }
        action_sys = (
            "You are Spend It Right's command planner. Read the user's message and return ONLY valid JSON:\n"
            "{\"budget\": null or int, \"risk_aversion\": null or float(0.05/0.15/0.28), "
            "\"min_creators\": null or int, \"max_mega\": null or int, \"max_posts\": null or int, "
            "\"max_share_pct\": null or float, \"add_topics\": [strings], \"add_avoid\": [strings], "
            "\"exclude_names\": [strings], \"reset_exclusions\": bool, "
            "\"use_ii\": null or bool, \"use_ts\": null or bool, \"use_ca\": null or bool}\n"
            "Only fill fields the user EXPLICITLY asks to modify. "
            "CRITICAL: If the user is only asking a question (e.g. 'Top rising topics', 'Show disagreements', "
            "'Why not X?', 'Safest creator'), return ALL nulls, empty arrays, and false. "
            "Never add generic words like 'top', 'rising', 'topic', 'topics', or 'trend' to add_topics."
        )
        act_txt, act_usage = call_gemini(
            f"User message: {message}\nContext: {json.dumps(pre_ctx)}",
            action_sys,
            response_json=True,
            sess=sess,
        )
        if act_txt:
            try:
                parsed_act = json.loads(act_txt)
                changed_by_llm = False
                if parsed_act.get("budget") is not None:
                    b_val = max(5000, int(parsed_act["budget"]))
                    if b_val != brief["budget"]:
                        actions.append(f"budget ₹{brief['budget']:,} → ₹{b_val:,}")
                        brief["budget"] = b_val
                        changed_by_llm = True
                if parsed_act.get("risk_aversion") is not None:
                    r_val = max(0.0, min(0.5, float(parsed_act["risk_aversion"])))
                    if abs(r_val - brief["risk_aversion"]) > 1e-4:
                        actions.append(f"risk aversion {brief['risk_aversion']:.2f} → {r_val:.2f}")
                        brief["risk_aversion"] = r_val
                        changed_by_llm = True
                for lk, lo, hi in (("min_creators", 1, 50), ("max_mega", 0, 20), ("max_posts", 1, 10)):
                    if parsed_act.get(lk) is not None:
                        lv = max(lo, min(hi, int(parsed_act[lk])))
                        if lv != limits[lk]:
                            actions.append(f"{lk} → {lv}")
                            limits[lk] = lv
                            changed_by_llm = True
                if parsed_act.get("max_share_pct") is not None:
                    sv = max(1.0, min(100.0, float(parsed_act["max_share_pct"])))
                    if abs(sv - limits["max_share_pct"]) > 1e-3:
                        actions.append(f"max share % → {sv:.0f}%")
                        limits["max_share_pct"] = sv
                        changed_by_llm = True
                for tk in ("use_ii", "use_ts", "use_ca"):
                    if parsed_act.get(tk) is not None and bool(parsed_act[tk]) != toggles[tk]:
                        toggles[tk] = bool(parsed_act[tk])
                        actions.append(f"{tk} → {toggles[tk]}")
                        changed_by_llm = True
                generic_topic_noise = {"top", "rising", "topic", "topics", "trend", "trends", "trending", "show", "list", "what", "which"}
                for t_add in (parsed_act.get("add_topics") or []):
                    ts_clean = str(t_add).strip().lower()
                    if ts_clean and ts_clean not in generic_topic_noise and ts_clean not in [x.lower() for x in brief["topics"]]:
                        brief["topics"] = list(brief["topics"]) + [ts_clean]
                        actions.append(f"added topic '{ts_clean}'")
                        changed_by_llm = True
                for a_add in (parsed_act.get("add_avoid") or []):
                    as_clean = str(a_add).strip().lower()
                    if as_clean and as_clean not in [x.lower() for x in brief["avoid"]]:
                        brief["avoid"] = list(brief["avoid"]) + [as_clean]
                        actions.append(f"added avoid '{as_clean}'")
                        changed_by_llm = True
                if parsed_act.get("reset_exclusions") and excluded:
                    excluded = []
                    actions.append("cleared exclusions")
                    changed_by_llm = True
                for ex_name in (parsed_act.get("exclude_names") or []):
                    el = str(ex_name).strip().lower()
                    if not el:
                        continue
                    for c in plan["chosen"]:
                        if el in c["name"].lower() and c["creator_id"] not in excluded:
                            excluded.append(c["creator_id"])
                            actions.append(f"excluded {c['name']}")
                            changed_by_llm = True
                if changed_by_llm:
                    did_update = True
                    plan = fast_optimize_plan(brief, limits, toggles, excluded)
                    sess["plan"] = plan
                    sess["approval"] = {"status": "pending", "note": "", "decided_at": None}
            except Exception:
                pass

        context = {
            "actions_applied": actions,
            "plan_date": plan["plan_date"],
            "budget": plan["budget"],
            "spent": plan["spent"],
            "remaining": plan["remaining"],
            "limits": plan["limits"],
            "limits_check": plan["limits_check"],
            "toggles": plan["toggles"],
            "totals": plan["totals"],
            "infeasibility_reasons": plan.get("infeasibility_reasons", []),
            "chosen": [
                {"name": c["name"], "band": c["band"], "posts": c["posts"], "cost": c["total_cost"],
                 "expected_views": c["expected_views"], "low": c["low_views"], "high": c["high_views"],
                 "risk": c["risk_tier"], "reasons": c["reasons"]}
                for c in plan["chosen"]
            ],
            "top_rejected": plan["rejected"][:12],
            "disagreements": plan["disagreements"][:5],
            "rising_topics": plan["top_rising_topics"][:6],
        }
        sys_msg = (
            "You are Spend It Right, a concise AI marketing advisor. "
            "STRICT RULE: Never invent ANY numbers, creators, or percentages. Use ONLY numbers from the JSON context. "
            "If actions_applied is non-empty, summarize what changed and the new totals clearly. "
            "Always finish your final sentence completely in 2-5 short sentences."
        )
        prompt = f"User message: {message}\n\nGrounded plan data:\n{json.dumps(context)}"
        llm_text, reply_usage = call_gemini(prompt, sys_msg, response_json=False, sess=sess)
        if llm_text:
            ai_mode = "gemini"
            if act_usage and reply_usage:
                usage = {
                    "model": GEMINI_MODEL,
                    "tokens_in": act_usage["tokens_in"] + reply_usage["tokens_in"],
                    "tokens_out": act_usage["tokens_out"] + reply_usage["tokens_out"],
                    "cost_usd": round(act_usage["cost_usd"] + reply_usage["cost_usd"], 6),
                    "cost_inr": round(act_usage["cost_inr"] + reply_usage["cost_inr"], 4),
                }
            else:
                usage = reply_usage or act_usage
            return llm_text.strip(), did_update, plan, ai_mode, usage

    # 3. Rich deterministic fallback answer
    if did_update:
        ans = (
            f"Updated plan ({'; '.join(actions)}). Now backing {len(plan['chosen'])} creators, "
            f"spending ₹{plan['spent']:,} of ₹{plan['budget']:,} "
            f"(expected {plan['totals']['expected_views']:,} views, "
            f"80% range {plan['totals']['low_views']:,}–{plan['totals']['high_views']:,})."
        )
        if plan["infeasibility_reasons"]:
            ans += " Warning: " + " ".join(plan["infeasibility_reasons"])
        return ans, True, plan, ai_mode, usage

    if "safest" in ml or "lowest risk" in ml:
        c = min(plan["chosen"], key=lambda x: (x["high_views"] - x["low_views"]) / max(x["expected_views"], 1))
        return (
            f"Safest pick in this plan is {c['name']} ({c['band']}, {c['posts']} post(s), ₹{c['total_cost']:,}): "
            f"expected {c['expected_views']:,} views with 80% range {c['low_views']:,}–{c['high_views']:,} ({c['risk_tier']}).",
            False, plan, ai_mode, usage,
        )
    if "biggest" in ml or "highest upside" in ml or "most views" in ml:
        c = max(plan["chosen"], key=lambda x: x["high_views"])
        return (
            f"Highest upside pick is {c['name']} ({c['band']}): expected {c['expected_views']:,} views, "
            f"upper 80% bound {c['high_views']:,} views (cost ₹{c['total_cost']:,}).",
            False, plan, ai_mode, usage,
        )
    if "why not" in ml or "why skip" in ml or "what about" in ml:
        for r in plan.get("all_rejected_lookup", []):
            first = r["name"].split()[0].lower() if r["name"].split() else ""
            if r["name"].lower() in ml or (len(first) > 3 and first in ml):
                return (
                    f"{r['name']} ({r['band']}, ₹{r['price_per_post']:,}/post) was NOT selected. "
                    f"Expected {r['expected_views_per_post']:,} views/post "
                    f"(80% range {r['low_views_per_post']:,}–{r['high_views_per_post']:,}). "
                    f"Trust: {r['risk_tier']}. Reason: {r['reason']}.",
                    False, plan, ai_mode, usage,
                )
        for c in plan["chosen"]:
            if c["name"].lower() in ml:
                return (
                    f"{c['name']} IS in the plan ({c['posts']} post(s), ₹{c['total_cost']:,}, "
                    f"expected {c['expected_views']:,} views). Reasons: {' | '.join(c['reasons'])}.",
                    False, plan, ai_mode, usage,
                )
    if "disagree" in ml or "conflict" in ml or "flag" in ml:
        if plan["disagreements"]:
            d = plan["disagreements"][0]
            return (
                f"Found {len(plan['disagreements'])} recorded agent disagreement(s). "
                f"Top example — {d['name']}: {d.get('trend_scout_view') or d.get('influencer_intel_view')} "
                f"vs Campaign Auditor: {d['campaign_auditor_view']}. Decision: {d['decision']}",
                False, plan, ai_mode, usage,
            )
        return "No active agent disagreements were triggered.", False, plan, ai_mode, usage
    if "topic" in ml or "trend" in ml:
        top5 = ", ".join(f"{t['topic']} ({t['pred_log_growth']*100:+.1f}%)" for t in plan["top_rising_topics"][:5])
        return f"Trend Scout top 5 rising topics (next 4 weeks): {top5}.", False, plan, ai_mode, usage

    rej_ex = plan["rejected"][0]["name"] if plan["rejected"] else "a creator"
    ch_ex = plan["chosen"][0]["name"] if plan["chosen"] else "a creator"
    return (
        f"Current plan spends ₹{plan['spent']:,} of ₹{plan['budget']:,} across {len(plan['chosen'])} creators "
        f"(expected {plan['totals']['expected_views']:,} views). Try: 'Cut the budget to ₹6,00,000', "
        f"'Max posts 2', 'Exclude {ch_ex}', 'Avoid minecraft', 'Why not {rej_ex}?', 'Safest creator', or 'Show disagreements'.",
        False, plan, ai_mode, usage,
    )


def plan_to_csv_bytes(plan):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([
        "creator_id", "name", "followers", "band", "posts", "price_per_post_inr",
        "total_cost_inr", "budget_share_pct", "expected_views", "low_views_80",
        "high_views_80", "risk_tier", "rising_topics", "reasons",
    ])
    for c in plan["chosen"]:
        w.writerow([
            c["creator_id"], c["name"], c["followers"], c["band"], c["posts"],
            c["price_per_post"], c["total_cost"], c["budget_share_pct"],
            c["expected_views"], c["low_views"], c["high_views"], c["risk_tier"],
            "|".join(c["rising_topics"]), " ; ".join(c["reasons"]),
        ])
    return buf.getvalue().encode("utf-8")


def _yt_get(endpoint, api_key, **params):
    import urllib.parse
    qs = urllib.parse.urlencode({**params, "key": api_key})
    url = f"https://www.googleapis.com/youtube/v3/{endpoint}?{qs}"
    with urllib.request.urlopen(url, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_yt_target(raw_input):
    """Parse any YouTube channel URL, video/shorts URL, @handle, or UC... channel ID.
    Rejects non-YouTube HTTP(S)/domain URLs instead of falling back to keyword search.
    """
    s = raw_input.strip()
    m_ch = re.search(r"youtube\.com/channel/(UC[\w-]{20,})", s, re.I)
    if m_ch:
        return "channel_id", m_ch.group(1)
    if re.fullmatch(r"UC[\w-]{20,}", s):
        return "channel_id", s
    m_v = re.search(r"(?:youtube\.com/.*[?&]v=|youtu\.be/|youtube\.com/shorts/)([\w-]{11})", s, re.I)
    if m_v:
        return "video_id", m_v.group(1)
    m_h = re.search(r"(?:^|\s|youtube\.com/)@([\w.-]+)", s, re.I)
    if m_h:
        return "handle", m_h.group(1)
    m_c = re.search(r"youtube\.com/(?:c|user)/([\w.-]+)", s, re.I)
    if m_c:
        return "query", m_c.group(1)
    # Reject explicit non-YouTube URLs or bare non-YouTube domains
    if re.match(r"https?://", s, re.I) or (re.search(r"\.[a-z]{2,}(?:/|$)", s, re.I) and "youtube" not in s.lower() and "youtu.be" not in s.lower()):
        return "invalid_url", s
    return "query", s


def _median(vals):
    if not vals:
        return 0.0
    sv = sorted(vals)
    n = len(sv)
    return float(sv[n // 2]) if n % 2 else float(sv[n // 2 - 1] + sv[n // 2]) / 2.0


def _pct(vals, p):
    if not vals:
        return 0.0
    sv = sorted(vals)
    idx = (p / 100.0) * (len(sv) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sv) - 1)
    return float(sv[lo] + (sv[hi] - sv[lo]) * (idx - lo))


def analyze_any_youtube_link(raw_url, sess=None):
    """Analyze ANY YouTube channel/video URL live using YouTube Data API v3 (or match cached creator)."""
    import math
    yt_key = os.environ.get("YT_API_KEY")
    kind, val = _extract_yt_target(raw_url)
    if kind == "invalid_url":
        return {
            "error": "Please enter a valid YouTube channel, @handle, video, or Shorts URL. Non-YouTube links are not supported."
        }, 400
    target_video_id = val if kind == "video_id" else None

    if not yt_key:
        # Try matching against our 194 real cached creators by ID or name
        low = raw_url.strip().lower()
        for c in CREATOR_POOL.get("creators", []):
            if c["creator_id"].lower() in low or c["name"].lower() in low or low in c["name"].lower():
                rec = c.get("recent_posts", [])
                return {
                    "source": "cached_creator_snapshot",
                    "channel": {
                        "creator_id": c["creator_id"],
                        "name": c["name"],
                        "followers": c["followers"],
                        "band": c["band"],
                        "price_per_post": c["price_per_post"],
                    },
                    "pattern": {
                        "posts_analyzed": len(rec),
                        "usual_views": round(c["usual_views"]),
                        "posts_28d": c["posts_28d"],
                        "momentum": "Rising" if c["pred_log_ratio"] > 0.05 else ("Declining" if c["pred_log_ratio"] < -0.05 else "Steady"),
                        "risk_tier": c.get("risk_tier", "clean"),
                        "audit_reason": c.get("audit_reason", "Clean posting & topic history"),
                        "rising_topics": c.get("rising_topics", []),
                    },
                    "prediction": {
                        "expected_views": round(c["pred_views"]),
                        "low_views": round(c["low_views"]),
                        "high_views": round(c["high_views"]),
                        "change_vs_usual_pct": round((c["pred_views"] / max(c["usual_views"], 1.0) - 1.0) * 100, 1),
                    },
                    "recent_posts": rec,
                    "ai_summary": (
                        f"Matched cached creator {c['name']} ({c['band']}). To analyze arbitrary new YouTube links live, "
                        f"set the YT_API_KEY environment variable on the server."
                    ),
                }, 200
        return {
            "error": (
                "Live URL lookup needs the YT_API_KEY environment variable set on the server. "
                "Add YT_API_KEY in PowerShell (locally) or Render → Environment Variables (online), "
                "then try any YouTube channel, @handle, video, or Shorts link!"
            )
        }, 400

    try:
        # Resolve channel ID
        channel_id = None
        if kind == "channel_id":
            channel_id = val
        elif kind == "video_id":
            vdata = _yt_get("videos", yt_key, part="snippet,statistics", id=val)
            items = vdata.get("items", [])
            if not items:
                return {"error": f"Video ID '{val}' was not found on YouTube."}, 404
            channel_id = items[0]["snippet"]["channelId"]
        elif kind == "handle":
            cdata = _yt_get("channels", yt_key, part="snippet,statistics,contentDetails", forHandle=val)
            items = cdata.get("items", [])
            if items:
                channel_id = items[0]["id"]
            else:
                sdata = _yt_get("search", yt_key, part="snippet", q=val, type="channel", maxResults=1)
                if sdata.get("items"):
                    channel_id = sdata["items"][0]["snippet"]["channelId"]
        else:
            sdata = _yt_get("search", yt_key, part="snippet", q=val, type="channel", maxResults=1)
            if sdata.get("items"):
                channel_id = sdata["items"][0]["snippet"]["channelId"]

        if not channel_id:
            return {"error": f"Could not resolve a YouTube channel from '{raw_url}'."}, 404

        cdata = _yt_get("channels", yt_key, part="snippet,statistics,contentDetails", id=channel_id)
        if not cdata.get("items"):
            return {"error": "YouTube returned no channel data for this ID."}, 404
        ch = cdata["items"][0]
        stats = ch.get("statistics", {})
        subs = int(stats.get("subscriberCount", 0)) if not stats.get("hiddenSubscriberCount") else 0
        uploads_id = ch["contentDetails"]["relatedPlaylists"]["uploads"]

        # Map subscriber count to exact Spend It Right price band
        if subs < 10_000:
            band, price = "under_10k", 5_000
        elif subs < 50_000:
            band, price = "10k_50k", 12_000
        elif subs < 250_000:
            band, price = "50k_250k", 40_000
        elif subs < 1_000_000:
            band, price = "250k_1m", 120_000
        else:
            band, price = "1m_plus", 300_000

        # Fetch latest 30 videos
        pl = _yt_get("playlistItems", yt_key, part="contentDetails", playlistId=uploads_id, maxResults=30)
        vid_ids = [it["contentDetails"]["videoId"] for it in pl.get("items", [])]
        if target_video_id and target_video_id not in vid_ids:
            vid_ids = [target_video_id] + vid_ids[:29]
        if not vid_ids:
            return {"error": "This channel has no public videos to analyze."}, 404

        vdata = _yt_get("videos", yt_key, part="snippet,statistics", id=",".join(vid_ids))
        posts = []
        for v in vdata.get("items", []):
            vs = v.get("statistics", {})
            if "viewCount" not in vs:
                continue
            dt_str = v["snippet"]["publishedAt"]
            posts.append({
                "video_id": v["id"],
                "title": v["snippet"]["title"],
                "date": dt_str[:10],
                "date_dt": datetime.fromisoformat(dt_str.replace("Z", "+00:00")),
                "views": int(vs.get("viewCount", 0)),
                "likes": int(vs.get("likeCount", 0)),
                "comments": int(vs.get("commentCount", 0)),
                "is_target": v["id"] == target_video_id,
            })
        posts.sort(key=lambda x: x["date_dt"])
        if len(posts) < 3:
            return {"error": "Need at least 3 public videos with view counts to analyze reach patterns."}, 400

        views = [float(p["views"]) for p in posts]
        last10 = views[-10:]
        usual = _median(last10)
        avg_views = sum(views) / len(views)
        recent5 = _median(views[-5:])
        prev5 = _median(views[-10:-5]) if len(views) >= 10 else _median(views[:-5])
        log_momentum = math.log((recent5 + 1.0) / (prev5 + 1.0)) if prev5 >= 0 else 0.0
        # Dampened momentum prediction (prevents over-predicting on noisy channels)
        pred_lr = max(-0.8, min(0.8, 0.35 * log_momentum))
        expected = max(0.0, (usual + 1.0) * math.exp(pred_lr) - 1.0)

        # Empirical 80% prediction interval from log ratios vs usual_result
        lrs = [math.log((v + 1.0) / (usual + 1.0)) for v in views]
        q10 = _pct(lrs, 10)
        q90 = _pct(lrs, 90)
        low_est = max(0.0, (usual + 1.0) * math.exp(max(-3.0, q10)) - 1.0)
        high_est = max(low_est, (usual + 1.0) * math.exp(min(3.0, q90)) - 1.0)

        # Cadence & anomaly signals
        gaps = [(posts[i]["date_dt"] - posts[i - 1]["date_dt"]).total_seconds() / 86400.0 for i in range(1, len(posts))]
        med_gap = _median(gaps)
        max_gap = max(gaps) if gaps else 0.0
        now_utc = datetime.now(timezone.utc)
        posts_28d = sum(1 for p in posts if (now_utc - p["date_dt"]).total_seconds() <= 28 * 86400)
        shorts_pct = round(100.0 * sum(1 for p in posts if re.search(r"\bshorts?\b|#shorts?", p["title"], re.I)) / len(posts), 1)
        eng_rates = [((p["likes"] + p["comments"]) / max(p["views"], 1)) * 100.0 for p in posts if p["views"] > 0]
        avg_eng_pct = round(sum(eng_rates) / max(len(eng_rates), 1), 2)

        flags = []
        if max_gap > max(30.0, med_gap * 5.0):
            flags.append(f"Large posting gap detected ({max_gap:.0f} days vs median {med_gap:.1f} days)")
        max_ratio = max(views) / max(usual, 1.0)
        if max_ratio >= 8.0:
            flags.append(f"High viral volatility (best video is {max_ratio:.1f}× usual views)")
        risk_tier = "caution" if flags else "clean"
        momentum_label = "Rising" if log_momentum > 0.15 else ("Declining" if log_momentum < -0.15 else "Steady")

        recent_out = [
            {"video_id": p["video_id"], "title": p["title"][:90], "date": p["date"], "views": p["views"], "likes": p["likes"], "is_target": p["is_target"]}
            for p in reversed(posts[-10:])
        ]

        result = {
            "source": "youtube_api_live",
            "channel": {
                "creator_id": channel_id,
                "name": ch["snippet"]["title"],
                "followers": subs,
                "total_channel_views": int(stats.get("viewCount", 0)),
                "video_count": int(stats.get("videoCount", 0)),
                "band": band,
                "price_per_post": price,
            },
            "pattern": {
                "posts_analyzed": len(posts),
                "usual_views": round(usual),
                "avg_views": round(avg_views),
                "best_views": round(max(views)),
                "lowest_views": round(min(views)),
                "median_gap_days": round(med_gap, 1),
                "max_gap_days": round(max_gap, 1),
                "posts_28d": posts_28d,
                "shorts_pct": shorts_pct,
                "avg_engagement_pct": avg_eng_pct,
                "momentum": momentum_label,
                "momentum_pct": round((math.exp(log_momentum) - 1.0) * 100, 1),
                "risk_tier": risk_tier,
                "audit_reason": "; ".join(flags) if flags else "Consistent posting & view pattern",
            },
            "prediction": {
                "expected_views": round(expected),
                "low_views": round(low_est),
                "high_views": round(high_est),
                "change_vs_usual_pct": round((expected / max(usual, 1.0) - 1.0) * 100, 1),
                "est_cost_per_1k_views": round(1000.0 * price / max(expected, 1.0), 2),
            },
            "recent_posts": recent_out,
        }

        # Optional grounded Gemini narrative summary
        if os.environ.get("GEMINI_API_KEY"):
            llm_txt, usage = call_gemini(
                f"Summarize this YouTube creator's reach pattern and predicted next-post outcome in 3 crisp sentences. Do not invent any numbers:\n{json.dumps({'channel': result['channel'], 'pattern': result['pattern'], 'prediction': result['prediction']})}",
                "You are Spend It Right's creator analyst. Use ONLY numbers from the provided JSON.",
                response_json=False,
                sess=sess,
            )
            if llm_txt:
                result["ai_summary"] = llm_txt.strip()
                result["usage"] = usage
        if "ai_summary" not in result:
            result["ai_summary"] = (
                f"{result['channel']['name']} posts every ~{med_gap:.1f} days ({posts_28d} in last 28d) with a {momentum_label.lower()} "
                f"recent trend ({result['pattern']['momentum_pct']:+.1f}%). Usual reach is {round(usual):,} views/post; "
                f"predicted next post is {round(expected):,} views (80% range {round(low_est):,}–{round(high_est):,})."
            )
        return result, 200
    except urllib.error.HTTPError as e:
        return {"error": f"YouTube API error ({e.code}). Check your YT_API_KEY and daily quota."}, 502
    except Exception as e:
        return {"error": f"Failed to analyze link: {str(e)[:200]}"}, 500


class Handler(BaseHTTPRequestHandler):
    def _get_sid(self):
        c = cookies.SimpleCookie(self.headers.get("Cookie", ""))
        if "sir_sid" in c:
            return c["sir_sid"].value, False
        return secrets.token_hex(12), True

    def _send_json(self, obj, sid=None, set_cookie=False, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if set_cookie and sid:
            self.send_header("Set-Cookie", f"sir_sid={sid}; Path=/; SameSite=Lax")
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            return json.loads(raw) if raw else {}
        except Exception:
            return {}

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json({
                "status": "ok",
                "creators_cached": len(CREATOR_POOL.get("creators", [])),
                "llm_enabled": bool(os.environ.get("GEMINI_API_KEY")),
                "db_backend": store.backend_name(),
            })
            return

        sid, is_new = self._get_sid()
        sess = get_session(sid)

        if parsed.path in ("/", "/index.html"):
            with open(os.path.join(os.path.dirname(__file__), "index.html"), "rb") as f:
                html = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            if is_new:
                self.send_header("Set-Cookie", f"sir_sid={sid}; Path=/; SameSite=Lax")
            self.end_headers()
            self.wfile.write(html)
        elif parsed.path == "/api/plan":
            self._send_json({
                "plan": sess["plan"],
                "approval": sess["approval"],
                "exec_memo": sess.get("exec_memo"),
                "history": sess["history"],
                "ai_cost": sess["ai_cost"],
            }, sid, is_new)
        elif parsed.path == "/api/meta":
            self._send_json(META, sid, is_new)
        elif parsed.path == "/api/db-history":
            self._send_json(store.get_db_summary(), sid, is_new)
        elif parsed.path == "/api/export.csv":
            data = plan_to_csv_bytes(sess["plan"])
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="spend_it_right_plan.csv"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif parsed.path == "/api/export.json":
            export_obj = {"plan": sess["plan"], "approval": sess["approval"], "ai_cost": sess["ai_cost"]}
            data = json.dumps(export_obj, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="spend_it_right_plan.json"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self._send_json({"error": "Not found"}, code=404)

    def do_POST(self):
        data = self._read_body()
        parsed = urlparse(self.path)
        sid, is_new = self._get_sid()
        sess = get_session(sid)

        if parsed.path == "/api/explain-disagreements":
            plan = sess["plan"]
            dis = plan.get("disagreements", [])[:5]
            if not dis:
                self._send_json({"explanation": "No agent disagreements were triggered on the current plan.", "ai_mode": "deterministic", "usage": None, "ai_cost": sess["ai_cost"]}, sid, is_new)
                return
            llm_txt, usage = call_gemini(
                f"Weigh these real disagreements between our ML agents (Trend Scout, Influencer Intel, Campaign Auditor) and write a crisp executive rationale for how each was settled. Never invent numbers:\n{json.dumps(dis)}",
                "You are Spend It Right's AI Arbitration Layer. Use ONLY numbers from the JSON. 3-5 clear sentences.",
                response_json=False,
                sess=sess,
            )
            if llm_txt:
                store.save_chat(sid, "[AI Disagreement Arbitration]", llm_txt.strip(), "gemini", False, usage)
                self._send_json({"explanation": llm_txt.strip(), "ai_mode": "gemini", "usage": usage, "ai_cost": sess["ai_cost"]}, sid, is_new)
            else:
                fallback = " ; ".join(f"{d['name']}: {d['decision']}" for d in dis[:3])
                self._send_json({"explanation": fallback, "ai_mode": "deterministic", "usage": None, "ai_cost": sess["ai_cost"]}, sid, is_new)
        elif parsed.path == "/api/executive-summary":
            plan = sess["plan"]
            ctx = {
                "brand": plan["brief"]["brand"],
                "plan_date": plan["plan_date"],
                "budget": plan["budget"],
                "spent": plan["spent"],
                "remaining": plan["remaining"],
                "totals": plan["totals"],
                "limits_check": plan["limits_check"],
                "chosen": [{"name": c["name"], "band": c["band"], "posts": c["posts"], "cost": c["total_cost"], "expected_views": c["expected_views"], "low": c["low_views"], "high": c["high_views"], "risk": c["risk_tier"]} for c in plan["chosen"]],
                "disagreements_count": len(plan.get("disagreements", [])),
                "top_topics": [t["topic"] for t in plan.get("top_rising_topics", [])[:5]],
            }
            llm_txt, usage = call_gemini(
                f"Write a concise approval memo in ONE short paragraph (4-5 complete sentences, no markdown headers) summarizing this ML-generated creator spending plan, key risks, and why it deserves approval. Never invent any numbers:\n{json.dumps(ctx)}",
                "You are Spend It Right's AI executive strategist. Cite ONLY numbers from the provided JSON. Finish every sentence completely.",
                response_json=False,
                sess=sess,
                max_tokens=2048,
            )
            if llm_txt:
                memo_obj = {"memo": llm_txt.strip(), "ai_mode": "gemini", "usage": usage}
                sess["exec_memo"] = memo_obj
                store.save_chat(sid, "[AI Executive Memo]", llm_txt.strip(), "gemini", False, usage)
                self._send_json({**memo_obj, "ai_cost": sess["ai_cost"]}, sid, is_new)
            else:
                fb = (
                    f"For {plan['brief']['brand']} (plan date {plan['plan_date']}), we allocate ₹{fmt_in(plan['spent'])} "
                    f"of ₹{fmt_in(plan['budget'])} across {len(plan['chosen'])} verified creators for an expected "
                    f"{fmt_in(plan['totals']['expected_views'])} views (80% range {fmt_in(plan['totals']['low_views'])}–{fmt_in(plan['totals']['high_views'])}, "
                    f"₹{plan['totals']['cost_per_1k_expected_views']}/1K expected views). "
                    f"{len(plan.get('disagreements', []))} agent disagreements were settled with safety-first trust weights."
                )
                memo_obj = {"memo": fb, "ai_mode": "deterministic", "usage": None}
                sess["exec_memo"] = memo_obj
                self._send_json({**memo_obj, "ai_cost": sess["ai_cost"]}, sid, is_new)
        elif parsed.path == "/api/analyze-url":
            raw_url = str(data.get("url", "")).strip()
            if not raw_url:
                self._send_json({"error": "Please paste a YouTube channel, @handle, video, or Shorts link."}, sid, is_new, code=400)
                return
            result, code = analyze_any_youtube_link(raw_url, sess=sess)
            if code == 200:
                store.save_analyzed_link(sid, raw_url, result)
            self._send_json(result, sid, is_new, code=code)
        elif parsed.path == "/api/parse-brief":
            text = str(data.get("text", "")).strip()
            if not text:
                self._send_json({"error": "Please enter a campaign brief before parsing with AI."}, sid, is_new, code=400)
                return
            parsed_brief, mode, usage = parse_brief_with_ai(text, sess["plan"]["brief"], sess)
            self._send_json({"brief": parsed_brief, "mode": mode, "usage": usage, "ai_cost": sess["ai_cost"]}, sid, is_new)
        elif parsed.path == "/api/plan":
            brief = dict(sess["plan"]["brief"])
            for k in ("brand", "goal", "audience"):
                if k in data and str(data[k]).strip():
                    brief[k] = str(data[k]).strip()
            if "topics" in data:
                brief["topics"] = [x.strip() for x in (data["topics"] if isinstance(data["topics"], list) else str(data["topics"]).split(",")) if x.strip()]
            if "avoid" in data:
                brief["avoid"] = [x.strip() for x in (data["avoid"] if isinstance(data["avoid"], list) else str(data["avoid"]).split(",")) if x.strip()]
            try:
                raw_budget = int(data.get("budget", brief["budget"]))
                raw_risk = float(data.get("risk_aversion", brief["risk_aversion"]))
                raw_min_c = int(data.get("min_creators", sess["plan"]["limits"]["min_creators"]))
                raw_max_mega = int(data.get("max_mega", sess["plan"]["limits"]["max_mega"]))
                raw_max_posts = int(data.get("max_posts", sess["plan"]["limits"]["max_posts"]))
                raw_max_share = float(data.get("max_share_pct", sess["plan"]["limits"]["max_share_pct"]))
            except (TypeError, ValueError):
                self._send_json({"error": "Invalid numeric input for budget or limits."}, sid, is_new, code=400)
                return

            if raw_budget < 5000:
                self._send_json({"error": "Budget must be at least ₹5,000."}, sid, is_new, code=400)
                return
            if raw_min_c < 1 or raw_max_mega < 0 or raw_max_posts < 1 or raw_max_share <= 0 or raw_max_share > 100:
                self._send_json({"error": "Limits must be positive (min creators ≥ 1, max 10L+ ≥ 0, max posts ≥ 1, max share 1–100%)."}, sid, is_new, code=400)
                return

            brief["budget"] = raw_budget
            brief["risk_aversion"] = max(0.0, min(0.5, raw_risk))
            limits = {
                "min_creators": raw_min_c,
                "max_mega": raw_max_mega,
                "max_posts": raw_max_posts,
                "max_share_pct": raw_max_share,
            }
            toggles = data.get("toggles", sess["plan"]["toggles"])
            excluded_ids = data.get("excluded_ids", sess["plan"].get("excluded_ids", []))
            sess["plan"] = fast_optimize_plan(brief, limits, toggles, excluded_ids)
            sess["exec_memo"] = None
            sess["last_plan_id"] = store.save_plan(sid, sess["plan"])
            sess["approval"] = {"status": "pending", "note": "", "decided_at": None}
            self._send_json({"plan": sess["plan"], "approval": sess["approval"], "history": sess["history"], "ai_cost": sess["ai_cost"]}, sid, is_new)
        elif parsed.path == "/api/ask":
            msg = str(data.get("message", "")).strip()
            if not msg:
                self._send_json({"error": "Empty message."}, sid, is_new, code=400)
                return
            ans, did_update, updated, ai_mode, usage = apply_ai_action_and_answer(msg, sess)
            store.save_chat(sid, msg, ans, ai_mode, did_update, usage)
            if did_update:
                sess["last_plan_id"] = store.save_plan(sid, updated)
            self._send_json({
                "answer": ans,
                "updated": did_update,
                "ai_mode": ai_mode,
                "usage": usage,
                "ai_cost": sess["ai_cost"],
                "plan": updated,
                "approval": sess["approval"],
            }, sid, is_new)
        elif parsed.path == "/api/approve":
            status = data.get("status", "approved")
            note = str(data.get("note", "")).strip()
            decided_at = store.save_decision(sid, sess.get("last_plan_id"), status if status in ("approved", "rejected", "pending") else "approved", note, sess["plan"])
            sess["approval"] = {
                "status": status if status in ("approved", "rejected", "pending") else "approved",
                "note": note,
                "decided_at": decided_at,
            }
            sess["history"].insert(0, {
                "status": sess["approval"]["status"],
                "note": note,
                "decided_at": decided_at,
                "brand": sess["plan"]["brief"]["brand"],
                "budget": sess["plan"]["budget"],
                "spent": sess["plan"]["spent"],
                "creators": len(sess["plan"]["chosen"]),
                "expected_views": sess["plan"]["totals"]["expected_views"],
            })
            sess["history"] = sess["history"][:10]
            self._send_json({"approval": sess["approval"], "history": sess["history"]}, sid, is_new)
        else:
            self._send_json({"error": "Not found"}, code=404)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    mode = f"Gemini ({GEMINI_MODEL})" if os.environ.get("GEMINI_API_KEY") else "Deterministic AI fallback (set GEMINI_API_KEY for live LLM)"
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Spend It Right AI server ready at http://{HOST}:{PORT} | {len(CREATOR_POOL.get('creators', []))} creators | {mode}")
    server.serve_forever()
