"""Spend It Right — Instant-Start Multi-User Web App Server (zero ML boot delay).

Loads precomputed real-model snapshots from cache/ in < 0.5 seconds and
re-optimizes budgets, risk preferences, and hard limits in < 5 milliseconds!
Every visitor gets their own independent session cookie (`sir_sid`) so
multiple people online can edit plans simultaneously without interfering.

Run: python app/server.py
Open: http://127.0.0.1:8000
"""
import csv
import io
import json
import os
import secrets
import sys
from datetime import datetime, timezone
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = int(os.environ.get("PORT", "8000"))
HOST = os.environ.get("HOST", "0.0.0.0")


def _read_json(rel_path):
    p = os.path.join(BASE_DIR, rel_path)
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


# Instant load (< 0.2s — pure JSON, zero pandas/sklearn boot delay!)
DEFAULT_PLAN = _read_json("cache/default_plan.json")
CREATOR_POOL = _read_json("cache/creator_pool.json")
META = {
    "data_summary": _read_json("data_summary.json"),
    "influencer_intel": _read_json("results/influencer_intel_tuning.json"),
    "trend_scout": _read_json("results/trend_scout_tuning.json"),
    "campaign_auditor": _read_json("results/campaign_auditor_tuning.json"),
    "spending_plan": _read_json("results/spending_plan_tuning.json"),
}

# Per-session state store (so multiple online users never overwrite each other)
SESSIONS = {}


def get_session(sid):
    if sid not in SESSIONS:
        SESSIONS[sid] = {
            "plan": DEFAULT_PLAN,
            "approval": {"status": "pending", "note": "", "decided_at": None},
        }
    return SESSIONS[sid]


def fast_optimize_plan(brief, limits):
    """Pure-Python (<5ms) uncertainty-aware budget optimizer over the precomputed ML creator pool."""
    budget = max(5000, int(brief.get("budget", 1_000_000)))
    lam = float(brief.get("risk_aversion", 0.15))
    min_creators = int(limits.get("min_creators", 4))
    max_mega = int(limits.get("max_mega", 2))
    max_posts = int(limits.get("max_posts", 3))
    max_share_pct = float(limits.get("max_share_pct", 35.0))
    max_per_creator = (max_share_pct / 100.0) * budget

    candidates = CREATOR_POOL.get("creators", [])
    scored = []
    disagreements = []

    for r in candidates:
        exp_v = r["pred_views"]
        lo_v = r["low_views"]
        hi_v = r["high_views"]
        adj = max(0.0, exp_v - lam * (hi_v - lo_v))
        ts_mult = 1.0 + min(0.18, 0.06 * r["n_rising_topics"])
        ca_mult = 0.35 if r["risk_tier"] == "high_risk" else (0.72 if r["risk_tier"] == "caution" else 1.0)
        plan_score = adj * ts_mult * ca_mult
        item = dict(r)
        item["plan_score"] = plan_score
        scored.append(item)

        if r["n_rising_topics"] >= 1 and r["risk_tier"] in ("high_risk", "caution"):
            disagreements.append({
                "creator_id": r["creator_id"],
                "name": r["name"],
                "trend_scout_view": f"Boost (+{int((ts_mult-1)*100)}%): covers rising topics {', '.join(r['rising_topics'][:3])}",
                "campaign_auditor_view": f"Flag ({r['risk_tier']}): {r['audit_reason']}",
                "decision": f"Applied {int(ca_mult*100)}% trust factor after Trend Scout boost (net score {plan_score:,.0f} vs unpenalized {adj*ts_mult:,.0f}).",
                "why": "Safety outweighs short-term topic hype when posting/view signals look anomalous.",
            })
        elif r["pred_log_ratio"] > 0.25 and r["risk_tier"] == "high_risk":
            disagreements.append({
                "creator_id": r["creator_id"],
                "name": r["name"],
                "influencer_intel_view": f"High upside prediction (+{(2.718281828**r['pred_log_ratio']-1)*100:.0f}% vs usual)",
                "campaign_auditor_view": f"Flag ({r['risk_tier']}): {r['audit_reason']}",
                "decision": f"Discounted to {int(ca_mult*100)}% trust weight before budget optimization.",
                "why": "Strong predicted views cannot override an unverified anomaly flag.",
            })

    # Phase 1: distinct creators up to min_creators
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

    # Phase 2: greedy additional posts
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

    chosen, rejected = [], []
    for c in ranked:
        cnt = chosen_posts.get(c["creator_id"], 0)
        if cnt > 0:
            pct = (c["pred_views"] / max(c["usual_views"], 1.0) - 1.0) * 100
            reasons = [f"Predicted {pct:+.0f}% vs usual ({c['usual_views']:,.0f} views)"]
            if c["rising_topics"]:
                reasons.append(f"Covers rising topics: {', '.join(c['rising_topics'][:3])}")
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
                "expected_views": round(cnt * c["pred_views"]),
                "low_views": round(cnt * c["low_views"]),
                "high_views": round(cnt * c["high_views"]),
                "expected_views_per_post": round(c["pred_views"]),
                "low_views_per_post": round(c["low_views"]),
                "high_views_per_post": round(c["high_views"]),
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
            elif c["price_per_post"] > max_per_creator:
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
                "expected_views_per_post": round(c["pred_views"]),
                "low_views_per_post": round(c["low_views"]),
                "high_views_per_post": round(c["high_views"]),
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

    return {
        "plan_date": CREATOR_POOL.get("plan_date", "2026-08-31"),
        "brief": brief,
        "limits": {"min_creators": min_creators, "max_mega": max_mega, "max_posts": max_posts, "max_share_pct": max_share_pct},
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
        "totals": {
            "expected_views": total_exp,
            "low_views": total_low,
            "high_views": total_high,
            "cost_per_1k_expected_views": round(1000.0 * spent / max(total_exp, 1), 2),
        },
        "top_rising_topics": CREATOR_POOL.get("top_rising_topics", []),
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


def parse_plain_language(text, base_brief):
    import re
    brief = dict(base_brief)
    tl = text.strip().lower()
    m_lakh = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lac|l)\b", tl)
    m_rs = re.search(r"(?:₹|rs\.?|inr|budget(?:\s+to|\s+of|\s+is)?)\s*([\d,]+)", tl)
    m_k = re.search(r"(\d+(?:\.\d+)?)\s*k\b", tl)
    if m_lakh:
        brief["budget"] = max(5000, int(round(float(m_lakh.group(1)) * 100_000)))
    elif m_rs:
        digits = m_rs.group(1).replace(",", "")
        if digits.isdigit() and int(digits) >= 20_000:
            brief["budget"] = int(digits)
    elif m_k:
        val = int(round(float(m_k.group(1)) * 1_000))
        if val >= 20_000:
            brief["budget"] = val

    if any(w in tl for w in ["safe", "conservative", "low risk", "steady", "careful"]):
        brief["risk_aversion"] = 0.28
    elif any(w in tl for w in ["aggressive", "bold", "high risk", "upside", "growth"]):
        brief["risk_aversion"] = 0.05
    elif any(w in tl for w in ["balanced", "moderate", "normal"]):
        brief["risk_aversion"] = 0.15
    return brief


def answer_question(message, plan):
    ml = message.strip().lower()
    new_brief = parse_plain_language(message, plan["brief"])
    changed = (
        new_brief["budget"] != plan["brief"]["budget"]
        or new_brief["risk_aversion"] != plan["brief"]["risk_aversion"]
    )
    if changed:
        updated = fast_optimize_plan(new_brief, plan["limits"])
        parts = []
        if new_brief["budget"] != plan["brief"]["budget"]:
            parts.append(f"budget updated from ₹{plan['brief']['budget']:,} to ₹{new_brief['budget']:,}")
        if new_brief["risk_aversion"] != plan["brief"]["risk_aversion"]:
            parts.append(f"risk aversion updated from {plan['brief']['risk_aversion']:.2f} to {new_brief['risk_aversion']:.2f}")
        ans = (
            f"Updated plan ({'; '.join(parts)}). Now backing {len(updated['chosen'])} creators, "
            f"spending ₹{updated['spent']:,} (expected {updated['totals']['expected_views']:,} views, "
            f"80% range {updated['totals']['low_views']:,}–{updated['totals']['high_views']:,})."
        )
        return ans, updated, True

    if "why not" in ml or "why skip" in ml or "what about" in ml or "why didn't" in ml:
        for r in plan["rejected"]:
            first = r["name"].split()[0].lower() if r["name"].split() else ""
            if r["name"].lower() in ml or (len(first) > 3 and first in ml):
                return (
                    f"{r['name']} ({r['band']}, ₹{r['price_per_post']:,}/post) was NOT selected. "
                    f"Expected views/post: {r['expected_views_per_post']:,} "
                    f"(80% range {r['low_views_per_post']:,}–{r['high_views_per_post']:,}). "
                    f"Trust tier: {r['risk_tier']}. Reason: {r['reason']}.",
                    plan, False,
                )
        for c in plan["chosen"]:
            if c["name"].lower() in ml:
                return (
                    f"{c['name']} IS in the plan ({c['posts']} post(s), ₹{c['total_cost']:,}, "
                    f"expected {c['expected_views']:,} views). Reasons: {' | '.join(c['reasons'])}.",
                    plan, False,
                )
    if "disagree" in ml or "conflict" in ml or "flag" in ml or "trust" in ml:
        if plan["disagreements"]:
            d = plan["disagreements"][0]
            return (
                f"Found {len(plan['disagreements'])} recorded agent disagreement(s). "
                f"Example — {d['name']}: {d.get('trend_scout_view') or d.get('influencer_intel_view')} "
                f"vs. Campaign Auditor: {d['campaign_auditor_view']}. Decision: {d['decision']}",
                plan, False,
            )
        return "No active agent disagreements were triggered.", plan, False
    if "topic" in ml or "trend" in ml:
        top5 = ", ".join(t["topic"] for t in plan["top_rising_topics"][:5])
        return f"Trend Scout's top 5 rising topics (next 4 weeks): {top5}.", plan, False

    rej_ex = plan["rejected"][0]["name"] if plan["rejected"] else "a creator"
    return (
        f"Current plan spends ₹{plan['spent']:,} of ₹{plan['budget']:,} across {len(plan['chosen'])} creators "
        f"(expected {plan['totals']['expected_views']:,} views). Try: 'Cut the budget to ₹6,00,000', "
        f"'Be more conservative', 'Why not {rej_ex}?', or 'Show disagreements'.",
        plan, False,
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

    def do_GET(self):
        parsed = urlparse(self.path)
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
            self._send_json({"plan": sess["plan"], "approval": sess["approval"]}, sid, is_new)
        elif parsed.path == "/api/meta":
            self._send_json(META, sid, is_new)
        elif parsed.path == "/api/export.csv":
            data = plan_to_csv_bytes(sess["plan"])
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="spend_it_right_plan.csv"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self._send_json({"error": "Not found"}, code=404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        data = json.loads(raw) if raw else {}
        parsed = urlparse(self.path)
        sid, is_new = self._get_sid()
        sess = get_session(sid)

        if parsed.path == "/api/plan":
            brief = dict(sess["plan"]["brief"])
            for k in ("brand", "goal", "audience"):
                if k in data and data[k]:
                    brief[k] = str(data[k])
            if "topics" in data:
                brief["topics"] = [x.strip() for x in (data["topics"] if isinstance(data["topics"], list) else str(data["topics"]).split(",")) if x.strip()]
            if "avoid" in data:
                brief["avoid"] = [x.strip() for x in (data["avoid"] if isinstance(data["avoid"], list) else str(data["avoid"]).split(",")) if x.strip()]
            brief["budget"] = max(5000, int(data.get("budget", brief["budget"])))
            brief["risk_aversion"] = float(data.get("risk_aversion", brief["risk_aversion"]))
            limits = {
                "min_creators": int(data.get("min_creators", sess["plan"]["limits"]["min_creators"])),
                "max_mega": int(data.get("max_mega", sess["plan"]["limits"]["max_mega"])),
                "max_posts": int(data.get("max_posts", sess["plan"]["limits"]["max_posts"])),
                "max_share_pct": float(data.get("max_share_pct", sess["plan"]["limits"]["max_share_pct"])),
            }
            sess["plan"] = fast_optimize_plan(brief, limits)
            sess["approval"] = {"status": "pending", "note": "", "decided_at": None}
            self._send_json({"plan": sess["plan"], "approval": sess["approval"]}, sid, is_new)
        elif parsed.path == "/api/ask":
            ans, updated, did_update = answer_question(data.get("message", ""), sess["plan"])
            if did_update:
                sess["plan"] = updated
                sess["approval"] = {"status": "pending", "note": "", "decided_at": None}
            self._send_json({"answer": ans, "updated": did_update, "plan": sess["plan"], "approval": sess["approval"]}, sid, is_new)
        elif parsed.path == "/api/approve":
            status = data.get("status", "approved")
            sess["approval"] = {
                "status": status if status in ("approved", "rejected", "pending") else "approved",
                "note": str(data.get("note", "")).strip(),
                "decided_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            }
            self._send_json({"approval": sess["approval"]}, sid, is_new)
        else:
            self._send_json({"error": "Not found"}, code=404)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Spend It Right FAST server ready at http://{HOST}:{PORT} ({len(CREATOR_POOL.get('creators', []))} cached creators)")
    server.serve_forever()
