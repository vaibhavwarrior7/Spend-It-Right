"""Dual-mode database layer for Spend It Right: Supabase (cloud Postgres REST) + local SQLite fallback.

Zero external pip dependencies — uses Python's built-in `urllib.request` for Supabase
and `sqlite3` for local fallback!

To enable Supabase (locally or on Render), set these environment variables:
    SUPABASE_URL              = https://<your-project>.supabase.co
    SUPABASE_SERVICE_ROLE_KEY = <your-service-role-key>  (never commit this to GitHub!)
    (optional fallback: SUPABASE_ANON_KEY)

Run `supabase/schema.sql` once in Supabase -> SQL Editor first.
"""
import json
import os
import sqlite3
import urllib.error
import urllib.request
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.environ.get("SIR_DB_PATH", os.path.join(BASE_DIR, "data", "spend_it_right.db"))


def _sb_config():
    url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    key = (
        os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        or os.environ.get("SUPABASE_ANON_KEY", "").strip()
    )
    return (url, key) if (url and key) else (None, None)


def backend_name():
    url, key = _sb_config()
    return "supabase" if (url and key) else "sqlite"


def _sb_req(method, table, payload=None, query="", prefer="return=representation"):
    url, key = _sb_config()
    if not url:
        return None
    full_url = f"{url}/rest/v1/{table}{query}"
    headers = {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Prefer": prefer,
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(full_url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else []


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=15)
    con.row_factory = sqlite3.Row
    return con


def init_db(creator_pool=None):
    # Always keep local SQLite schema initialized as fast fallback/mirror
    with _conn() as con:
        con.executescript("""
            CREATE TABLE IF NOT EXISTS creators (
                creator_id TEXT PRIMARY KEY,
                name TEXT,
                followers INTEGER,
                band TEXT,
                price_per_post INTEGER,
                usual_views REAL,
                pred_views REAL,
                low_views REAL,
                high_views REAL,
                risk_tier TEXT,
                audit_reason TEXT,
                updated_at TEXT
            );
            CREATE TABLE IF NOT EXISTS plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                brand TEXT,
                plan_date TEXT,
                budget INTEGER,
                spent INTEGER,
                creators_count INTEGER,
                expected_views INTEGER,
                low_views INTEGER,
                high_views INTEGER,
                toggles_json TEXT,
                plan_json TEXT,
                created_at TEXT
            );
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                plan_id INTEGER,
                status TEXT,
                note TEXT,
                brand TEXT,
                budget INTEGER,
                spent INTEGER,
                creators_count INTEGER,
                expected_views INTEGER,
                decided_at TEXT
            );
            CREATE TABLE IF NOT EXISTS analyzed_links (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                input_url TEXT,
                channel_id TEXT,
                channel_name TEXT,
                source TEXT,
                followers INTEGER,
                band TEXT,
                usual_views INTEGER,
                expected_views INTEGER,
                low_views INTEGER,
                high_views INTEGER,
                momentum TEXT,
                risk_tier TEXT,
                result_json TEXT,
                analyzed_at TEXT
            );
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                user_message TEXT,
                ai_answer TEXT,
                ai_mode TEXT,
                plan_updated INTEGER,
                tokens_in INTEGER,
                tokens_out INTEGER,
                cost_inr REAL,
                created_at TEXT
            );
        """)
        if creator_pool and creator_pool.get("creators"):
            now = datetime.now(timezone.utc).isoformat()
            rows = []
            for c in creator_pool["creators"]:
                rec = (
                    c["creator_id"], c["name"], int(c["followers"]), c["band"],
                    int(c["price_per_post"]), float(c["usual_views"]), float(c["pred_views"]),
                    float(c["low_views"]), float(c["high_views"]),
                    c.get("risk_tier", "clean"), c.get("audit_reason", ""), now,
                )
                con.execute(
                    """INSERT OR REPLACE INTO creators
                       (creator_id, name, followers, band, price_per_post, usual_views,
                        pred_views, low_views, high_views, risk_tier, audit_reason, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    rec,
                )
                rows.append({
                    "creator_id": rec[0], "name": rec[1], "followers": rec[2], "band": rec[3],
                    "price_per_post": rec[4], "usual_views": rec[5], "pred_views": rec[6],
                    "low_views": rec[7], "high_views": rec[8], "risk_tier": rec[9],
                    "audit_reason": rec[10], "updated_at": rec[11],
                })
            # Upsert creator pool into Supabase if configured
            if backend_name() == "supabase":
                try:
                    for i in range(0, len(rows), 50):
                        _sb_req("POST", "creators", rows[i:i + 50], query="?on_conflict=creator_id", prefer="resolution=merge-duplicates,return=minimal")
                except Exception:
                    pass


def save_plan(session_id, plan):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    if backend_name() == "supabase":
        try:
            res = _sb_req("POST", "plans", {
                "session_id": session_id,
                "brand": plan["brief"]["brand"],
                "plan_date": plan["plan_date"],
                "budget": int(plan["budget"]),
                "spent": int(plan["spent"]),
                "creators_count": len(plan["chosen"]),
                "expected_views": int(plan["totals"]["expected_views"]),
                "low_views": int(plan["totals"]["low_views"]),
                "high_views": int(plan["totals"]["high_views"]),
                "toggles_json": plan.get("toggles", {}),
                "plan_json": plan,
            })
            if isinstance(res, list) and res and "id" in res[0]:
                return res[0]["id"]
        except Exception:
            pass
    with _conn() as con:
        cur = con.execute(
            """INSERT INTO plans
               (session_id, brand, plan_date, budget, spent, creators_count,
                expected_views, low_views, high_views, toggles_json, plan_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id, plan["brief"]["brand"], plan["plan_date"],
                int(plan["budget"]), int(plan["spent"]), len(plan["chosen"]),
                int(plan["totals"]["expected_views"]), int(plan["totals"]["low_views"]),
                int(plan["totals"]["high_views"]), json.dumps(plan.get("toggles", {})),
                json.dumps(plan), now,
            ),
        )
        return cur.lastrowid


def save_decision(session_id, plan_id, status, note, plan):
    decided_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if backend_name() == "supabase":
        try:
            _sb_req("POST", "decisions", {
                "session_id": session_id,
                "plan_id": plan_id,
                "status": status,
                "note": note,
                "brand": plan["brief"]["brand"],
                "budget": int(plan["budget"]),
                "spent": int(plan["spent"]),
                "creators_count": len(plan["chosen"]),
                "expected_views": int(plan["totals"]["expected_views"]),
                "decided_at": decided_at,
            }, prefer="return=minimal")
            return decided_at
        except Exception:
            pass
    with _conn() as con:
        con.execute(
            """INSERT INTO decisions
               (session_id, plan_id, status, note, brand, budget, spent,
                creators_count, expected_views, decided_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id, plan_id, status, note, plan["brief"]["brand"],
                int(plan["budget"]), int(plan["spent"]), len(plan["chosen"]),
                int(plan["totals"]["expected_views"]), decided_at,
            ),
        )
    return decided_at


def save_analyzed_link(session_id, input_url, result):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    ch = result.get("channel", {})
    pt = result.get("pattern", {})
    pr = result.get("prediction", {})
    if backend_name() == "supabase":
        try:
            _sb_req("POST", "analyzed_links", {
                "session_id": session_id,
                "input_url": input_url,
                "channel_id": ch.get("creator_id", ""),
                "channel_name": ch.get("name", ""),
                "source": result.get("source", ""),
                "followers": int(ch.get("followers", 0)),
                "band": ch.get("band", ""),
                "usual_views": int(pt.get("usual_views", 0)),
                "expected_views": int(pr.get("expected_views", 0)),
                "low_views": int(pr.get("low_views", 0)),
                "high_views": int(pr.get("high_views", 0)),
                "momentum": pt.get("momentum", ""),
                "risk_tier": pt.get("risk_tier", ""),
                "result_json": result,
            }, prefer="return=minimal")
            return
        except Exception:
            pass
    with _conn() as con:
        con.execute(
            """INSERT INTO analyzed_links
               (session_id, input_url, channel_id, channel_name, source, followers, band,
                usual_views, expected_views, low_views, high_views, momentum, risk_tier,
                result_json, analyzed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id, input_url, ch.get("creator_id", ""), ch.get("name", ""),
                result.get("source", ""), int(ch.get("followers", 0)), ch.get("band", ""),
                int(pt.get("usual_views", 0)), int(pr.get("expected_views", 0)),
                int(pr.get("low_views", 0)), int(pr.get("high_views", 0)),
                pt.get("momentum", ""), pt.get("risk_tier", ""),
                json.dumps(result), now,
            ),
        )


def save_chat(session_id, user_message, ai_answer, ai_mode, plan_updated, usage=None):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    u = usage or {}
    if backend_name() == "supabase":
        try:
            _sb_req("POST", "chat_messages", {
                "session_id": session_id,
                "user_message": user_message,
                "ai_answer": ai_answer,
                "ai_mode": ai_mode,
                "plan_updated": bool(plan_updated),
                "tokens_in": int(u.get("tokens_in", 0)),
                "tokens_out": int(u.get("tokens_out", 0)),
                "cost_inr": float(u.get("cost_inr", 0.0)),
            }, prefer="return=minimal")
            return
        except Exception:
            pass
    with _conn() as con:
        con.execute(
            """INSERT INTO chat_messages
               (session_id, user_message, ai_answer, ai_mode, plan_updated,
                tokens_in, tokens_out, cost_inr, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id, user_message, ai_answer, ai_mode,
                1 if plan_updated else 0, int(u.get("tokens_in", 0)),
                int(u.get("tokens_out", 0)), float(u.get("cost_inr", 0.0)), now,
            ),
        )


def get_db_summary(limit=15):
    if backend_name() == "supabase":
        try:
            decisions = _sb_req("GET", "decisions", query=f"?select=brand,status,note,budget,spent,creators_count,expected_views,decided_at&order=id.desc&limit={limit}")
            links = _sb_req("GET", "analyzed_links", query=f"?select=input_url,channel_name,followers,band,expected_views,low_views,high_views,momentum,risk_tier,analyzed_at&order=id.desc&limit={limit}")
            recent_plans = _sb_req("GET", "plans", query=f"?select=id,brand,budget,spent,creators_count,expected_views,created_at&order=id.desc&limit={limit}")
            return {
                "backend": "supabase",
                "recent_decisions": decisions,
                "recent_analyzed_links": links,
                "recent_plans": recent_plans,
            }
        except Exception:
            pass
    with _conn() as con:
        counts = {
            tbl: con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            for tbl in ("creators", "plans", "decisions", "analyzed_links", "chat_messages")
        }
        decisions = [dict(r) for r in con.execute(
            "SELECT brand, status, note, budget, spent, creators_count, expected_views, decided_at FROM decisions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()]
        links = [dict(r) for r in con.execute(
            "SELECT input_url, channel_name, followers, band, expected_views, low_views, high_views, momentum, risk_tier, analyzed_at FROM analyzed_links ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()]
        recent_plans = [dict(r) for r in con.execute(
            "SELECT id, brand, budget, spent, creators_count, expected_views, created_at FROM plans ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()]
    return {
        "backend": "sqlite",
        "db_path": DB_PATH,
        "counts": counts,
        "recent_decisions": decisions,
        "recent_analyzed_links": links,
        "recent_plans": recent_plans,
    }
