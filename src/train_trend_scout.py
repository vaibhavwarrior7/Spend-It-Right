"""Train Trend Scout time-series topic forecaster and evaluate on 5 weekly TUNING dates.

STRICT RULES:
- Uses >= 50 fixed topics (saved to models/topics.json before final test).
- A topic counts on forecast date D only if it has >= 10 posts in [D-56d, D).
- Growth = (posts in [D, D+28d) + 5) / (posts in [D-28d, D) + 5).
- Training windows strictly end BEFORE TUNING starts (D + 28d <= 2026-08-03 UTC).
- Tuning evaluation dates: 2026-08-03, 2026-08-10, 2026-08-17, 2026-08-24, 2026-08-31
  (last target window ends 2026-09-28 UTC, strictly before FINAL_TEST starts!).
- Excludes unseen creators from training & tuning.
"""
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import RANDOM_SEED, TRAIN_END_EXCL, TUNING_END_EXCL, load_data

# 60 fixed gaming & tech topics (keywords/hashtags regex patterns)
FIXED_TOPICS = {
    "bgmi": r"\bbgmi\b|battlegrounds\s*mobile",
    "pubg": r"\bpubg\b",
    "free_fire": r"free\s*fire|\bff\b",
    "minecraft": r"\bminecraft\b",
    "valorant": r"\bvalorant\b",
    "gta": r"\bgta\b|grand\s*theft",
    "roblox": r"\broblox\b",
    "fortnite": r"\bfortnite\b",
    "call_of_duty": r"call\s*of\s*duty|\bcodm?\b",
    "clash_of_clans": r"clash\s*of\s*clans|\bcoc\b",
    "clash_royale": r"clash\s*royale",
    "esports": r"\besports?\b|\btournament\b|\bscrims\b",
    "gameplay": r"\bgameplay\b|\bwalkthrough\b|\bplaythrough\b",
    "live_stream": r"\blive\b|\blivestream\b|\bstream(ing)?\b",
    "gaming_setup": r"gaming\s*setup|\bdesk\s*tour\b|\bsetup\s*tour\b",
    "pc_build": r"\bpc\s*build\b|\bgaming\s*pc\b|\bbuild\s*guide\b",
    "headset": r"\bheadset\b|\bheadphone(s)?\b|\bearphone(s)?\b",
    "earbuds": r"\bearbuds?\b|\btws\b|\bbuds\b|\bairpods\b",
    "keyboard": r"\bkeyboard\b|\bmechanical\b",
    "mouse": r"\bmouse\b|\bmousepad\b",
    "monitor": r"\bmonitor\b|\bdisplay\b|\brefresh\s*rate\b|\b144hz\b|\b240hz\b",
    "laptop": r"\blaptop(s)?\b|\bmacbook\b|\bgaming\s*laptop\b",
    "smartphone": r"\bsmartphone(s)?\b|\bphone(s)?\b|\bmobile\b",
    "iphone": r"\biphone\b|\bios\b|\bapple\b",
    "android": r"\bandroid\b|\bpixel\b",
    "samsung": r"\bsamsung\b|\bgalaxy\b",
    "oneplus": r"\boneplus\b",
    "xiaomi_redmi": r"\bxiaomi\b|\bredmi\b|\bpoco\b",
    "realme_iqoo": r"\brealme\b|\biqoo\b|\bvivo\b|\boppo\b",
    "gpu_graphics": r"\bgpu\b|\brtx\b|\bnvidia\b|\bamd\b|\bgraphics\s*card\b",
    "cpu_processor": r"\bcpu\b|\bprocessor\b|\bintel\b|\bryzen\b|\bsnapdragon\b",
    "console": r"\bps5\b|\bps4\b|\bplaystation\b|\bxbox\b|\bnintendo\b|\bswitch\b|\bconsole\b",
    "review": r"\breview(s)?\b",
    "unboxing": r"\bunbox(ing)?\b",
    "comparison": r"\bvs\.?\b|\bcompar(e|ison)\b|\bbattle\b",
    "budget": r"\bbudget\b|\bcheap\b|\baffordable\b|\bunder\s*\d+",
    "gadgets": r"\bgadget(s)?\b|\baccessories\b|\btech\s*finds\b",
    "camera": r"\bcamera\b|\bphoto(graphy)?\b|\b4k\b|\bvideo\s*test\b",
    "battery_charging": r"\bbattery\b|\bcharg(er|ing)\b|\bpower\s*bank\b",
    "tablet_ipad": r"\btablet\b|\bipad\b|\btab\b",
    "smartwatch": r"\bsmartwatch\b|\bwatch\b|\bwearable\b",
    "speaker_audio": r"\bspeaker(s)?\b|\baudio\b|\bbass\b|\bsound\b|\bmic(rophone)?\b",
    "ai_tech": r"\bai\b|\bchatgpt\b|\bgemini\b|\bopenai\b|\bartificial\s*intelligence\b",
    "coding_dev": r"\bcod(e|ing)\b|\bpython\b|\bjava\b|\bprogramming\b|\bdeveloper\b|\bdsa\b",
    "software_app": r"\bapp(s)?\b|\bwindows\b|\blinux\b|\bupdate\b|\bsoftware\b",
    "tips_tricks": r"\btips?\b|\btricks?\b|\bguide\b|\btutorial\b|\bhow\s*to\b",
    "tech_news": r"\bnews\b|\bleak(s)?\b|\blaunch\b|\bannouncement\b",
    "shorts_tag": r"#?shorts?\b",
    "hindi_tech": r"\bhindi\b|\bindia(n)?\b",
    "tamil_telugu": r"\btamil\b|\btelugu\b",
    "gaming_test": r"\bfps\b|\bgaming\s*test\b|\bheat\s*test\b|\bperformance\b",
    "horror_game": r"\bhorror\b|\bgranny\b|\bfnaf\b|\bzombie\b",
    "survival_game": r"\bsurvival\b|\bsmp\b|\bcrafting\b",
    "racing_sim": r"\bracing\b|\bcar\b|\bforza\b|\bsimulator\b|\btruck\b",
    "rpg_action": r"\brpg\b|\baction\b|\badventure\b|\bopen\s*world\b|\bboss\b",
    "indie_mobile": r"\bindie\b|\bnew\s*game\b|\bbest\s*games?\b",
    "challenge_funny": r"\bchallenge\b|\bfunny\b|\btroll\b|\bmeme(s)?\b|\bclutch\b",
    "rank_push": r"\brank\b|\bpush\b|\bconqueror\b|\bpro\b|\b1v4\b|\bheadshot\b",
    "deals_sale": r"\bsale\b|\bamazon\b|\bflipkart\b|\bdeal(s)?\b|\bdiscount\b",
    "education_exam": r"\bclass\b|\bexam\b|\bcbse\b|\bjee\b|\bneet\b|\bstudy\b|\bmath(s)?\b",
}


def tag_topics(titles):
    """Return binary matrix (n_posts x n_topics) matching fixed regexes."""
    topic_names = list(FIXED_TOPICS.keys())
    compiled = [re.compile(FIXED_TOPICS[k], re.I) for k in topic_names]
    mat = np.zeros((len(titles), len(topic_names)), dtype=np.int8)
    for i, title in enumerate(titles):
        for j, pat in enumerate(compiled):
            if pat.search(title):
                mat[i, j] = 1
    return topic_names, mat


def build_panel_for_date(dates_arr, mat, topic_names, d):
    """Compute leak-free lag features & true growth for forecast date d."""
    d_ns = int(d.value)
    day_ns = int(86400e9)
    # Windows (all strictly past for features; next 28d for target only)
    c_prev28 = mat[(dates_arr >= d_ns - 28 * day_ns) & (dates_arr < d_ns)].sum(axis=0)
    c_prev28_to_56 = mat[(dates_arr >= d_ns - 56 * day_ns) & (dates_arr < d_ns - 28 * day_ns)].sum(axis=0)
    c_prev56 = c_prev28 + c_prev28_to_56
    c_prev14 = mat[(dates_arr >= d_ns - 14 * day_ns) & (dates_arr < d_ns)].sum(axis=0)
    c_prev14_to_28 = c_prev28 - c_prev14
    c_prev7 = mat[(dates_arr >= d_ns - 7 * day_ns) & (dates_arr < d_ns)].sum(axis=0)
    c_prev84_to_112 = mat[(dates_arr >= d_ns - 112 * day_ns) & (dates_arr < d_ns - 84 * day_ns)].sum(axis=0)
    c_prev56_to_84 = mat[(dates_arr >= d_ns - 84 * day_ns) & (dates_arr < d_ns - 56 * day_ns)].sum(axis=0)
    c_next28 = mat[(dates_arr >= d_ns) & (dates_arr < d_ns + 28 * day_ns)].sum(axis=0)

    total_prev28 = max(float(c_prev28.sum()), 1.0)
    rows = []
    for j, tname in enumerate(topic_names):
        if c_prev56[j] < 10:
            continue
        p28 = float(c_prev28[j])
        p28_56 = float(c_prev28_to_56[j])
        p14 = float(c_prev14[j])
        p14_28 = float(c_prev14_to_28[j])
        p7 = float(c_prev7[j])
        p56_84 = float(c_prev56_to_84[j])
        p84_112 = float(c_prev84_to_112[j])
        n28 = float(c_next28[j])

        growth_next = (n28 + 5.0) / (p28 + 5.0)
        growth_last = (p28 + 5.0) / (p28_56 + 5.0)
        accel_14 = (p14 + 2.5) / (p14_28 + 2.5)
        accel_7 = (p7 * 4.0 + 5.0) / (p28 + 5.0)
        hist_avg_28 = (p28 + p28_56 + p56_84 + p84_112) / 4.0
        reversion = (hist_avg_28 + 5.0) / (p28 + 5.0)

        rows.append({
            "date": d.strftime("%Y-%m-%d"),
            "topic": tname,
            "c_prev28": p28,
            "c_prev56": float(c_prev56[j]),
            "c_next28": n28,
            "true_growth": growth_next,
            "log_true_growth": float(np.log(growth_next)),
            "baseline_last_growth": growth_last,
            # Features (all strictly < d)
            "log_c_prev28": float(np.log1p(p28)),
            "log_c_prev28_56": float(np.log1p(p28_56)),
            "log_c_prev56_84": float(np.log1p(p56_84)),
            "log_c_prev84_112": float(np.log1p(p84_112)),
            "log_growth_last": float(np.log(growth_last)),
            "log_accel_14": float(np.log(accel_14)),
            "log_accel_7": float(np.log(accel_7)),
            "log_reversion": float(np.log(reversion)),
            "share_prev28": float(p28 / total_prev28),
            "month": float(d.month),
        })
    return pd.DataFrame(rows)


FEATURE_COLS = [
    "log_c_prev28",
    "log_c_prev28_56",
    "log_c_prev56_84",
    "log_c_prev84_112",
    "log_growth_last",
    "log_accel_14",
    "log_accel_7",
    "log_reversion",
    "share_prev28",
    "month",
]


def top10_hits(df, score_col):
    """How many of top-10 predicted topics are in the true fastest-growing 20%."""
    if len(df) == 0:
        return 0
    k_fast = max(1, int(np.ceil(0.20 * len(df))))
    true_top = set(df.sort_values("true_growth", ascending=False)["topic"].head(k_fast))
    pred_top = set(df.sort_values(score_col, ascending=False)["topic"].head(10))
    return len(true_top & pred_top)


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    _, posts, _ = load_data(".")
    # Use ONLY seen creators in train + tuning (final_test untouched!)
    df = posts[(~posts["is_unseen"]) & (posts["split"].isin(["train", "tuning"]))].copy()
    dates_arr = df["date_dt"].astype("int64").to_numpy()
    topic_names, mat = tag_topics(df["title"].to_list())

    # Save fixed topic definitions
    with open("models/topics.json", "w", encoding="utf-8") as f:
        json.dump(FIXED_TOPICS, f, indent=2)

    # Training weekly forecast dates (strictly end target window <= TRAIN_END_EXCL)
    train_dates = pd.date_range("2025-07-07", "2026-07-06", freq="7D", tz="UTC")
    train_panels = [build_panel_for_date(dates_arr, mat, topic_names, d) for d in train_dates]
    train_panel = pd.concat(train_panels, ignore_index=True)

    # Tuning weekly forecast dates (first 5 weeks of TUNING; +28d ends <= 2026-09-28)
    tune_dates = [TRAIN_END_EXCL + pd.Timedelta(days=7 * w) for w in range(5)]
    tune_panels = {d.strftime("%Y-%m-%d"): build_panel_for_date(dates_arr, mat, topic_names, d) for d in tune_dates}

    # Train Ridge time-series regression model to predict log(Growth)
    model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=50.0))])
    model.fit(train_panel[FEATURE_COLS], train_panel["log_true_growth"])

    # Evaluate across the 5 tuning dates
    rng = np.random.default_rng(RANDOM_SEED)
    per_date = []
    for ds, panel in tune_panels.items():
        panel["pred_log_growth"] = model.predict(panel[FEATURE_COLS])
        hits_model = top10_hits(panel, "pred_log_growth")
        hits_last = top10_hits(panel, "baseline_last_growth")
        # Simulated random baseline (average over 200 draws)
        rand_hits = np.mean([
            len(
                set(panel.sort_values("true_growth", ascending=False)["topic"].head(max(1, int(np.ceil(0.20 * len(panel))))))
                & set(rng.choice(panel["topic"].to_numpy(), size=min(10, len(panel)), replace=False))
            )
            for _ in range(200)
        ])
        per_date.append({
            "date": ds,
            "eligible_topics": len(panel),
            "model_hits_top10": int(hits_model),
            "last_month_hits_top10": int(hits_last),
            "random_hits_top10": round(float(rand_hits), 2),
        })

    avg_model = float(np.mean([r["model_hits_top10"] for r in per_date]))
    avg_last = float(np.mean([r["last_month_hits_top10"] for r in per_date]))
    avg_rand = float(np.mean([r["random_hits_top10"] for r in per_date]))

    joblib.dump({
        "model": model,
        "feature_cols": FEATURE_COLS,
        "topic_names": topic_names,
        "random_seed": RANDOM_SEED,
    }, "models/trend_scout.joblib")

    results = {
        "split_evaluated": "tuning (5 weekly dates, seen creators only; final_test untouched)",
        "n_fixed_topics": len(topic_names),
        "train_panel_rows": len(train_panel),
        "train_dates": f"{train_dates[0].strftime('%Y-%m-%d')} to {train_dates[-1].strftime('%Y-%m-%d')} ({len(train_dates)} weeks)",
        "avg_model_hits_top10": round(avg_model, 2),
        "avg_last_month_hits_top10": round(avg_last, 2),
        "avg_random_hits_top10": round(avg_rand, 2),
        "per_date": per_date,
    }
    with open("results/trend_scout_tuning.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("=== Trend Scout (TUNING — 5 weekly dates, seen creators only) ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
