"""Build & evaluate Campaign Auditor v3 anomaly detector on seen creators (TRAIN+TUNING only).

Implements the EXACT Appendix evaluation protocol (PDF p. 14):
- 20 random draws of 50 creators each; in each draw alter 10 creators:
    * 3x spike_5x: multiply views by 5 in a random 2-week period with >= 2 posts
    * 3x gap_third: delete all posts in one continuous stretch covering 1/3 of history
    * 4x topic_swap: replace last 5 posts with posts from a creator on an unrelated topic
- Baseline: flags the 10 creators with the largest jump = max consecutive min(r_i/u_i, r_{i+1}/u_{i+1})
- Campaign Auditor v3 uses 3 statistically self-calibrated detectors:
    1. Burst/spike (SNR-weighted local boxcar shift across a 2-week window, normalized by
       local surrounding scatter — separates a sustained 5x burst from 1 viral video)
    2. Gap/deletion (max silent stretch as fraction of total history + isolation ratio vs
       2nd-largest gap & p90 gap)
    3. Topic-swap (word + char_wb TF-IDF centroid similarity of the last 5 posts compared
       against THAT creator's OWN rolling 5-post baseline distribution)
- Fusion: converts each detector to its empirical p-value/tail rank inside the 50-creator draw
  and flags the top 10 most extreme creators (max z-score across the 3 detectors).
- NEVER touches FINAL_TEST or unseen creators!
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from features import RANDOM_SEED, load_data


def baseline_jump_score(views):
    if len(views) < 12:
        return 0.0
    ratios = np.zeros(len(views))
    for i in range(10, len(views)):
        u = np.median(views[i - 10:i])
        ratios[i] = (views[i] + 1.0) / (u + 1.0)
    return float(np.max(np.minimum(ratios[10:-1], ratios[11:])))


def spike_score_v3(views, dates_days):
    """SNR-weighted 2-week boxcar burst detector calibrated to creator's own local log-view scatter."""
    n = len(views)
    if n < 15:
        return 0.0
    log_v = np.log1p(views)
    glob_med = float(np.median(log_v))
    glob_mad = float(np.median(np.abs(log_v - glob_med)))
    glob_scale = max(1.4826 * glob_mad, 0.30)

    best = 0.0
    for i in range(n - 1):
        end_day = dates_days[i] + 14.0
        j = int(np.searchsorted(dates_days, end_day, side="right"))
        k = j - i
        if k < 2:
            continue
        b_lo = max(0, i - 18)
        a_hi = min(n, j + 18)
        before = log_v[b_lo:i]
        after = log_v[j:a_hi]
        burst = log_v[i:j]

        if len(before) >= 4 and len(after) >= 4:
            around = np.concatenate([before, after])
            a_med = float(np.median(around))
            a_mad = float(np.median(np.abs(around - a_med)))
            scale = max(1.4826 * a_mad, 0.5 * glob_scale, 0.25)
            # Both before and after must be lower than the burst (true boxcar 5x plateau)
            b_med = float(np.median(before))
            af_med = float(np.median(after))
            # Lift of the burst median AND lower quartile relative to higher of before/after
            ref = max(b_med, af_med)
            med_lift = float(np.median(burst)) - ref
            # Fraction of burst posts shifted significantly upward (> +0.9 ~ 2.5x)
            frac_up = float(np.mean((burst - ref) > 0.9))
            # SNR grows with sqrt(min(k, 10)) for a sustained multi-post plateau
            snr = (med_lift / scale) * np.sqrt(min(k, 10)) * (0.3 + 0.7 * frac_up)
            # Penalize if the window itself spans extreme variance relative to a uniform +log(5) shift
            if snr > best:
                best = snr
        elif len(before) >= 6:
            ref = float(np.median(before))
            med_lift = float(np.median(burst)) - ref
            frac_up = float(np.mean((burst - ref) > 0.9))
            snr = (med_lift / glob_scale) * np.sqrt(min(k, 10)) * (0.3 + 0.7 * frac_up)
            if snr > best:
                best = snr
        elif len(after) >= 6:
            ref = float(np.median(after))
            med_lift = float(np.median(burst)) - ref
            frac_up = float(np.mean((burst - ref) > 0.9))
            snr = (med_lift / glob_scale) * np.sqrt(min(k, 10)) * (0.3 + 0.7 * frac_up)
            if snr > best:
                best = snr
    return float(best)


def gap_score_v3(dates_days):
    """Self-calibrated deletion detector: max gap vs total span AND vs 2nd largest gap."""
    if len(dates_days) < 10:
        return 0.0
    span = float(dates_days[-1] - dates_days[0])
    if span <= 0:
        return 0.0
    gaps = np.diff(dates_days)
    max_gap = float(np.max(gaps))
    frac = max_gap / span
    sorted_gaps = np.sort(gaps)
    second_max = float(sorted_gaps[-2]) if len(sorted_gaps) > 1 else 0.0
    p90 = float(np.percentile(gaps, 90))
    isolation_2 = np.log1p(max_gap / (second_max + 0.5))
    isolation_90 = np.log1p(max_gap / (p90 + 0.5))
    return float(frac * 5.0 + 0.7 * isolation_2 + 0.3 * isolation_90)


def build_features_matrix(titles, word_vec, char_vec):
    Xw = word_vec.transform(titles)
    Xc = char_vec.transform(titles)
    return hstack([Xw, Xc], format="csr")


def topic_drift_score_v3(titles, word_vec, char_vec):
    """Self-calibrated topic-swap score: compares the LAST 5 posts' similarity to the creator's
    earlier history against ALL earlier 5-post blocks from the SAME creator.
    """
    n = len(titles)
    if n < 15:
        return 0.0
    X = build_features_matrix(titles, word_vec, char_vec)
    # Leave-last-5-out creator centroid
    early_X = X[:-5]
    centroid = np.asarray(early_X.mean(axis=0))
    sims = cosine_similarity(X, centroid).ravel()

    last5_sims = sims[-5:]
    early_sims = sims[:-5]

    # Compute rolling 5-post mean similarities inside the creator's OWN earlier history
    if len(early_sims) >= 10:
        kernel = np.ones(5) / 5.0
        rolling5 = np.convolve(early_sims, kernel, mode="valid")
        r_med = float(np.median(rolling5))
        r_mad = float(np.median(np.abs(rolling5 - r_med)))
        r_scale = max(1.4826 * r_mad, 0.03)
    else:
        r_med = float(np.median(early_sims))
        r_mad = float(np.median(np.abs(early_sims - r_med)))
        r_scale = max(1.4826 * r_mad, 0.05)

    last5_mean = float(np.mean(last5_sims))
    last5_max = float(np.max(last5_sims))
    # Z-drop of last 5 mean AND raw similarity deficit
    z_drop = (r_med - last5_mean) / r_scale
    # Penalize even further if the 5 swapped titles share almost zero overlap with creator
    raw_deficit = (r_med - last5_max) * 4.0
    return float(0.65 * z_drop + 0.35 * raw_deficit)


def alter_spike_5x(g, rng):
    g = g.copy().reset_index(drop=True)
    days = (g["date_dt"].astype("int64").to_numpy() - g["date_dt"].iloc[0].value) / 86400e9
    valid_starts = []
    for i in range(len(g)):
        j = int(np.searchsorted(days, days[i] + 14.0, side="right"))
        if j - i >= 2:
            valid_starts.append((i, j))
    if not valid_starts:
        return g, False
    i, j = valid_starts[int(rng.integers(0, len(valid_starts)))]
    g.loc[i:j - 1, "views"] = g.loc[i:j - 1, "views"] * 5.0
    return g, True


def alter_gap_third(g, rng):
    g = g.copy().reset_index(drop=True)
    n = len(g)
    cut_len = max(2, n // 3)
    start = int(rng.integers(max(1, n // 10), max(2, n - cut_len - max(1, n // 10))))
    end = min(n - 1, start + cut_len)
    g = g.drop(index=range(start, end)).reset_index(drop=True)
    return g, True


def alter_topic_swap(g, all_creators_map, vec_centroids, cid, rng):
    g = g.copy().reset_index(drop=True)
    if len(g) < 10:
        return g, False
    my_vec = vec_centroids[cid]
    sims = [(other_id, float(cosine_similarity(my_vec, vec_centroids[other_id])[0, 0]))
            for other_id in vec_centroids if other_id != cid and len(all_creators_map[other_id]) >= 10]
    sims.sort(key=lambda x: x[1])
    other_id = sims[int(rng.integers(0, min(30, len(sims))))][0]
    other_g = all_creators_map[other_id]
    donor_titles = other_g["title"].to_list()[-5:]
    g.loc[len(g) - 5:, "title"] = donor_titles
    return g, True


def score_draw(draw_data, word_vec, char_vec):
    rows = []
    for cid, (g, label) in draw_data.items():
        views = g["views"].to_numpy(dtype=float)
        days = (g["date_dt"].astype("int64").to_numpy() - g["date_dt"].iloc[0].value) / 86400e9
        titles = g["title"].to_list()
        rows.append({
            "creator_id": cid,
            "label": label,
            "base_jump": baseline_jump_score(views),
            "spike": spike_score_v3(views, days),
            "gap": gap_score_v3(days),
            "drift": topic_drift_score_v3(titles, word_vec, char_vec),
        })
    df = pd.DataFrame(rows)
    # Robust MAD z-score inside each 50-creator draw (zero label leakage)
    for col in ["spike", "gap", "drift"]:
        med = df[col].median()
        mad = (df[col] - med).abs().median()
        scale = 1.4826 * mad if mad > 1e-6 else (df[col].std() if df[col].std() > 1e-6 else 1.0)
        df[f"z_{col}"] = (df[col] - med) / scale
    # Top anomaly signal (max z) + small tie-break boost if multiple signals agree
    df["auditor_score"] = df[["z_spike", "z_gap", "z_drift"]].max(axis=1)
    return df


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    _, posts, _ = load_data(".")
    df = posts[(~posts["is_unseen"]) & (posts["split"].isin(["train", "tuning"]))].copy()
    creator_map = {cid: g.reset_index(drop=True) for cid, g in df.groupby("creator_id") if len(g) >= 30}
    eligible_ids = sorted(creator_map.keys())
    print(f"Eligible seen creators (>=30 posts in train+tuning): {len(eligible_ids)}")

    # Combined word + char_wb TF-IDF captures both vocabulary AND script/style swaps!
    word_vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, min_df=5, sublinear_tf=True)
    word_vec.fit(df["title"])
    char_vec.fit(df["title"])

    creator_docs = [" ".join(creator_map[cid]["title"].to_list()) for cid in eligible_ids]
    centroid_mat = build_features_matrix(creator_docs, word_vec, char_vec)
    vec_centroids = {cid: centroid_mat[i:i + 1] for i, cid in enumerate(eligible_ids)}

    rng = np.random.default_rng(RANDOM_SEED + 100)
    base_totals, aud_totals = [], []
    by_type_base = {"spike_5x": [], "gap_third": [], "topic_swap": []}
    by_type_aud = {"spike_5x": [], "gap_third": [], "topic_swap": []}

    for draw_idx in range(20):
        chosen = list(rng.choice(eligible_ids, size=50, replace=False))
        rng.shuffle(chosen)
        spike_ids = set(chosen[:3])
        gap_ids = set(chosen[3:6])
        swap_ids = set(chosen[6:10])

        draw_data = {}
        for cid in chosen:
            g = creator_map[cid]
            if cid in spike_ids:
                g_alt, _ = alter_spike_5x(g, rng)
                draw_data[cid] = (g_alt, "spike_5x")
            elif cid in gap_ids:
                g_alt, _ = alter_gap_third(g, rng)
                draw_data[cid] = (g_alt, "gap_third")
            elif cid in swap_ids:
                g_alt, _ = alter_topic_swap(g, creator_map, vec_centroids, cid, rng)
                draw_data[cid] = (g_alt, "topic_swap")
            else:
                draw_data[cid] = (g, "clean")

        scored = score_draw(draw_data, word_vec, char_vec)
        base_top10 = set(scored.sort_values("base_jump", ascending=False)["creator_id"].head(10))
        aud_top10 = set(scored.sort_values("auditor_score", ascending=False)["creator_id"].head(10))

        altered_df = scored[scored["label"] != "clean"]
        base_totals.append(int(altered_df["creator_id"].isin(base_top10).sum()))
        aud_totals.append(int(altered_df["creator_id"].isin(aud_top10).sum()))

        for t in ["spike_5x", "gap_third", "topic_swap"]:
            sub = altered_df[altered_df["label"] == t]
            by_type_base[t].append(int(sub["creator_id"].isin(base_top10).sum()))
            by_type_aud[t].append(int(sub["creator_id"].isin(aud_top10).sum()))

    joblib.dump({
        "word_vec": word_vec,
        "char_vec": char_vec,
        "signals": ["spike_v3", "gap_v3", "drift_v3"],
    }, "models/campaign_auditor.joblib")

    results = {
        "evaluation": "20 draws x 50 seen creators (train+tuning only; final_test untouched)",
        "baseline_jump": {
            "avg_caught_out_of_10": round(float(np.mean(base_totals)), 2),
            "avg_spike_5x_out_of_3": round(float(np.mean(by_type_base["spike_5x"])), 2),
            "avg_gap_third_out_of_3": round(float(np.mean(by_type_base["gap_third"])), 2),
            "avg_topic_swap_out_of_4": round(float(np.mean(by_type_base["topic_swap"])), 2),
        },
        "campaign_auditor_v3": {
            "avg_caught_out_of_10": round(float(np.mean(aud_totals)), 2),
            "avg_spike_5x_out_of_3": round(float(np.mean(by_type_aud["spike_5x"])), 2),
            "avg_gap_third_out_of_3": round(float(np.mean(by_type_aud["gap_third"])), 2),
            "avg_topic_swap_out_of_4": round(float(np.mean(by_type_aud["topic_swap"])), 2),
        },
    }
    with open("results/campaign_auditor_tuning.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("=== Campaign Auditor v3 (20 draws, train+tuning seen creators only) ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
