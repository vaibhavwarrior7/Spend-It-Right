"""Verify the YouTube channels listed in indian-creators-500.xlsx using the YouTube Data API v3.

Reads YT_API_KEY from the environment (never hardcode or commit the key).
- Instagram rows cannot be verified via YouTube Data API and are logged as excluded.
- Each YouTube row is searched via the YouTube Data API, then channel details
  (real subscriber count, video count, hiddenSubscriberCount) are fetched from `channels`.
- Outputs:
    verified_seed_channels.csv   (all verified YouTube creators with real API stats)
    seed_verification_report.csv (full audit trail: verified, unverified, or excluded Instagram)
    found_channels.json          (seeded with verified YouTube channel IDs for collect_creators.py)
"""
import json
import os
import re
from datetime import datetime, timezone

import pandas as pd
import requests

KEY = os.environ["YT_API_KEY"]
API = "https://www.googleapis.com/youtube/v3/"
SEED_FILE = "indian-creators-500.xlsx"
CACHE = "found_channels.json"
MIN_POSTS = 40


class QuotaDone(Exception):
    pass


def normalize(text):
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def get(endpoint, **params):
    r = requests.get(API + endpoint, params={**params, "key": KEY}, timeout=30)
    if r.status_code in (403, 429) and "quota" in r.text.lower():
        raise QuotaDone
    if r.status_code != 200:
        raise RuntimeError(f"{endpoint} failed: {r.status_code} {r.text[:300]}")
    return r.json()


def band(subs):
    for limit, name in [
        (10_000, "under_10k"),
        (50_000, "10k_50k"),
        (250_000, "50k_250k"),
        (1_000_000, "250k_1m"),
    ]:
        if subs < limit:
            return name
    return "1m_plus"


def pick_best_channel(creator_name, items):
    """Return (channel_id, match_type) if a plausible match is found among search results."""
    target = normalize(creator_name)
    if not target or not items:
        return None, "no_results"
    # 1. Exact normalized title match
    for item in items:
        title = item["snippet"]["title"]
        if normalize(title) == target:
            return item["snippet"]["channelId"], "exact_title"
    # 2. Substring match in either direction
    for item in items:
        title_norm = normalize(item["snippet"]["title"])
        if target in title_norm or title_norm in target:
            return item["snippet"]["channelId"], "partial_title"
    # 3. No confident match — do not guess blindly
    return None, "weak_match"


def main():
    df = pd.read_excel(SEED_FILE)
    now = datetime.now(timezone.utc).isoformat()

    report_rows = []
    candidate_ids = []
    id_to_seed = {}
    quota_hit = False

    yt_df = df[df["Platform"].astype(str).str.strip().str.lower() == "youtube"].copy()
    ig_df = df[df["Platform"].astype(str).str.strip().str.lower() != "youtube"].copy()

    print(f"Total seed rows: {len(df)} | YouTube: {len(yt_df)} | Non-YouTube (excluded): {len(ig_df)}")

    for _, row in ig_df.iterrows():
        report_rows.append({
            "seed_no": row["No."],
            "seed_name": row["Creator"],
            "platform": row["Platform"],
            "seed_niche": row.get("Niche", ""),
            "seed_reported_audience": row.get("Reported audience", ""),
            "status": "excluded_platform",
            "reason": "Instagram/non-YouTube account cannot be verified with YouTube Data API",
            "creator_id": "",
            "api_title": "",
            "api_followers": "",
            "api_video_count": "",
            "band": "",
            "match_type": "",
        })

    for idx, row in yt_df.iterrows():
        name = str(row["Creator"]).strip()
        if quota_hit:
            report_rows.append({
                "seed_no": row["No."],
                "seed_name": name,
                "platform": "YouTube",
                "seed_niche": row.get("Niche", ""),
                "seed_reported_audience": row.get("Reported audience", ""),
                "status": "pending_quota",
                "reason": "Daily search quota reached before checking this row",
                "creator_id": "",
                "api_title": "",
                "api_followers": "",
                "api_video_count": "",
                "band": "",
                "match_type": "",
            })
            continue
        try:
            data = get("search", part="snippet", q=name, type="channel", maxResults=5)
            cid, match_type = pick_best_channel(name, data.get("items", []))
            if not cid:
                report_rows.append({
                    "seed_no": row["No."],
                    "seed_name": name,
                    "platform": "YouTube",
                    "seed_niche": row.get("Niche", ""),
                    "seed_reported_audience": row.get("Reported audience", ""),
                    "status": "unverified",
                    "reason": match_type,
                    "creator_id": "",
                    "api_title": "",
                    "api_followers": "",
                    "api_video_count": "",
                    "band": "",
                    "match_type": match_type,
                })
                continue
            candidate_ids.append(cid)
            id_to_seed.setdefault(cid, []).append((row, match_type))
        except QuotaDone:
            print(f"Quota reached while searching '{name}'. Saving progress so far.")
            quota_hit = True
            report_rows.append({
                "seed_no": row["No."],
                "seed_name": name,
                "platform": "YouTube",
                "seed_niche": row.get("Niche", ""),
                "seed_reported_audience": row.get("Reported audience", ""),
                "status": "pending_quota",
                "reason": "Daily search quota reached",
                "creator_id": "",
                "api_title": "",
                "api_followers": "",
                "api_video_count": "",
                "band": "",
                "match_type": "",
            })

    unique_ids = sorted(set(candidate_ids))
    channel_info = {}
    for i in range(0, len(unique_ids), 50):
        data = get(
            "channels",
            part="snippet,statistics",
            id=",".join(unique_ids[i:i + 50]),
            maxResults=50,
        )
        for c in data.get("items", []):
            s = c["statistics"]
            subs = int(s.get("subscriberCount", 0)) if not s.get("hiddenSubscriberCount") else None
            channel_info[c["id"]] = {
                "creator_id": c["id"],
                "api_title": c["snippet"]["title"],
                "hidden_subs": bool(s.get("hiddenSubscriberCount")),
                "api_followers": subs,
                "api_video_count": int(s.get("videoCount", 0)),
                "band": band(subs) if subs is not None else "",
            }

    verified_rows = []
    seen_verified_ids = set()
    for cid, seed_entries in id_to_seed.items():
        info = channel_info.get(cid)
        for row, match_type in seed_entries:
            name = str(row["Creator"]).strip()
            if not info:
                status, reason = "unverified", "channel_id_not_returned"
                api_title = api_followers = api_vids = b = ""
            elif info["hidden_subs"]:
                status, reason = "excluded_hidden_subs", "Subscriber count is hidden by creator"
                api_title, api_followers, api_vids, b = info["api_title"], "", info["api_video_count"], ""
            elif info["api_video_count"] < MIN_POSTS:
                status, reason = "verified_too_few_posts", f"Only {info['api_video_count']} videos (< {MIN_POSTS})"
                api_title, api_followers, api_vids, b = info["api_title"], info["api_followers"], info["api_video_count"], info["band"]
            elif cid in seen_verified_ids:
                status, reason = "verified_duplicate", "Same YouTube channel already matched an earlier seed row"
                api_title, api_followers, api_vids, b = info["api_title"], info["api_followers"], info["api_video_count"], info["band"]
            else:
                status, reason = "verified", "Matched and verified via YouTube Data API"
                api_title, api_followers, api_vids, b = info["api_title"], info["api_followers"], info["api_video_count"], info["band"]
                seen_verified_ids.add(cid)
                verified_rows.append({
                    "creator_id": cid,
                    "name": info["api_title"],
                    "seed_name": name,
                    "seed_niche": row.get("Niche", ""),
                    "followers": info["api_followers"],
                    "video_count": info["api_video_count"],
                    "band": info["band"],
                    "match_type": match_type,
                    "collected_at": now,
                })

            report_rows.append({
                "seed_no": row["No."],
                "seed_name": name,
                "platform": "YouTube",
                "seed_niche": row.get("Niche", ""),
                "seed_reported_audience": row.get("Reported audience", ""),
                "status": status,
                "reason": reason,
                "creator_id": cid,
                "api_title": api_title,
                "api_followers": api_followers,
                "api_video_count": api_vids,
                "band": b,
                "match_type": match_type,
            })

    report_df = pd.DataFrame(report_rows).sort_values("seed_no")
    report_df.to_csv("seed_verification_report.csv", index=False)

    verified_df = pd.DataFrame(verified_rows)
    verified_df.to_csv("verified_seed_channels.csv", index=False)

    # Seed found_channels.json so collect_creators.py includes all verified seed channels
    cache = {"done": [], "ids": []}
    if os.path.exists(CACHE):
        with open(CACHE, "r", encoding="utf-8") as f:
            cache = json.load(f)
    merged_ids = sorted(set(cache.get("ids", [])) | seen_verified_ids)
    cache["ids"] = merged_ids
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)

    print("\n--- Seed Verification Summary ---")
    print(report_df["status"].value_counts().to_string())
    print(f"\nVerified unique YouTube channels (40+ videos, visible subs): {len(verified_df)}")
    if len(verified_df):
        print("Verified by band:")
        print(verified_df["band"].value_counts().to_string())
    print(f"Total channel IDs seeded into {CACHE}: {len(merged_ids)}")


if __name__ == "__main__":
    main()
