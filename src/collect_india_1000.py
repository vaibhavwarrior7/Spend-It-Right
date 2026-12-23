"""Collect up to 1,000 STRICTLY INDIAN YouTube creators across ALL niches & 5 follower bands.

Strict India rule:
- Keeps a channel if snippet.country == "IN" (OR it is one of our verified seed channels from indian-creators-500.xlsx).
- Explicitly REJECTS any channel declaring a non-Indian country (e.g. US, GB, CA, TW, BD, PK, etc.).
- If snippet.country is missing and not in verified seed, requires clear Indian-language/India cue in title/description.

Target: 200 creators x 5 follower bands = 1,000 creators, 40+ posts each (up to 200 latest posts/creator).
Saves progress to `found_channels_india_1000.json` so it can resume across daily quota resets without losing work.

Reads YT_API_KEY from environment variable (never hardcode or commit keys).
"""
import json
import os
import random
import re
from datetime import datetime, timezone

import pandas as pd
import requests

KEY = os.environ["YT_API_KEY"]
API = "https://www.googleapis.com/youtube/v3/"
PER_BAND = 200
MIN_POSTS = 40
MAX_POSTS = 200
CACHE = "found_channels_india_1000.json"
OLD_CACHE = "found_channels.json"
VERIFIED_SEED = "verified_seed_channels.csv"

INDIA_CUE_RE = re.compile(
    r"\bindia(n)?\b|\bhindi\b|\btamil\b|\btelugu\b|\bmalayalam\b|\bkannada\b|\bbengali\b|"
    r"\bmarathi\b|\bpunjabi\b|\bgujarati\b|\bdelhi\b|\bmumbai\b|\bbangalore\b|\bbengaluru\b|"
    r"\bhyderabad\b|\bchennai\b|\bkolkata\b|\bpune\b|\bjaipur\b|\bdesi\b|\bbharat\b|"
    r"[\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u0D00-\u0D7F]",  # Devanagari / Tamil / Telugu / Malayalam
    re.I,
)

# Diverse Indian niches (matching ALL 3 PDF sample briefs + core Indian YouTube ecosystem)
NICHE_QUERIES = {
    "beauty_skincare": [
        "sunscreen review india hindi", "skincare routine indian skin", "makeup tutorial india",
        "affordable skincare india", "indian beauty blogger", "haircare routine india",
    ],
    "fashion_style": [
        "men fashion india budget", "indian outfit ideas", "meesho haul india",
        "myntra haul review", "college outfit india", "streetwear india",
    ],
    "fitness_health": [
        "home workout india hindi", "high protein vegetarian india", "gym vlog india",
        "fat loss diet india", "indian fitness youtuber", "yoga hindi beginner",
    ],
    "food_cooking": [
        "indian street food vlog", "easy indian recipe hindi", "high protein recipes india",
        "tiffin recipe india", "cooking channel tamil", "cooking channel telugu",
    ],
    "comedy_entertainment": [
        "indian stand up comedy", "desi comedy sketches", "hindi funny vlog",
        "indian roast video", "family comedy india", "tamil comedy channel",
    ],
    "travel_lifestyle": [
        "solo travel india hindi", "budget travel india", "indian moto vlogger",
        "manali ladakh vlog", "daily vlog india hindi", "indian lifestyle vlog",
    ],
    "tech_gadgets": [
        "smartphone review hindi", "earbuds under 1500 india", "laptop for students india",
        "tech unboxing tamil", "tech review telugu", "budget gadgets india",
    ],
    "gaming_esports": [
        "bgmi gameplay hindi", "free fire india", "minecraft india survival",
        "valorant india", "indian gaming channel", "gta 5 hindi",
    ],
    "finance_education": [
        "personal finance india", "mutual funds hindi", "coding tutorial hindi",
        "stock market beginners india", "jee neet preparation", "english speaking india",
    ],
}


class QuotaDone(Exception):
    pass


def get(endpoint, **params):
    r = requests.get(API + endpoint, params={**params, "key": KEY}, timeout=30)
    if r.status_code in (403, 429) and "quota" in r.text.lower():
        raise QuotaDone
    if r.status_code != 200:
        raise RuntimeError(f"{endpoint} failed: {r.status_code} {r.text[:250]}")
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


def load_cache():
    if os.path.exists(CACHE):
        with open(CACHE, "r", encoding="utf-8") as f:
            return json.load(f)
    ids = {}
    if os.path.exists(VERIFIED_SEED):
        df = pd.read_csv(VERIFIED_SEED)
        for _, r in df.iterrows():
            ids[str(r["creator_id"])] = str(r.get("seed_niche", "seed")).lower()
    if os.path.exists(OLD_CACHE):
        with open(OLD_CACHE, "r", encoding="utf-8") as f:
            old = json.load(f)
        for cid in old.get("ids", []):
            ids.setdefault(cid, "gaming_tech")
    return {"done_queries": [], "id_niche": ids, "checked_non_in": []}


def save_cache(cache):
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f)


def discover(cache, max_new_searches=80):
    id_niche = cache["id_niche"]
    done = set(cache["done_queries"])
    searches_run = 0
    try:
        for niche, queries in NICHE_QUERIES.items():
            for q in queries:
                for order in ["relevance", "date"]:
                    tag = f"{niche}|{q}|{order}"
                    if tag in done:
                        continue
                    if searches_run >= max_new_searches:
                        save_cache(cache)
                        return
                    data = get(
                        "search", part="snippet", q=q, type="video",
                        order=order, maxResults=50, regionCode="IN",
                    )
                    for item in data.get("items", []):
                        cid = item["snippet"]["channelId"]
                        id_niche.setdefault(cid, niche)
                    cache["done_queries"].append(tag)
                    done.add(tag)
                    searches_run += 1
    except QuotaDone:
        print(f"Search quota reached after {searches_run} new searches today; continuing with cached channels.")
    save_cache(cache)


def filter_indian_channels(cache):
    seed_ids = set()
    if os.path.exists(VERIFIED_SEED):
        seed_ids = set(pd.read_csv(VERIFIED_SEED)["creator_id"].astype(str))

    non_in = set(cache.get("checked_non_in", []))
    all_ids = [cid for cid in sorted(cache["id_niche"].keys()) if cid not in non_in]
    kept = []

    for i in range(0, len(all_ids), 50):
        batch = all_ids[i:i + 50]
        try:
            data = get("channels", part="snippet,statistics,contentDetails", id=",".join(batch), maxResults=50)
        except QuotaDone:
            print("Quota reached while fetching channel details.")
            break
        for c in data.get("items", []):
            cid = c["id"]
            sn = c.get("snippet", {})
            st = c.get("statistics", {})
            country = str(sn.get("country", "")).upper().strip()

            # Strict India filter!
            if country and country != "IN":
                non_in.add(cid)
                continue
            if not country and cid not in seed_ids:
                blob = f"{sn.get('title', '')} {sn.get('description', '')}"
                if not INDIA_CUE_RE.search(blob):
                    non_in.add(cid)
                    continue

            if st.get("hiddenSubscriberCount") or int(st.get("videoCount", 0)) < MIN_POSTS:
                continue
            subs = int(st.get("subscriberCount", 0))
            kept.append({
                "creator_id": cid,
                "name": sn.get("title", ""),
                "country": country or "IN_inferred",
                "niche": cache["id_niche"].get(cid, "general"),
                "followers": subs,
                "band": band(subs),
                "uploads": c["contentDetails"]["relatedPlaylists"]["uploads"],
            })

    cache["checked_non_in"] = sorted(non_in)
    save_cache(cache)
    return kept


def fetch_videos(creator):
    vids, token = [], None
    while len(vids) < MAX_POSTS:
        params = {"part": "contentDetails", "playlistId": creator["uploads"], "maxResults": 50}
        if token:
            params["pageToken"] = token
        data = get("playlistItems", **params)
        vids += [i["contentDetails"]["videoId"] for i in data.get("items", [])]
        token = data.get("nextPageToken")
        if not token:
            break
    rows = []
    for i in range(0, len(vids), 50):
        data = get("videos", part="snippet,statistics", id=",".join(vids[i:i + 50]))
        for v in data.get("items", []):
            if "viewCount" not in v.get("statistics", {}):
                continue
            rows.append({
                "creator_id": creator["creator_id"],
                "video_id": v["id"],
                "date": v["snippet"]["publishedAt"],
                "title": v["snippet"]["title"],
                "views": int(v["statistics"]["viewCount"]),
            })
    return rows


def main():
    dry_filter = os.environ.get("DRY_FILTER_ONLY") == "1"
    cache = load_cache()
    print(f"Starting cache: {len(cache['id_niche'])} candidate IDs | {len(cache['done_queries'])} niche searches done")

    if not dry_filter:
        discover(cache, max_new_searches=int(os.environ.get("MAX_SEARCHES", "70")))
        print(f"After discovery: {len(cache['id_niche'])} candidate IDs | {len(cache['done_queries'])} niche searches done")

    channels = filter_indian_channels(cache)
    band_counts_avail = pd.Series([c["band"] for c in channels]).value_counts().to_dict() if channels else {}
    niche_counts_avail = pd.Series([c["niche"] for c in channels]).value_counts().to_dict() if channels else {}
    print(f"Strictly Indian qualifying channels (40+ videos, visible subs): {len(channels)}")
    print("Available by band:", band_counts_avail)
    print("Available by niche:", niche_counts_avail)

    if dry_filter:
        return

    random.Random(42).shuffle(channels)
    kept, posts, count = [], [], {}
    try:
        for c in channels:
            if count.get(c["band"], 0) >= PER_BAND:
                continue
            try:
                rows = fetch_videos(c)
            except RuntimeError as e:
                print("Skipped", c["name"], e)
                continue
            if len(rows) < MIN_POSTS:
                continue
            count[c["band"]] = count.get(c["band"], 0) + 1
            kept.append({k: v for k, v in c.items() if k != "uploads"})
            posts += rows
            if len(kept) % 50 == 0:
                print(f"  Progress: {len(kept)} Indian creators collected | {count}", flush=True)
    except QuotaDone:
        print("Daily quota used up; saving collected Indian dataset so far.")

    now = datetime.now(timezone.utc).isoformat()
    pd.DataFrame(kept).assign(collected_at=now).to_csv("creators_india_1000.csv", index=False)
    pd.DataFrame(posts).to_csv("posts_india_1000.csv", index=False)
    print(f"SAVED creators_india_1000.csv ({len(kept)} creators) and posts_india_1000.csv ({len(posts)} posts)")
    print("Final Indian creators per band:", count)


if __name__ == "__main__":
    main()
