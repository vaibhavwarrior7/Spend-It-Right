"""Collect up to 500 gaming/tech YouTube creators across five follower bands.

Setup:  pip install requests pandas
Key:    set the environment variable YT_API_KEY (never put the key in GitHub)
Run:    python collect_creators.py
Output: creators.csv and posts.csv

If search stops at the daily quota, run again the next day: searches already done are skipped.
"""
import json
import os
import random
from datetime import datetime, timezone

import pandas as pd
import requests

KEY = os.environ["YT_API_KEY"]
API = "https://www.googleapis.com/youtube/v3/"
PER_BAND = 100
MIN_POSTS = 40
MAX_POSTS = 200
CACHE = "found_channels.json"

QUERIES = [
    "gaming headset review", "budget gaming phone test", "mobile gaming india",
    "pc build budget", "tech unboxing hindi", "tech review tamil", "tech review telugu",
    "bgmi gameplay", "free fire gameplay", "minecraft survival india", "valorant india",
    "gta roleplay", "earbuds under 1000", "laptop for students", "keyboard mouse review",
    "indie game review", "small gaming channel", "smartphone comparison",
    "gaming setup tour", "console gaming india", "monitor review", "gadgets under 500",
]


class QuotaDone(Exception):
    pass


def get(endpoint, **params):
    r = requests.get(API + endpoint, params={**params, "key": KEY}, timeout=30)
    if r.status_code in (403, 429) and "quota" in r.text.lower():
        raise QuotaDone
    if r.status_code != 200:
        # Do not print the URL: it contains the key
        raise RuntimeError(f"{endpoint} failed: {r.status_code} {r.text[:300]}")
    return r.json()


def band(subs):
    for limit, name in [(10_000, "under_10k"), (50_000, "10k_50k"),
                        (250_000, "50k_250k"), (1_000_000, "250k_1m")]:
        if subs < limit:
            return name
    return "1m_plus"


def discover():
    cache = {"done": [], "ids": []}
    if os.path.exists(CACHE):
        with open(CACHE) as f:
            cache = json.load(f)
    ids = set(cache["ids"])
    try:
        for q in QUERIES:
            for order in ["relevance", "date", "viewCount"]:
                tag = f"{q}|{order}"
                if tag in cache["done"]:
                    continue
                data = get("search", part="snippet", q=q, type="video", order=order,
                           maxResults=50, regionCode="IN")
                ids.update(i["snippet"]["channelId"] for i in data.get("items", []))
                cache["done"].append(tag)
    except QuotaDone:
        print("Search quota used up for today, continuing with channels found so far.")
    cache["ids"] = sorted(ids)
    with open(CACHE, "w") as f:
        json.dump(cache, f)
    return cache["ids"]


def channel_details(ids):
    for i in range(0, len(ids), 50):
        data = get("channels", part="snippet,statistics,contentDetails",
                   id=",".join(ids[i:i + 50]), maxResults=50)
        for c in data.get("items", []):
            s = c["statistics"]
            if s.get("hiddenSubscriberCount") or int(s.get("videoCount", 0)) < MIN_POSTS:
                continue
            subs = int(s.get("subscriberCount", 0))
            yield {"creator_id": c["id"], "name": c["snippet"]["title"],
                   "followers": subs, "band": band(subs),
                   "uploads": c["contentDetails"]["relatedPlaylists"]["uploads"]}


def videos(creator):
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
            if "viewCount" not in v["statistics"]:
                continue
            rows.append({"creator_id": creator["creator_id"], "video_id": v["id"],
                         "date": v["snippet"]["publishedAt"], "title": v["snippet"]["title"],
                         "views": int(v["statistics"]["viewCount"])})
    return rows


def main():
    channels = list(channel_details(discover()))
    random.Random(42).shuffle(channels)
    kept, posts, count = [], [], {}
    try:
        for c in channels:
            if count.get(c["band"], 0) >= PER_BAND:
                continue
            try:
                rows = videos(c)
            except RuntimeError as e:
                print("Skipped", c["name"], e)
                continue
            if len(rows) < MIN_POSTS:
                continue
            count[c["band"]] = count.get(c["band"], 0) + 1
            kept.append({k: v for k, v in c.items() if k != "uploads"})
            posts += rows
    except QuotaDone:
        print("Daily quota used up; saving what was collected.")
    now = datetime.now(timezone.utc).isoformat()
    pd.DataFrame(kept).assign(collected_at=now).to_csv("creators.csv", index=False)
    pd.DataFrame(posts).to_csv("posts.csv", index=False)
    print("Creators per band:", count, "Total:", len(kept))


if __name__ == "__main__":
    main()
