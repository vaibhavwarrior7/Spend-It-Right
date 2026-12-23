# Spend It Right — Data Note (Day 3 Frozen Spec)

> **Status:** Data collection complete. No models or app built yet.
> Once submitted on Day 3, the split dates, random seed, and unseen creator list below must **not** change without a mentor's approval.

---

## 1. Sources

1. **YouTube Data API v3 (primary & sole source of final dataset)**
   - Endpoints used: `search`, `channels`, `playlistItems`, `videos`.
   - Accessed with an API key read strictly from the `YT_API_KEY` environment variable (never committed to GitHub).
   - Collected on **`2026-12-23T12:01:11Z`** (single-day snapshot).
2. **Seed file `indian-creators-500.xlsx` (used only for verification & candidate seeding)**
   - Contained 500 rows:
     - **424 Instagram rows** (directory snapshots from `influencersworship.com` and `limurse.ai`) — **excluded** because the YouTube Data API cannot verify Instagram accounts.
     - **76 YouTube rows** (30 Gaming, 46 Education/technology, all originally marked `Unverified` with blank follower counts).
   - Every YouTube seed row was checked via `verify_seed.py` against the YouTube Data API v3:
     - **66 verified** unique YouTube channels (visible subscriber count, 40+ public videos).
     - **7 excluded (`verified_too_few_posts`)** — weak/impersonator matches with `< 40` videos (e.g., `S8UL Esports`, `ScoutOP`, `K18 Gaming`, `Gulag Gamer`, `Ankur Warikoo`, `Sharan Hegde`, `Soch by Mohak Mangal`).
     - **2 excluded (`unverified`)** — no confident match (`Kullabs`, `Practical Psychology India`).
     - **1 excluded (`verified_duplicate`)** — `Alakh Pandey` resolved to the same channel as `Physics Wallah` (`Physics Wallah - Alakh Pandey`).
   - All 66 verified seed channel IDs were seeded into `found_channels.json`.
   - `collect_creators.py` then ran 66 searches (22 gaming/tech queries × 3 sort orders: `relevance`, `date`, `viewCount`, `regionCode="IN"`), discovering **1,842 unique YouTube channel IDs**, shuffling with seed `42`, and keeping the first **100 qualifying creators per band** (**500 total**, of which **21** are from the verified seed list).

### Best Matching Campaign Brief
- **Budget gaming headset** (Launch awareness | Students; gaming, technology reviews | Avoid: violent or adult content).

---

## 2. Licence & Terms

- Collected exclusively through the official **YouTube Data API v3** under the **YouTube API Services Terms of Service** and Developer Policies (https://developers.google.com/youtube/terms/api-services-terms-of-service).
- No unauthorized scraping was performed.
- Raw data files (`creators.csv`, `posts.csv`, `unseen_creators.csv`, `seed_verification_report.csv`, `verified_seed_channels.csv`, `found_channels.json`, `indian-creators-500.xlsx`) and API keys are **excluded from GitHub** via `.gitignore`.
- Creator data is used solely for this challenge. We do not contact creators, build profiles of private individuals, or infer sensitive personal details.

---

## 3. Dataset Size & Quality Checks

| Metric | Value | Requirement | Status |
|---|---|---|---|
| Unique creators | **500** | ≥ 300 | Pass |
| Total posts | **89,423** | — | Pass |
| Posts per creator (min / median / max) | **40 / 200 / 200** | ≥ 40 each | Pass |
| Price bands covered | **5 of 5** (100 each) | ≥ 3 of 5 | Pass |
| Overall date range | `2008-08-12` to `2026-12-23` (**6,707 days**) | ≥ 12 months | Pass |
| Median creator history span | **383 days** (257 creators ≥ 365 days) | ≥ 12 months | Pass |
| Duplicate `(creator_id, video_id)` rows | **0** | 0 | Pass |
| Missing titles / views / follower counts | **0 / 0 / 0** | 0 | Pass |
| Negative views | **0** | 0 | Pass |

### Creators per Price Band (Rate Card from PDF p. 7)

| Band (`creators.csv`) | Followers | Price per post | Creators |
|---|---|---|---|
| `under_10k` | Under 10,000 | ₹5,000 | **100** |
| `10k_50k` | 10,000 to 49,999 | ₹12,000 | **100** |
| `50k_250k` | 50,000 to 249,999 | ₹40,000 | **100** |
| `250k_1m` | 250,000 to 999,999 | ₹1,20,000 | **100** |
| `1m_plus` | 1,000,000 or more | ₹3,00,000 | **100** |

---

## 4. Result Measure & Split Rules (Frozen)

- **Single result measure:** `views` (used throughout all tasks and baselines).
- **Random seed:** **`42`** (used in `collect_creators.py` channel shuffle and `validate_and_split.py` unseen creator selection).
- **Collection timestamp (UTC):** `2026-12-23T12:01:11.194105+00:00`.
- **Single-day snapshot rule (Appendix p. 12):** Because all `views` were collected on one date, we count back **30 days** from the collection date (`2026-11-23T00:00:00Z`), then take the last 8 weeks (56 days) as the final test and the 8 weeks before that as tuning:

| Split | Start (UTC) | End (UTC) | Seen Creators Posts | Unseen Creators Posts | Total Posts |
|---|---|---|---|---|---|
| **Training** | `2008-08-12` | `< 2026-08-03T00:00:00Z` | 42,391 | 4,633 | **47,024** |
| **Tuning (validation)** | `2026-08-03T00:00:00Z` | `< 2026-09-28T00:00:00Z` | 10,054 | 1,337 | **11,391** |
| **Final test** | `2026-09-28T00:00:00Z` | `<= 2026-11-23T00:00:00Z` | 14,688 | 1,885 | **16,573** |
| **30-day buffer (excluded)** | `> 2026-11-23T00:00:00Z` | `2026-12-23T12:00:12Z` | 13,440 | 995 | **14,435** |

### Two Allowed Exceptions (Stated per Appendix Rule 4)
1. **Snapshot follower count:** The subscriber count collected on `2026-12-23` may be used for the **rate card** (price per post) and the **most-followed baseline**, but **never as a model input**.
2. **Single-day final views:** Because all `views` were collected on one date, models may use the final `views` of earlier posts published **at least 7 days before** the prediction date.

---

## 5. Known Gaps & Limitations

1. **Instagram rows excluded:** 424 Instagram creators in `indian-creators-500.xlsx` could not be verified via the YouTube Data API and were replaced with API-verified YouTube creators in gaming/tech across all 5 follower bands.
2. **Capped at 200 latest videos per creator:** `collect_creators.py` sets `MAX_POSTS = 200`. Very frequent uploaders have shorter individual histories (257 of 500 creators span ≥ 365 days individually; median span is 383 days). Older training posts may be missing for prolific daily channels.
3. **768 zero-view posts (0.86%):** Likely scheduled streams, newly published videos, or videos whose view counters were temporarily zero/unavailable at snapshot time.
4. **Geographic / language mix:** Passing `regionCode="IN"` to YouTube search prioritizes India-relevant videos but does not strictly filter by channel country, so a small number of non-Indian or non-English tech/gaming channels are present (e.g., `阿森 (AsSen)`, `CSM Technology BD`).
5. **Partial-title seed matches:** A few verified seed rows matched official sub-channels via partial title matching (e.g., `CA Rachana Ranade (Hindi)`, `UP Board By Khan Sir`, `Vedantu CBSE 9th`, `Unacademy IAS: English`, `MrJayPlays Kick Livestreams`).
6. **Past views do not prove future campaign outcomes:** Views are observed snapshots, not guaranteed paid-sponsorship conversions, and YouTube Shorts are mixed with long-form videos in the `uploads` playlist.

---

## 6. Unseen Creators List (10% = 50 Creators, Random Seed = `42`)

Held out of **both training and tuning**. Distribution across bands: `under_10k`: **14**, `10k_50k`: **10**, `50k_250k`: **9**, `250k_1m`: **11**, `1m_plus`: **6**.

| # | `creator_id` | Channel Name | Followers (snapshot) | Band |
|---|---|---|---|---|
| 1 | `UCPEGArg9hMGgtKZWyuyqbZw` | Oops Everything | 46,000 | `10k_50k` |
| 2 | `UC60FxZ3ifk5ggDNA_FftEYw` | Donn | 33,300 | `10k_50k` |
| 3 | `UC0oSy8ubVLWnGGTuBV9YdRQ` | Not Gamer Range | 28,800 | `10k_50k` |
| 4 | `UCRKnm4fV45pK0nALZAvrp_g` | GenX Gaming | 24,700 | `10k_50k` |
| 5 | `UCnQvJuqvrhCcaCrLE7lU9DA` | cringekids | 23,300 | `10k_50k` |
| 6 | `UCs0igQj5TEYpVPiw1wPoPkA` | ARI RJ27 | 22,600 | `10k_50k` |
| 7 | `UCRMuSnsVd6-6jK8hhrpanqA` | Wake Up Fantasy | 21,600 | `10k_50k` |
| 8 | `UC_nGWvciE_i6dJUQ314yKCA` | Universal Tech Hub | 16,400 | `10k_50k` |
| 9 | `UCZWjJJAJCH_ylJM0di9n3Eg` | xfazes | 16,100 | `10k_50k` |
| 10 | `UC7aRT48Z5MK1mOnrGgSXBww` | Chelsea Blossom Games | 14,400 | `10k_50k` |
| 11 | `UCSncGB_s0tuWN-4l-58mmvQ` | ProBoiz 95 | 9,630,000 | `1m_plus` |
| 12 | `UCdoDYkupTElV62K7ttA_E4w` | TechBar | 5,810,000 | `1m_plus` |
| 13 | `UCF6pGIKofhHhMpC-88AuEYw` | Cat And Rat | 4,820,000 | `1m_plus` |
| 14 | `UCkpgytHFxc69qJzxkukYyOw` | Loud Oli Tech | 2,140,000 | `1m_plus` |
| 15 | `UCbeFte4c9IlPu4EbeMB9UZQ` | Dagwummy | 1,470,000 | `1m_plus` |
| 16 | `UCDrf0V4fcBr5FlCtKwvpfwA` | College Wallah | 1,100,000 | `1m_plus` |
| 17 | `UCgfY7rHw84nPSpaypdMYnVg` | Bony Joshi Infinity | 884,000 | `250k_1m` |
| 18 | `UCeyyk9yemyyjHNvzuDMSC9w` | eggwick | 667,000 | `250k_1m` |
| 19 | `UCHbJBLZzRKF9PPlPNQte74A` | Zindabad Plays | 657,000 | `250k_1m` |
| 20 | `UCWDQhqu0Yw0UOEd_He-k6YA` | Mad Vise | 654,000 | `250k_1m` |
| 21 | `UCBVDOqAOemETfc-MOn4fqgA` | PrasadAutomobile | 631,000 | `250k_1m` |
| 22 | `UC0oiRh3zmr1AKkxN6_OJNRw` | Ben Rowlands | 612,000 | `250k_1m` |
| 23 | `UCc31yj8HD0epjbu3hp150MQ` | Billie Bust Up! | 583,000 | `250k_1m` |
| 24 | `UCkHiLtR71iNALbKSLHvvhCw` | Mr Sneak | 540,000 | `250k_1m` |
| 25 | `UCEAMLkMKtq6YhmaZdUT1ywA` | This is Tech Today | 510,000 | `250k_1m` |
| 26 | `UCgRaK4A7yi4ZELCLUjdP_pg` | TechDweeb | 331,000 | `250k_1m` |
| 27 | `UCDAUhy3xxELJ5k6V2x2TZZA` | Wicked Wizard | 263,000 | `250k_1m` |
| 28 | `UCis7FX1hbwDXd515n_LOK-A` | DL84 VLOGS(sandeep) | 208,000 | `50k_250k` |
| 29 | `UC0JV7AHodzghj_hX-iG4QHg` | Rahul Hinduja | 181,000 | `50k_250k` |
| 30 | `UC0hAlPBdvWv5uVTdwG6dCfQ` | Incredible Gaming | 119,000 | `50k_250k` |
| 31 | `UCibWZzkjMuzaYd0epLLjRpA` | PUBG BOX | 114,000 | `50k_250k` |
| 32 | `UCMOsHoL_mBexLC5tQcNR6zA` | MrStarTech | 109,000 | `50k_250k` |
| 33 | `UCDK1ODsBE9hoIbVdcguvpNQ` | 阿森 (AsSen) | 94,500 | `50k_250k` |
| 34 | `UC96LYwivB3JOAsMMg6vYoKQ` | SPIDEY on the Beat | 65,900 | `50k_250k` |
| 35 | `UCGtFfAJcignNrOZXn6L7Njg` | Techarsh | 64,400 | `50k_250k` |
| 36 | `UCOB1IYndvkgJltAgxNSbT0g` | Reign Gaming | 50,400 | `50k_250k` |
| 37 | `UC4OwO-IqKFvknQQ99vqg-GA` | Tech Gravity | 9,860 | `under_10k` |
| 38 | `UCh2ukOiWhFpQQxJ9E6wHbnw` | K4Tech | 6,610 | `under_10k` |
| 39 | `UCLzPbHp5oX7uNJ6u5SESbNA` | Shivam Tech Info | 4,960 | `under_10k` |
| 40 | `UCy-44ZDm08LD1-9HpXO9Luw` | Bollywood Girl | 4,100 | `under_10k` |
| 41 | `UC4UNyuimVjilXG_7ohXbcyg` | Beez__Gaming | 2,260 | `under_10k` |
| 42 | `UCt-gx2f1tR_t41cgBQ4IaEg` | OreaaDuBECO | 1,640 | `under_10k` |
| 43 | `UCdNtuvdMfWh43hbp1uYNghw` | jardani | 1,480 | `under_10k` |
| 44 | `UC4AHpwEirp6ygZTxpBaJfJQ` | CSM Technology BD | 986 | `under_10k` |
| 45 | `UCbkWXJjG2qngDdPbbPVepIQ` | MiNote5Pro | 210 | `under_10k` |
| 46 | `UC8y3SJtohj3b87wls7XeAOQ` | Courtney Rodrigues | 163 | `under_10k` |
| 47 | `UCD7L7vCC3ff_G5WVqIP41oQ` | Gill gaming | 146 | `under_10k` |
| 48 | `UCnhg9JwekTPYnN1e2ipWIww` | Dekuislive | 144 | `under_10k` |
| 49 | `UC4wNKiA5LmE53cXr60s8dGQ` | YyKim | 42 | `under_10k` |
| 50 | `UC-Va2tmnwrNr1lXj8gMKTgA` | Roleplay Systems | 9 | `under_10k` |
