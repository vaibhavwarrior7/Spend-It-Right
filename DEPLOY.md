# Deploy "Spend It Right" Online (Beginner Guide)

Your app is now ready for **multi-user online hosting** (`ThreadingHTTPServer`, `0.0.0.0:$PORT`, `requirements.txt`, and `Dockerfile`).

> [!IMPORTANT]
> **Keep raw data & API keys safe!**
> Never upload `YT_API_KEY`, `.env`, or raw YouTube CSVs (`creators.csv`, `posts.csv`) to a **public** GitHub repo.
> Use a **private** repo (for private/team testing) or mount the CSVs as secret/persistent files on your host.

---

## Option 1: Render.com (Easiest for Beginners)
1. Push your project to a **private** GitHub repo (making sure `YT_API_KEY` and `.env` are **not** included).
2. Sign up at https://render.com and click **New → Web Service**.
3. Connect your private GitHub repo and choose:
   - **Runtime:** `Docker` (uses the included [`Dockerfile`](Dockerfile))
   - **Instance Type:** Free or Starter (Starter recommended if ~25s cold load feels slow)
4. Click **Create Web Service**.
5. Render gives you a live shareable URL like `https://spend-it-right.onrender.com` that multiple people can open from any phone or laptop.

---

## Option 2: Railway.app (Fastest Cold Starts)
1. Go to https://railway.app and click **New Project → Deploy from GitHub repo** (private repo).
2. Railway automatically detects [`Dockerfile`](Dockerfile) and binds `PORT`.
3. Click **Settings → Generate Domain** to get your public `https://...up.railway.app` link.

---

## Option 3: Hugging Face Spaces (Free, Great for Hackathon Demos)
1. Create a new **Space** on https://huggingface.co/spaces → choose **Docker** SDK.
2. Upload your code + `Dockerfile` (note: Hugging Face Docker expects port `7860`, so set Space variable `PORT=7860`).
3. Your app is live at `https://huggingface.co/spaces/<your-name>/<space-name>`.

---

## Checking Before You Deploy
- Test that `requirements.txt` and `Dockerfile` exist in the project root.
- Verify no API key is hardcoded anywhere (`git grep "AIza"` should return nothing).
- Note on multi-user editing: `app/server.py` currently uses `ThreadingHTTPServer` so many people can visit simultaneously. Before scaling to dozens of simultaneous editors, move `CURRENT_STATE` to per-browser session IDs so one user changing the budget doesn't overwrite another user's view.
