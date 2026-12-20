# Deploy to Render

The project is ready for Render but is **not deployed yet**. Deploying needs your own GitHub and Render accounts.

## 1. Put the project on GitHub
1. Create a new empty repository on github.com (for example `student-analytics-pro`).
2. In the project folder run:
   ```bash
   git init
   git add .
   git commit -m "Student Analytics Pro"
   git branch -M main
   git remote add origin https://github.com/<your-username>/student-analytics-pro.git
   git push -u origin main
   ```

## 2. Create the service on Render
**Option A, Blueprint (easiest):** in Render choose *New +* → *Blueprint*, select your repository. Render reads
`render.yaml` and fills in everything, including a generated `SECRET_KEY`.

**Option B, manual:** *New +* → *Web Service* → select the repository, then set:

| Setting | Value |
|---|---|
| Runtime | Python 3 |
| Build command | `pip install -r requirements.txt` |
| Start command | `gunicorn app:app --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT` |
| Health check path | `/healthz` |
| Plan | Free |

## 3. Environment variables
| Name | Value | Why |
|---|---|---|
| `PYTHON_VERSION` | `3.12.7` | Pandas 3 needs Python 3.11+ |
| `SECRET_KEY` | any long random text (Render can generate it) | signs the session cookie |
| `RENDER` | set automatically by Render | turns on secure (HTTPS-only) cookies |

## 4. Things to know on the free plan
- The service sleeps after inactivity, so the first visit afterwards takes about a minute.
- Visitors' working data lives in memory. When the service restarts or sleeps, sessions reset and the app
  loads the default dataset again (it shows a notice).
- Keep **one** worker (`--workers 1`). With several workers, a visitor's requests could land on a worker
  that does not hold their data.
- Render's disk is temporary. The app does not save uploads.

## 5. After deploying
Open `https://<your-service>.onrender.com`, check the Dashboard loads, upload a small CSV, and run one cleaning step.
