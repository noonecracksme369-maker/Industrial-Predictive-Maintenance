# Industrial AI — Vercel deployment

Vercel-ready FastAPI + scikit-learn + responsive browser dashboard. It replaces the Streamlit server with a FastAPI app and static HTML dashboard.

## Features
- Vercel-detected FastAPI backend (`app.py`)
- `/api/predict` sensor-risk inference endpoint
- `/api/metrics` held-out evaluation metrics
- `/health` health endpoint
- `public/index.html` responsive dashboard with interactive sensor controls
- Packaged `model.joblib` so Vercel does not train the model at cold start

## Model data provenance
The included model is trained from generated educational benchmark labels using AI4I-style features. This is **not the official UCI AI4I target model** and the probabilities are not calibrated to real equipment. The project includes `train_model.py` so you can retrain it from a real downloaded AI4I CSV:

```bash
pip install -r requirements.txt
python train_model.py --csv data/ai4i2020.csv
```

The CSV must contain the columns `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, and `Machine failure`. The script drops identifier and auxiliary failure-mode columns to avoid leakage. Commit the regenerated `model.joblib` before redeploying.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train_model.py  # optional; packaged model already included
uvicorn app:app --reload
```

Open http://127.0.0.1:8000. API docs: http://127.0.0.1:8000/docs.

## Deploy on Vercel via GitHub

1. Extract this ZIP and push the contents of this folder to a new GitHub repository.
2. In Vercel, choose **Add New → Project**, import that GitHub repository.
3. Keep the project root at the repository root. Vercel detects FastAPI from `app.py` and `requirements.txt`; the `vercel.json` rewrites all routes to the FastAPI app.
4. Deploy. No environment variables are required for this demo.
5. Test `/health`, `/api/metrics`, and the dashboard's **Analyze machine risk** button.

If your Vercel dashboard's FastAPI preset already handles routes automatically, the `vercel.json` catch-all rewrite is not necessary; this file is included for explicit single-app routing.

## Endpoints
- `GET /` — dashboard
- `GET /health` — health/status
- `GET /api/metrics` — model evaluation
- `POST /api/predict` — inference

Example request:

```json
{
  "machine_id": "PUMP-01",
  "machine_type": "L",
  "air_temperature_k": 300,
  "process_temperature_k": 310,
  "rotational_speed_rpm": 1500,
  "torque_nm": 40,
  "tool_wear_min": 100
}
```

## Safety / limitations
This is an educational project. Use approved, time-stamped site data and independent validation before operational use. Do not use the prediction endpoint for machine control, emergency shutdown, or safety interlocks.
