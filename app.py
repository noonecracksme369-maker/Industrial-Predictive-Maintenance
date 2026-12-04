from pathlib import Path
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).parent
ARTIFACT = joblib.load(ROOT / "model.joblib")
MODEL = ARTIFACT["model"]
METRICS = ARTIFACT["metrics"]
DATA_SOURCE = ARTIFACT["data_source"]
FEATURES = ARTIFACT["features"]

app = FastAPI(title="Industrial AI Predictive Maintenance", version="1.0.0",
              description="Vercel-hosted student demo for predictive maintenance.")

class SensorInput(BaseModel):
    machine_id: str = Field(default="PUMP-01", min_length=1, max_length=40)
    machine_type: Literal["L", "M", "H"] = "L"
    air_temperature_k: float = Field(default=300.0, ge=270, le=330)
    process_temperature_k: float = Field(default=310.0, ge=270, le=350)
    rotational_speed_rpm: float = Field(default=1500, ge=0, le=10000)
    torque_nm: float = Field(default=40.0, ge=0, le=200)
    tool_wear_min: float = Field(default=100, ge=0, le=1000)

@app.get("/")
def home():
    return FileResponse(ROOT / "public" / "index.html")

@app.get("/health")
def health():
    return {"status": "ok", "model": "Random Forest", "data_source": DATA_SOURCE}

@app.get("/api/metrics")
def metrics():
    return {**METRICS, "model": "Random Forest", "data_source": DATA_SOURCE}

@app.post("/api/predict")
def predict(payload: SensorInput):
    row = pd.DataFrame([{
        "Type": payload.machine_type,
        "Air temperature [K]": payload.air_temperature_k,
        "Process temperature [K]": payload.process_temperature_k,
        "Rotational speed [rpm]": payload.rotational_speed_rpm,
        "Torque [Nm]": payload.torque_nm,
        "Tool wear [min]": payload.tool_wear_min,
    }], columns=FEATURES)
    try:
        probability = float(MODEL.predict_proba(row)[0][1])
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Model inference failed") from exc
    risk = "HIGH" if probability >= 0.65 else ("MEDIUM" if probability >= 0.25 else "LOW")
    sensors = {
        "air_temperature": "WARNING" if payload.air_temperature_k >= 303 else "NORMAL",
        "process_temperature": "WARNING" if payload.process_temperature_k >= 313 else "NORMAL",
        "rotational_speed": "WARNING" if payload.rotational_speed_rpm < 1000 or payload.rotational_speed_rpm > 2500 else "NORMAL",
        "torque": "WARNING" if payload.torque_nm >= 55 else "NORMAL",
        "tool_wear": "WARNING" if payload.tool_wear_min >= 200 else "NORMAL",
    }
    action = {
        "HIGH": "Verify the sensor readings and arrange a maintenance inspection according to site procedures.",
        "MEDIUM": "Review sensor trends and consider scheduling a maintenance check.",
        "LOW": "Continue routine monitoring and planned preventive maintenance."
    }[risk]
    return {"machine_id": payload.machine_id, "risk_level": risk,
            "failure_probability_percent": round(probability * 100, 2),
            "sensor_status": sensors, "recommended_action": action,
            "model": "Random Forest", "data_source": DATA_SOURCE,
            "disclaimer": "Educational demo trained on generated benchmark labels unless retrained with an AI4I CSV. Not calibrated for real equipment or certified for safety."}

# Serve frontend files after API routes. Vercel detects this FastAPI app.
app.mount("/assets", StaticFiles(directory=ROOT / "public"), name="assets")
