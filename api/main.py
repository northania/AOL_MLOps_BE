import json
import os
from datetime import date as Date

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.core import (COMPARISON_PATH, DATA_PATH, MODEL_PATH, TEST_DAYS,
                      check_model, clean, predict_one, validate)

def get_frontend_origins() -> list[str]:
    raw = os.getenv("FRONTEND_ORIGINS", "http://localhost:5173")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def is_reload_enabled() -> bool:
    return os.getenv("ENABLE_MODEL_RELOAD", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


SERVED = "LightGBM + Optuna"
app = FastAPI(title="JakartaAir Forecast API", version="1.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_frontend_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
state = {}


def load():
    data = clean(pd.read_csv(DATA_PATH, parse_dates=["date"]))
    validate(data)
    comparison = json.loads(COMPARISON_PATH.read_text())
    # update paling akhir: kalau ada yang gagal di atas, state lama tetap utuh
    state.update(data=data, model=joblib.load(MODEL_PATH), comparison=comparison,
                 test_mae=comparison[SERVED]["mae"])


load()


@app.get("/health")
def health():
    d = state["data"]["date"]
    return {"status": "ok", "data_from": f"{d.min():%Y-%m-%d}", "data_until": f"{d.max():%Y-%m-%d}",
            "model": SERVED, "test_mae": state["test_mae"]}

@app.get("/predict")
def predict(date: Date | None = None):
    try:
        return predict_one(state["data"], state["model"], date)
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.get("/monitoring")
def monitoring(simulate_drift: bool = False):
    return check_model(state["data"], state["model"], state["test_mae"], simulate_drift)

@app.get("/models")
def models():
    rows = [{"name": name, **m} for name, m in state["comparison"].items()]
    return {"test_days": TEST_DAYS, "served": SERVED, "models": rows}


@app.post("/reload")
def reload():
    if not is_reload_enabled():
        raise HTTPException(
            status_code=403,
            detail=(
                "Endpoint POST /reload dinonaktifkan secara default (ENABLE_MODEL_RELOAD=false). "
                "Untuk penggunaan lokal, set ENABLE_MODEL_RELOAD=true."
            ),
        )
    load()
    return {"status": "reloaded"}