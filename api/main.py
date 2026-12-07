import hmac
import json
import os
import threading
from datetime import date as Date
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.core import (
    COMPARISON_PATH,
    DATA_PATH,
    MODEL_PATH,
    TEST_DAYS,
    WIB_TZ,
    check_model,
    clean,
    predict_one,
    validate,
)
from src.fetch_openmeteo import sha256_file
from src.runtime_store import (
    get_current_pointer,
    get_runtime_dir,
    get_runtime_status,
    load_forecast_ledger,
    summarize_forecast_ledger,
)

SERVED = "LightGBM + Optuna"
app = FastAPI(title="JakartaAir Forecast API", version="1.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        o.strip()
        for o in os.getenv("FRONTEND_ORIGINS", "http://localhost:5173").split(",")
        if o.strip()
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_STATE_LOCK = threading.Lock()
state: dict = {}
_RELOAD_TRACKER: dict = {
    "last_reload_status": "startup_ok",
    "last_reload_at": None,
    "last_reload_error": None,
}


def _resolve_runtime_source(
    data_path: Path | None = None, runtime_dir: Path | None = None
) -> dict:
    """Resolve active CSV + snapshot metadata without mixing versions."""
    if data_path is not None:
        return {
            "csv_path": Path(data_path),
            "data_version": "explicit-path",
            "data_updated_at": None,
            "data_sha256": sha256_file(Path(data_path)),
            "runtime_dir": get_runtime_dir(runtime_dir),
        }

    explicit_env = os.getenv("JAKARTA_DATA_PATH", "").strip()
    if explicit_env:
        p = Path(explicit_env)
        return {
            "csv_path": p,
            "data_version": "explicit-env-path",
            "data_updated_at": None,
            "data_sha256": sha256_file(p),
            "runtime_dir": get_runtime_dir(runtime_dir),
        }

    rdir = get_runtime_dir(runtime_dir)
    pointer = get_current_pointer(rdir)
    if pointer is not None:
        csv_path = rdir / pointer["csv_path"]
        manifest_path = rdir / pointer["manifest_path"]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_sha = sha256_file(csv_path)
        if actual_sha != manifest["csv_sha256"]:
            raise ValueError(
                f"Snapshot {pointer['version_id']} checksum mismatch: {actual_sha} != {manifest['csv_sha256']}"
            )
        return {
            "csv_path": csv_path,
            "data_version": pointer["version_id"],
            "data_updated_at": manifest.get("created_at_wib"),
            "data_sha256": actual_sha,
            "runtime_dir": rdir,
        }

    return {
        "csv_path": DATA_PATH,
        "data_version": "builtin-image-csv",
        "data_updated_at": None,
        "data_sha256": sha256_file(DATA_PATH),
        "runtime_dir": rdir,
    }


def load(data_path: Path | None = None, runtime_dir: Path | None = None) -> dict:
    """Load data, model, and metadata atomically; keep previous state if anything fails."""
    resolved = _resolve_runtime_source(data_path=data_path, runtime_dir=runtime_dir)
    data = clean(pd.read_csv(resolved["csv_path"], parse_dates=["date"]))
    validate(data)
    comparison = json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))
    model = joblib.load(MODEL_PATH)
    model_sha = sha256_file(MODEL_PATH)

    now_iso = datetime.now(WIB_TZ).isoformat()
    new_state = {
        "data": data,
        "model": model,
        "comparison": comparison,
        "test_mae": comparison[SERVED]["mae"],
        "data_version": resolved["data_version"],
        "data_updated_at": resolved["data_updated_at"],
        "data_sha256": resolved["data_sha256"],
        "model_sha256": model_sha,
        "runtime_dir": resolved["runtime_dir"],
        "runtime_dir_explicit": runtime_dir is not None,
        "loaded_at": now_iso,
    }
    with _STATE_LOCK:
        state.clear()
        state.update(new_state)
        _RELOAD_TRACKER["last_reload_status"] = "ok"
        _RELOAD_TRACKER["last_reload_at"] = now_iso
        _RELOAD_TRACKER["last_reload_error"] = None
    return new_state


def _get_snapshot() -> dict:
    with _STATE_LOCK:
        return dict(state)


def _get_reload_tracker() -> dict:
    with _STATE_LOCK:
        return dict(_RELOAD_TRACKER)


def _runtime_metadata(snap: dict) -> dict:
    rdir = snap.get("runtime_dir") if snap.get("runtime_dir_explicit") else get_runtime_dir()
    status_info = get_runtime_status(rdir)
    disk_pointer = get_current_pointer(rdir)
    ledger_summary = summarize_forecast_ledger(rdir)
    latest_issued = ledger_summary.get("latest_issued")
    reload_info = _get_reload_tracker()

    api_ver = snap.get("data_version")
    api_until = snap["data"]["date"].max().strftime("%Y-%m-%d")
    disk_ver = disk_pointer.get("version_id") if disk_pointer else None
    disk_until = disk_pointer.get("data_until") if disk_pointer else None
    in_sync = (api_ver == disk_ver) if disk_pointer is not None else (api_ver in {"builtin-image-csv", "explicit-path", "explicit-env-path"})

    return {
        "data_version": api_ver,
        "api_served_data_version": api_ver,
        "api_served_data_until": api_until,
        "disk_active_data_version": disk_ver,
        "disk_active_data_until": disk_until,
        "api_disk_in_sync": bool(in_sync),
        "data_updated_at": snap.get("data_updated_at"),
        "data_sha256": snap.get("data_sha256"),
        "model_version": f"{SERVED} ({snap.get('model_sha256', '')[:12]})",
        "model_sha256": snap.get("model_sha256"),
        "last_update_status": (
            status_info.get("last_update_status") if status_info else "builtin"
        ),
        "last_update_attempt_at": (
            status_info.get("last_update_attempt_at") if status_info else None
        ),
        "last_reload_status": reload_info["last_reload_status"],
        "last_reload_at": reload_info["last_reload_at"],
        "last_reload_error": reload_info["last_reload_error"],
        "prediction_issued_at": (
            latest_issued.get("issued_at") if latest_issued else None
        ),
        "public_reload_mode": os.getenv("PUBLIC_RELOAD_MODE", "demo").strip().lower(),
    }


load()


@app.get("/health")
def health():
    snap = _get_snapshot()
    d = snap["data"]["date"]
    meta = _runtime_metadata(snap)
    return {
        "status": "ok",
        "data_from": f"{d.min():%Y-%m-%d}",
        "data_until": f"{d.max():%Y-%m-%d}",
        "model": SERVED,
        "test_mae": snap["test_mae"],
        "checked_at_timestamp": datetime.now(WIB_TZ).isoformat(),
        **meta,
    }


@app.get("/predict")
def predict(date: Date | None = None):
    snap = _get_snapshot()
    try:
        res = predict_one(snap["data"], snap["model"], date)
    except ValueError as e:
        raise HTTPException(400, str(e))

    ledger = load_forecast_ledger(snap.get("runtime_dir"))
    matched = [
        e
        for e in ledger
        if e["reference_date"] == res["date"] and e["target_date"] == res["target_date"]
    ]
    latest_match = max(matched, key=lambda e: e["revision"]) if matched else None
    return {
        **res,
        "data_version": snap.get("data_version"),
        "model_sha256": snap.get("model_sha256"),
        "source_nature": "CAMS Global atmospheric model output (not ground sensor).",
        "prediction_issued_at": latest_match["issued_at"] if latest_match else None,
        "forecast_kind": latest_match.get("forecast_kind") if latest_match else "on_demand_query",
        "forecast_revision": latest_match["revision"] if latest_match else None,
    }


@app.get("/monitoring")
def monitoring(simulate_drift: bool = False):
    snap = _get_snapshot()
    res = check_model(snap["data"], snap["model"], snap["test_mae"], simulate_drift)
    meta = _runtime_metadata(snap)
    ledger_summary = summarize_forecast_ledger(snap.get("runtime_dir"))
    return {
        **res,
        "archive_recent_mae": res["recent_mae"],
        "archive_evaluation_note": (
            "recent_mae measures offline archive backtest on the last evaluation_pairs; "
            "live operational forecast MAE is reported separately in operational_forecasts."
        ),
        **meta,
        "operational_forecasts": ledger_summary,
    }


@app.get("/models")
def models():
    snap = _get_snapshot()
    rows = [{"name": name, **m} for name, m in snap["comparison"].items()]
    return {
        "test_days": TEST_DAYS,
        "served": SERVED,
        "model_sha256": snap.get("model_sha256"),
        "models": rows,
    }


def _verify_reload_token(x_reload_token: str | None, authorization: str | None) -> None:
    configured_token = os.getenv("RELOAD_TOKEN", "").strip()
    if not configured_token:
        raise HTTPException(
            status_code=403,
            detail="RELOAD_TOKEN is not configured; automated internal reload is disabled.",
        )
    bearer = ""
    if authorization and authorization.lower().startswith("bearer "):
        bearer = authorization[7:].strip()
    provided = (x_reload_token or bearer or "").strip()
    if not provided or not hmac.compare_digest(provided, configured_token):
        raise HTTPException(
            status_code=403,
            detail="Valid X-Reload-Token or Bearer token is required.",
        )


def _execute_reload() -> dict:
    try:
        new_state = load()
    except Exception as exc:
        with _STATE_LOCK:
            _RELOAD_TRACKER["last_reload_status"] = "failed"
            _RELOAD_TRACKER["last_reload_at"] = datetime.now(WIB_TZ).isoformat()
            _RELOAD_TRACKER["last_reload_error"] = str(exc)
        raise HTTPException(
            status_code=500,
            detail=f"Reload failed; previous valid state kept active: {exc}",
        )
    return {
        "status": "reloaded",
        "data_version": new_state["data_version"],
        "data_until": new_state["data"]["date"].max().strftime("%Y-%m-%d"),
    }


@app.post("/internal/reload")
def internal_reload(
    x_reload_token: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
):
    """Protected reload endpoint dedicated to automated VM/container operations."""
    _verify_reload_token(x_reload_token, authorization)
    return _execute_reload()


@app.post("/reload")
def reload(
    x_reload_token: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
):
    """Public/demo reload endpoint; mode controlled explicitly via PUBLIC_RELOAD_MODE."""
    mode = os.getenv("PUBLIC_RELOAD_MODE", "demo").strip().lower()
    if mode == "disabled":
        raise HTTPException(
            status_code=403,
            detail="Public POST /reload is disabled (PUBLIC_RELOAD_MODE=disabled). Use POST /internal/reload.",
        )
    if mode == "token":
        _verify_reload_token(x_reload_token, authorization)
    elif mode != "demo":
        raise HTTPException(
            status_code=403,
            detail=f"Unsupported PUBLIC_RELOAD_MODE={mode!r}; reload rejected.",
        )
    return _execute_reload()
