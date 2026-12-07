"""Versioned runtime dataset store, atomic promotion, lock, and forecast ledger.

Separates persistent runtime snapshots from the image's built-in CSV and keeps
operational issued forecasts strictly separate from offline archive backtests
and retrospective evaluations.
"""

from __future__ import annotations

import ctypes
import json
import os
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator

import joblib
import pandas as pd

from src.core import (
    DATA_PATH,
    MODEL_PATH,
    ROOT,
    clean,
    ispu,
    predict_one,
    validate,
)
from src.fetch_openmeteo import (
    API_URL,
    DOMAIN,
    LATITUDE,
    LONGITUDE,
    TIMEZONE,
    VARIABLES,
    WIB_OFFSET,
    build_request_url,
    current_wib_datetime,
    default_end_date,
    fetch_with_retry,
    iter_month_ranges,
    merge_candidate_dataset,
    sha256_file,
    validate_and_aggregate_hourly,
    validate_requested_range,
)

DEFAULT_RUNTIME_DIR = ROOT / "data/runtime"
SERVED_MODEL_NAME = "LightGBM + Optuna"
# Daily operational forecast window: issued between 00:00 and 05:59 WIB for today D using D-1 full-day data.
FORECAST_ISSUE_CUTOFF_HOUR_WIB = 6


class RuntimeLockError(RuntimeError):
    """Raised when an update lock is held by another active process."""


def get_runtime_dir(runtime_dir: Path | None = None) -> Path:
    if runtime_dir is not None:
        return Path(runtime_dir)
    env_dir = os.getenv("JAKARTA_RUNTIME_DIR", "").strip()
    return Path(env_dir) if env_dir else DEFAULT_RUNTIME_DIR


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2))


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def is_pid_alive(pid: int) -> bool:
    """Check whether a process ID is currently alive on Windows or POSIX."""
    if pid <= 0:
        return False
    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            # ERROR_ACCESS_DENIED (5) means process exists; invalid parameter means dead/non-existent.
            return ctypes.GetLastError() == 5
        try:
            exit_code = ctypes.c_ulong()
            ok = k32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return bool(ok and exit_code.value == 259)  # STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    else:
        return True


def _try_recover_stale_lock(
    lock_path: Path,
    pid_alive_fn: Callable[[int], bool],
) -> bool:
    """Remove lock ONLY if metadata confirms the owning PID is dead."""
    try:
        raw = lock_path.read_text(encoding="utf-8", errors="replace").strip()
        meta = json.loads(raw) if raw else {}
    except Exception:
        return False

    pid = meta.get("pid")
    if not isinstance(pid, int):
        return False
    if pid == os.getpid():
        return False
    if pid_alive_fn(pid):
        return False

    try:
        lock_path.unlink()
        return True
    except FileNotFoundError:
        return True


@contextmanager
def acquire_update_lock(
    runtime_dir: Path,
    pid_alive_fn: Callable[[int], bool] | None = None,
) -> Iterator[Path]:
    """Exclusive cross-process lock using atomic O_CREAT | O_EXCL with safe dead-PID recovery."""
    runtime_dir.mkdir(parents=True, exist_ok=True)
    lock_path = runtime_dir / "update.lock"
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    check_alive = pid_alive_fn or is_pid_alive

    try:
        fd = os.open(str(lock_path), flags)
    except FileExistsError as exc:
        if _try_recover_stale_lock(lock_path, check_alive):
            try:
                fd = os.open(str(lock_path), flags)
            except FileExistsError as exc2:
                existing = lock_path.read_text(encoding="utf-8", errors="replace").strip()
                raise RuntimeLockError(
                    f"Update lock already exists at {lock_path} ({existing})"
                ) from exc2
        else:
            existing = lock_path.read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeLockError(
                f"Update lock already exists at {lock_path} ({existing})"
            ) from exc

    try:
        meta = json.dumps(
            {
                "pid": os.getpid(),
                "acquired_at_wib": current_wib_datetime().isoformat(),
            }
        )
        os.write(fd, meta.encode("utf-8"))
        os.close(fd)
        yield lock_path
    finally:
        if lock_path.exists():
            lock_path.unlink()


def _snapshot_paths(runtime_dir: Path, version_id: str) -> tuple[Path, Path, Path, Path]:
    snap_dir = runtime_dir / "snapshots" / version_id
    return (
        snap_dir,
        snap_dir / "air_quality_historical.csv",
        snap_dir / "air_quality_clean.csv",
        snap_dir / "manifest.json",
    )


def get_current_pointer(runtime_dir: Path | None = None) -> dict | None:
    rdir = get_runtime_dir(runtime_dir)
    return _read_json(rdir / "current.json", default=None)


def get_runtime_status(runtime_dir: Path | None = None) -> dict | None:
    rdir = get_runtime_dir(runtime_dir)
    return _read_json(rdir / "status.json", default=None)


def _record_status(
    runtime_dir: Path,
    status: str,
    active_version: str | None,
    detail: str | None = None,
    now_wib: datetime | None = None,
) -> dict:
    payload = {
        "last_update_attempt_at": current_wib_datetime(now_wib).isoformat(),
        "last_update_status": status,
        "active_version": active_version,
        "detail": detail,
    }
    _atomic_write_json(runtime_dir / "status.json", payload)
    return payload


def _make_version_id(max_date_str: str, csv_sha256: str, now_wib: datetime | None = None) -> str:
    ts = current_wib_datetime(now_wib).strftime("%Y%m%dT%H%M%S")
    return f"v_{max_date_str.replace('-', '')}_{ts}_{csv_sha256[:8]}"


def _promote_dataframe_as_snapshot(
    runtime_dir: Path,
    raw_df: pd.DataFrame,
    source_meta: dict,
    previous_version: str | None = None,
    now_wib: datetime | None = None,
) -> dict:
    """Validate candidate dataframe fully before creating and atomically promoting snapshot."""
    sorted_df = raw_df.copy()
    sorted_df["date"] = pd.to_datetime(sorted_df["date"]).dt.strftime("%Y-%m-%d")
    sorted_df = sorted_df.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    parse_df = sorted_df.copy()
    parse_df["date"] = pd.to_datetime(parse_df["date"])
    cleaned_df = clean(parse_df)
    validate(cleaned_df)

    csv_text = sorted_df.to_csv(index=False)
    clean_text = cleaned_df.to_csv(index=False)

    max_date_str = str(sorted_df["date"].max())
    min_date_str = str(sorted_df["date"].min())

    staging_dir = runtime_dir / "snapshots" / f".staging_{os.getpid()}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    staging_raw = staging_dir / "air_quality_historical.csv"
    staging_clean = staging_dir / "air_quality_clean.csv"
    staging_raw.write_text(csv_text, encoding="utf-8")
    staging_clean.write_text(clean_text, encoding="utf-8")

    csv_sha = sha256_file(staging_raw)
    clean_sha = sha256_file(staging_clean)

    current = get_current_pointer(runtime_dir)
    if current and current.get("csv_sha256") == csv_sha:
        staging_raw.unlink(missing_ok=True)
        staging_clean.unlink(missing_ok=True)
        staging_dir.rmdir()
        return {
            "promoted": False,
            "reason": "identical_csv_sha256",
            "version_id": current["version_id"],
            "pointer": current,
        }

    version_id = _make_version_id(max_date_str, csv_sha, now_wib=now_wib)
    snap_dir, snap_raw, snap_clean, snap_manifest = _snapshot_paths(runtime_dir, version_id)
    snap_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging_dir, snap_dir)

    created_at = current_wib_datetime(now_wib).isoformat()
    model_sha = sha256_file(MODEL_PATH)
    manifest = {
        "version_id": version_id,
        "created_at_wib": created_at,
        "previous_version": previous_version,
        "source": source_meta,
        "date_from": min_date_str,
        "date_until": max_date_str,
        "clean_date_from": cleaned_df["date"].min().strftime("%Y-%m-%d"),
        "clean_date_until": cleaned_df["date"].max().strftime("%Y-%m-%d"),
        "raw_rows": int(len(sorted_df)),
        "clean_rows": int(len(cleaned_df)),
        "csv_sha256": csv_sha,
        "clean_csv_sha256": clean_sha,
        "model_sha256": model_sha,
    }
    _atomic_write_json(snap_manifest, manifest)

    pointer = {
        "version_id": version_id,
        "previous_version": previous_version,
        "updated_at": created_at,
        "data_from": manifest["clean_date_from"],
        "data_until": manifest["clean_date_until"],
        "csv_path": str(snap_raw.relative_to(runtime_dir)),
        "clean_csv_path": str(snap_clean.relative_to(runtime_dir)),
        "manifest_path": str(snap_manifest.relative_to(runtime_dir)),
        "csv_sha256": csv_sha,
    }
    _atomic_write_json(runtime_dir / "current.json", pointer)
    return {
        "promoted": True,
        "version_id": version_id,
        "pointer": pointer,
        "manifest": manifest,
    }


def bootstrap_runtime_store(
    seed_csv: Path = DATA_PATH,
    runtime_dir: Path | None = None,
    now_wib: datetime | None = None,
    pid_alive_fn: Callable[[int], bool] | None = None,
) -> dict:
    """Create initial snapshot from seed CSV without issuing any operational forecast."""
    rdir = get_runtime_dir(runtime_dir)
    current = get_current_pointer(rdir)
    if current is not None:
        return {"bootstrapped": False, "pointer": current}

    with acquire_update_lock(rdir, pid_alive_fn=pid_alive_fn):
        current = get_current_pointer(rdir)
        if current is not None:
            return {"bootstrapped": False, "pointer": current}

        seed_df = pd.read_csv(seed_csv)
        res = _promote_dataframe_as_snapshot(
            rdir,
            seed_df,
            source_meta={
                "kind": "bootstrap",
                "seed_path": str(seed_csv),
                "note": "Initial runtime snapshot seeded from existing validated CSV (no forecast issued).",
            },
            previous_version=None,
            now_wib=now_wib,
        )
        _record_status(
            rdir,
            status="bootstrapped",
            active_version=res["version_id"],
            detail=f"Seeded from {seed_csv}",
            now_wib=now_wib,
        )
        return {"bootstrapped": True, **res}


def rollback_snapshot(
    target_version: str | None = None,
    runtime_dir: Path | None = None,
    now_wib: datetime | None = None,
    pid_alive_fn: Callable[[int], bool] | None = None,
) -> dict:
    """Atomically roll back current.json to the previous (or specified) valid snapshot."""
    rdir = get_runtime_dir(runtime_dir)
    with acquire_update_lock(rdir, pid_alive_fn=pid_alive_fn):
        current = get_current_pointer(rdir)
        if current is None:
            raise FileNotFoundError(f"No current.json found in {rdir}")

        chosen = target_version or current.get("previous_version")
        if not chosen:
            raise ValueError("No previous_version available to roll back to.")

        _, snap_raw, snap_clean, snap_manifest = _snapshot_paths(rdir, chosen)
        if not snap_raw.exists() or not snap_manifest.exists():
            raise FileNotFoundError(f"Target rollback snapshot '{chosen}' is incomplete or missing.")

        manifest = json.loads(snap_manifest.read_text(encoding="utf-8"))
        actual_sha = sha256_file(snap_raw)
        if actual_sha != manifest["csv_sha256"]:
            raise ValueError(
                f"Snapshot '{chosen}' checksum mismatch: {actual_sha} != {manifest['csv_sha256']}"
            )

        cleaned_df = clean(pd.read_csv(snap_raw, parse_dates=["date"]))
        validate(cleaned_df)

        now_iso = current_wib_datetime(now_wib).isoformat()
        new_pointer = {
            "version_id": chosen,
            "previous_version": current["version_id"],
            "updated_at": now_iso,
            "data_from": manifest["clean_date_from"],
            "data_until": manifest["clean_date_until"],
            "csv_path": str(snap_raw.relative_to(rdir)),
            "clean_csv_path": str(snap_clean.relative_to(rdir)),
            "manifest_path": str(snap_manifest.relative_to(rdir)),
            "csv_sha256": actual_sha,
        }
        _atomic_write_json(rdir / "current.json", new_pointer)
        _record_status(
            rdir,
            status="rolled_back",
            active_version=chosen,
            detail=f"Rolled back from {current['version_id']} to {chosen}",
            now_wib=now_wib,
        )
        return {
            "rolled_back_from": current["version_id"],
            "active_version": chosen,
            "pointer": new_pointer,
        }


# ---------- Operational Forecast Ledger ----------

def _ledger_path(runtime_dir: Path) -> Path:
    return runtime_dir / "forecasts" / "forecast_ledger.json"


def load_forecast_ledger(runtime_dir: Path | None = None) -> list[dict]:
    rdir = get_runtime_dir(runtime_dir)
    return _read_json(_ledger_path(rdir), default=[])


def classify_forecast_issuance(
    reference_date: str | date,
    target_date: str | date,
    issued_at_wib: datetime,
    cutoff_hour: int = FORECAST_ISSUE_CUTOFF_HOUR_WIB,
) -> tuple[str, bool, str]:
    """Classify a forecast as operational_live, late_after_cutoff, or retrospective.

    Operational live issuance requires:
    - reference_date == issued_date_wib - 1 day (complete D-1 daily input)
    - target_date == issued_date_wib (target D)
    - issued_at_wib.hour < cutoff_hour (default 06:00 WIB)
    """
    ref_d = date.fromisoformat(str(reference_date))
    tgt_d = date.fromisoformat(str(target_date))
    issued_local = current_wib_datetime(issued_at_wib)
    today_wib = issued_local.date()

    if tgt_d < today_wib:
        return (
            "retrospective",
            False,
            f"target_date {tgt_d} is earlier than issued date {today_wib} (stale/retrospective).",
        )
    if tgt_d > today_wib or ref_d != today_wib - timedelta(days=1):
        return (
            "retrospective",
            False,
            f"reference_date {ref_d} -> target_date {tgt_d} does not match D-1 -> D for {today_wib}.",
        )
    if issued_local.hour >= cutoff_hour:
        return (
            "late_after_cutoff",
            False,
            f"issued at {issued_local:%H:%M} WIB (>= cutoff {cutoff_hour:02d}:00 WIB); excluded from operational metrics.",
        )
    return (
        "operational_live",
        True,
        f"issued within daily window (< {cutoff_hour:02d}:00 WIB) for D={tgt_d} using D-1={ref_d}.",
    )


def migrate_forecast_ledger(
    runtime_dir: Path | None = None,
    cutoff_hour: int = FORECAST_ISSUE_CUTOFF_HOUR_WIB,
    now_wib: datetime | None = None,
) -> dict:
    """Non-destructively tag legacy ledger entries missing forecast_kind/operational flags."""
    rdir = get_runtime_dir(runtime_dir)
    ledger = load_forecast_ledger(rdir)
    if not ledger:
        return {"migrated_count": 0, "total_entries": 0}

    migrated = 0
    now_iso = current_wib_datetime(now_wib).isoformat()
    for entry in ledger:
        if "forecast_kind" in entry and "counts_for_operational_metrics" in entry:
            continue
        issued_dt = datetime.fromisoformat(entry["issued_at"])
        kind, counts_op, reason = classify_forecast_issuance(
            entry["reference_date"],
            entry["target_date"],
            issued_dt,
            cutoff_hour=cutoff_hour,
        )
        entry["forecast_kind"] = kind
        entry["counts_for_operational_metrics"] = counts_op
        entry["classification_reason"] = reason
        entry["migrated_at_wib"] = now_iso
        entry.setdefault("evaluation_revisions", [])
        migrated += 1

    if migrated > 0:
        _atomic_write_json(_ledger_path(rdir), ledger)
    return {"migrated_count": migrated, "total_entries": len(ledger)}


def record_operational_forecast(
    cleaned_df: pd.DataFrame,
    model: Any,
    data_version: str,
    data_sha256: str,
    model_sha256: str,
    runtime_dir: Path | None = None,
    reference_date: str | None = None,
    allow_revision: bool = False,
    allow_non_live: bool = False,
    cutoff_hour: int = FORECAST_ISSUE_CUTOFF_HOUR_WIB,
    now_wib: datetime | None = None,
) -> dict:
    """Record an operational forecast for (D-1 -> D) without overwriting revision 1.

    By default (allow_non_live=False), late or retrospective forecasts are NOT recorded
    as operational entries so they can never contaminate live metrics.
    """
    rdir = get_runtime_dir(runtime_dir)
    issued_dt = current_wib_datetime(now_wib)
    pred = predict_one(cleaned_df, model, date=reference_date)
    ref_date = pred["date"]
    tgt_date = pred["target_date"]

    forecast_kind, counts_op, kind_reason = classify_forecast_issuance(
        ref_date, tgt_date, issued_dt, cutoff_hour=cutoff_hour
    )
    if forecast_kind != "operational_live" and not allow_non_live:
        return {
            "recorded": False,
            "reason": f"not_eligible:{forecast_kind}",
            "forecast_kind": forecast_kind,
            "detail": kind_reason,
            "reference_date": ref_date,
            "target_date": tgt_date,
        }

    ledger = load_forecast_ledger(rdir)
    existing = [
        r for r in ledger if r["reference_date"] == ref_date and r["target_date"] == tgt_date
    ]
    if existing and not allow_revision:
        return {"recorded": False, "reason": "already_issued", "entry": existing[0]}

    if existing and allow_revision:
        latest = max(existing, key=lambda r: r["revision"])
        if (
            latest["predicted_pm25"] == pred["pm25"]
            and latest["data_version"] == data_version
            and latest["model_sha256"] == model_sha256
        ):
            return {"recorded": False, "reason": "identical_revision", "entry": latest}
        revision = latest["revision"] + 1
    else:
        revision = 1

    entry = {
        "forecast_id": f"{ref_date}->{tgt_date}#r{revision}",
        "revision": revision,
        "forecast_kind": forecast_kind,
        "counts_for_operational_metrics": counts_op,
        "classification_reason": kind_reason,
        "issued_at": issued_dt.isoformat(),
        "cutoff_hour_wib": cutoff_hour,
        "reference_date": ref_date,
        "target_date": tgt_date,
        "today_pm25": pred["today_pm25"],
        "predicted_pm25": pred["pm25"],
        "category": pred["category"],
        "color": pred["color"],
        "advice": pred["advice"],
        "model_version": SERVED_MODEL_NAME,
        "model_sha256": model_sha256,
        "data_version": data_version,
        "data_sha256": data_sha256,
        "source_nature": (
            "Operational forecast using CAMS Global atmospheric model daily mean up to D-1; "
            "target is D (not ground sensor observation)."
        ),
        "evaluation": None,
        "evaluation_revisions": [],
    }
    ledger.append(entry)
    _atomic_write_json(_ledger_path(rdir), ledger)
    return {"recorded": True, "reason": "issued", "entry": entry}


def _build_eval_payload(
    entry: dict,
    actual_val: float,
    data_version: str,
    data_sha256: str,
    evaluated_at: str,
    note: str | None = None,
) -> dict:
    actual_cat = ispu(actual_val)["category"]
    payload = {
        "actual_pm25": round(actual_val, 3),
        "actual_category": actual_cat,
        "actual_source_version": data_version,
        "actual_data_sha256": data_sha256,
        "actual_source_nature": "CAMS Global atmospheric model archive (Open-Meteo)",
        "evaluated_at": evaluated_at,
        "abs_error": round(abs(entry["predicted_pm25"] - actual_val), 3),
        "signed_error": round(entry["predicted_pm25"] - actual_val, 3),
        "category_match": bool(entry["category"] == actual_cat),
    }
    if note is not None:
        payload["note"] = note
    return payload


def reconcile_forecast_ledger(
    cleaned_df: pd.DataFrame,
    data_version: str,
    data_sha256: str,
    runtime_dir: Path | None = None,
    now_wib: datetime | None = None,
) -> dict:
    """Attach initial evaluation once target_date arrives and log any later archive revisions."""
    rdir = get_runtime_dir(runtime_dir)
    ledger = load_forecast_ledger(rdir)
    if not ledger:
        return {
            "updated_count": 0,
            "revision_events_count": 0,
            "evaluated_count": 0,
            "pending_count": 0,
        }

    pm25_by_date = {
        d.strftime("%Y-%m-%d"): float(v)
        for d, v in zip(cleaned_df["date"], cleaned_df["pm2_5"])
    }
    updated = 0
    revision_events = 0
    now_iso = current_wib_datetime(now_wib).isoformat()

    for entry in ledger:
        tgt = entry["target_date"]
        if tgt not in pm25_by_date:
            continue
        actual_val = pm25_by_date[tgt]
        entry.setdefault("evaluation_revisions", [])

        if entry.get("evaluation") is None:
            entry["evaluation"] = _build_eval_payload(
                entry, actual_val, data_version, data_sha256, now_iso
            )
            updated += 1
            continue

        # Initial evaluation already exists: do NOT overwrite it silently.
        # Record a separate archive revision if the comparison value changed in a newer snapshot.
        latest_eval = (
            entry["evaluation_revisions"][-1]
            if entry["evaluation_revisions"]
            else entry["evaluation"]
        )
        if (
            abs(round(actual_val, 3) - latest_eval["actual_pm25"]) > 1e-6
            and (
                latest_eval["actual_source_version"] != data_version
                or latest_eval["actual_data_sha256"] != data_sha256
            )
        ):
            entry["evaluation_revisions"].append(
                _build_eval_payload(
                    entry,
                    actual_val,
                    data_version,
                    data_sha256,
                    now_iso,
                    note="archive_revision_detected",
                )
            )
            revision_events += 1

    if updated > 0 or revision_events > 0:
        _atomic_write_json(_ledger_path(rdir), ledger)

    op_entries = [e for e in ledger if e.get("counts_for_operational_metrics", True) and e.get("forecast_kind", "operational_live") == "operational_live"]
    evaluated_count = sum(1 for e in op_entries if e.get("evaluation") is not None)
    pending_count = len(op_entries) - evaluated_count
    return {
        "updated_count": updated,
        "revision_events_count": revision_events,
        "evaluated_count": evaluated_count,
        "pending_count": pending_count,
    }


def summarize_forecast_ledger(runtime_dir: Path | None = None) -> dict:
    ledger = load_forecast_ledger(runtime_dir)
    op_entries = [
        e
        for e in ledger
        if e.get("counts_for_operational_metrics", False)
        and e.get("forecast_kind") == "operational_live"
    ]
    non_op_entries = [e for e in ledger if e not in op_entries]

    evaluated = [e for e in op_entries if e.get("evaluation") is not None]
    mean_abs_err = (
        round(sum(e["evaluation"]["abs_error"] for e in evaluated) / len(evaluated), 3)
        if evaluated
        else None
    )
    latest_op = op_entries[-1] if op_entries else None
    latest_summary = (
        {
            "forecast_id": latest_op["forecast_id"],
            "forecast_kind": latest_op["forecast_kind"],
            "issued_at": latest_op["issued_at"],
            "reference_date": latest_op["reference_date"],
            "target_date": latest_op["target_date"],
            "predicted_pm25": latest_op["predicted_pm25"],
            "data_version": latest_op["data_version"],
            "model_sha256": latest_op["model_sha256"],
            "evaluation": latest_op["evaluation"],
            "evaluation_revisions_count": len(latest_op.get("evaluation_revisions", [])),
        }
        if latest_op
        else None
    )
    return {
        "total_issued": len(op_entries),
        "operational_issued_count": len(op_entries),
        "evaluated_count": len(evaluated),
        "operational_evaluated_count": len(evaluated),
        "pending_count": len(op_entries) - len(evaluated),
        "operational_pending_count": len(op_entries) - len(evaluated),
        "mean_abs_error": mean_abs_err,
        "operational_mean_abs_error": mean_abs_err,
        "operational_evaluation_status": "tersedia" if evaluated else "belum tersedia",
        "non_operational_entries_count": len(non_op_entries),
        "total_ledger_entries": len(ledger),
        "latest_issued": latest_summary,
    }


# ---------- Daily Idempotent Update ----------

def run_daily_update(
    runtime_dir: Path | None = None,
    seed_csv: Path = DATA_PATH,
    end_date_override: date | None = None,
    now_wib: datetime | None = None,
    timeout: float = 20.0,
    max_retries: int = 3,
    pause_seconds: float = 0.5,
    transport: Callable[[str, float], tuple[int, dict[str, str], bytes]] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    allow_forecast_revision: bool = False,
    forecast_cutoff_hour: int = FORECAST_ISSUE_CUTOFF_HOUR_WIB,
    pid_alive_fn: Callable[[int], bool] | None = None,
    post_promote_hook: Callable[[dict], None] | None = None,
) -> dict:
    """Idempotent daily runtime update with lock, atomic snapshot promotion, and ledger."""
    rdir = get_runtime_dir(runtime_dir)
    bootstrap_runtime_store(
        seed_csv=seed_csv, runtime_dir=rdir, now_wib=now_wib, pid_alive_fn=pid_alive_fn
    )

    with acquire_update_lock(rdir, pid_alive_fn=pid_alive_fn):
        pointer = get_current_pointer(rdir)
        assert pointer is not None
        active_version = pointer["version_id"]
        active_csv_path = rdir / pointer["csv_path"]
        active_df = pd.read_csv(active_csv_path)
        active_max_date = date.fromisoformat(str(active_df["date"].max()))

        target_end = end_date_override or default_end_date(now_wib)
        today_wib = current_wib_datetime(now_wib).date()
        if target_end >= today_wib:
            _record_status(
                rdir,
                status="failed_kept_active",
                active_version=active_version,
                detail=f"Requested end_date {target_end} is not before today WIB {today_wib}",
                now_wib=now_wib,
            )
            raise ValueError(
                f"end_date ({target_end}) must be strictly before today WIB ({today_wib})"
            )

        if active_max_date >= target_end:
            cleaned_active = clean(pd.read_csv(active_csv_path, parse_dates=["date"]))
            validate(cleaned_active)
            model = joblib.load(MODEL_PATH)
            model_sha = sha256_file(MODEL_PATH)
            reconcile_info = reconcile_forecast_ledger(
                cleaned_active,
                data_version=active_version,
                data_sha256=pointer["csv_sha256"],
                runtime_dir=rdir,
                now_wib=now_wib,
            )
            forecast_info = record_operational_forecast(
                cleaned_active,
                model=model,
                data_version=active_version,
                data_sha256=pointer["csv_sha256"],
                model_sha256=model_sha,
                runtime_dir=rdir,
                allow_revision=allow_forecast_revision,
                cutoff_hour=forecast_cutoff_hour,
                now_wib=now_wib,
            )
            _record_status(
                rdir,
                status="no_new_data",
                active_version=active_version,
                detail=f"Dataset already complete up to {active_max_date} (target_end={target_end}).",
                now_wib=now_wib,
            )
            return {
                "status": "no_new_data",
                "active_version": active_version,
                "data_until": active_max_date.isoformat(),
                "reconcile": reconcile_info,
                "forecast": forecast_info,
            }

        fetch_start = active_max_date + timedelta(days=1)
        validate_requested_range(fetch_start, target_end, now_wib=now_wib)

        fetch_kwargs: dict[str, Any] = {"timeout": timeout, "max_retries": max_retries}
        if transport is not None:
            fetch_kwargs["transport"] = transport
        if sleep_fn is not None:
            fetch_kwargs["sleep_fn"] = sleep_fn

        try:
            chunks = iter_month_ranges(fetch_start, target_end)
            frames: list[pd.DataFrame] = []
            raw_dir = rdir / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            for idx, (c_start, c_end) in enumerate(chunks):
                url = build_request_url(c_start, c_end)
                payload, _ = fetch_with_retry(url, **fetch_kwargs)
                daily_df, _ = validate_and_aggregate_hourly(
                    payload, expected_start=c_start, expected_end=c_end, now_wib=now_wib
                )
                raw_out = raw_dir / f"cams_{c_start.isoformat()}_{c_end.isoformat()}.json"
                _atomic_write_json(raw_out, payload)
                frames.append(daily_df)
                if pause_seconds > 0 and idx < len(chunks) - 1:
                    (sleep_fn or __import__("time").sleep)(pause_seconds)

            new_daily = (
                pd.concat(frames, ignore_index=True)
                .sort_values("date")
                .reset_index(drop=True)
            )
            merged_df, merge_info = merge_candidate_dataset(
                active_df, new_daily, historical_cutoff=active_max_date.isoformat()
            )
            promo = _promote_dataframe_as_snapshot(
                rdir,
                merged_df,
                source_meta={
                    "kind": "openmeteo_daily_update",
                    "endpoint": API_URL,
                    "domain": DOMAIN,
                    "latitude": LATITUDE,
                    "longitude": LONGITUDE,
                    "timezone": TIMEZONE,
                    "variables": VARIABLES,
                    "fetch_start": fetch_start.isoformat(),
                    "fetch_end": target_end.isoformat(),
                    "merge_info": merge_info,
                },
                previous_version=active_version,
                now_wib=now_wib,
            )
        except Exception as exc:
            _record_status(
                rdir,
                status="failed_kept_active",
                active_version=active_version,
                detail=str(exc),
                now_wib=now_wib,
            )
            raise

        if post_promote_hook is not None:
            post_promote_hook(promo)

        new_pointer = promo["pointer"]
        new_version = promo["version_id"]
        new_csv_path = rdir / new_pointer["csv_path"]
        cleaned_new = clean(pd.read_csv(new_csv_path, parse_dates=["date"]))
        validate(cleaned_new)

        model = joblib.load(MODEL_PATH)
        model_sha = sha256_file(MODEL_PATH)
        reconcile_info = reconcile_forecast_ledger(
            cleaned_new,
            data_version=new_version,
            data_sha256=new_pointer["csv_sha256"],
            runtime_dir=rdir,
            now_wib=now_wib,
        )
        forecast_info = record_operational_forecast(
            cleaned_new,
            model=model,
            data_version=new_version,
            data_sha256=new_pointer["csv_sha256"],
            model_sha256=model_sha,
            runtime_dir=rdir,
            allow_revision=allow_forecast_revision,
            cutoff_hour=forecast_cutoff_hour,
            now_wib=now_wib,
        )
        status_name = "updated" if promo["promoted"] else "no_new_data"
        _record_status(
            rdir,
            status=status_name,
            active_version=new_version,
            detail=f"Updated {fetch_start.isoformat()}..{target_end.isoformat()} ({len(new_daily)} days).",
            now_wib=now_wib,
        )
        return {
            "status": status_name,
            "active_version": new_version,
            "previous_version": active_version,
            "data_until": target_end.isoformat(),
            "reconcile": reconcile_info,
            "forecast": forecast_info,
        }
