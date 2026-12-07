"""Stdlib-only production monitor for JakartaAir FastAPI service.

Performs read-only GET checks against /health, /predict, and /monitoring without
installing ML dependencies, without calling POST /reload, and without secrets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

WIB_TZ = timezone(timedelta(hours=7), name="Asia/Jakarta")
DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_TOTAL_SECONDS = 90.0
DEFAULT_TOLERANCE_CUTOFF_HOUR_WIB = 2
MAX_CONSISTENCY_RETRIES = 2
USER_AGENT = "JakartaAir-ProductionMonitor/1.0 (read-only)"


def is_real_number(val: Any) -> bool:
    """Return True only for finite int/float (explicitly rejecting bool and NaN/Inf)."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def parse_iso_date(val: Any, field_name: str) -> date:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Field '{field_name}' must be a non-empty YYYY-MM-DD string, got {val!r}")
    try:
        return date.fromisoformat(val.strip())
    except ValueError as exc:
        raise ValueError(f"Field '{field_name}' is not a valid ISO date: {val!r}") from exc


def parse_iso_datetime(val: Any) -> datetime | None:
    if not isinstance(val, str) or not val.strip():
        return None
    try:
        dt = datetime.fromisoformat(val.strip())
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=WIB_TZ)
    return dt.astimezone(WIB_TZ)


def format_wib_display(val: Any) -> str:
    if val is None:
        return "Belum tersedia"
    dt = parse_iso_datetime(val)
    if dt is None:
        return str(val)
    return dt.strftime("%Y-%m-%d %H:%M:%S WIB")


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, min(float(value.strip()), 30.0))
    except ValueError:
        return None


def _default_transport(url: str, timeout: float) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, headers, resp.read()
    except urllib.error.HTTPError as err:
        headers = {k.lower(): v for k, v in (err.headers.items() if err.headers else [])}
        body = err.read() if hasattr(err, "read") else b""
        return err.code, headers, body


def fetch_json_endpoint(
    base_url: str,
    path: str,
    timeout: float,
    max_retries: int,
    deadline_mono: float,
    transport: Callable[[str, float], tuple[int, dict[str, str], bytes]] = _default_transport,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> dict:
    url = f"{base_url.rstrip('/')}{path}"
    attempts = 0
    last_err: str | None = None
    t0 = monotonic_fn()

    while attempts <= max_retries:
        remaining = deadline_mono - monotonic_fn()
        if remaining <= 0:
            raise TimeoutError(f"Overall monitoring time budget exceeded before {path}")
        attempts += 1
        call_timeout = min(timeout, remaining)

        try:
            status, headers, body = transport(url, call_timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempts > max_retries:
                break
            delay = min(1.0 * (2 ** (attempts - 1)), max(0.0, deadline_mono - monotonic_fn()))
            if delay > 0:
                sleep_fn(delay)
            continue

        if status == 200:
            duration_ms = round((monotonic_fn() - t0) * 1000.0, 1)
            try:
                payload = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path} returned invalid JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"{path} JSON root must be an object, got {type(payload).__name__}")
            return {
                "path": path,
                "status_code": status,
                "attempts": attempts,
                "duration_ms": duration_ms,
                "payload": payload,
            }

        retryable = status == 429 or 500 <= status < 600
        snippet = body.decode("utf-8", errors="replace")[:200]
        last_err = f"HTTP {status}: {snippet}"
        if not retryable or attempts > max_retries:
            raise RuntimeError(f"{path} failed with {last_err}")

        lower_headers = {k.lower(): v for k, v in headers.items()}
        retry_after = _parse_retry_after(lower_headers.get("retry-after"))
        delay = retry_after if retry_after is not None else 1.0 * (2 ** (attempts - 1))
        remaining_after = deadline_mono - monotonic_fn()
        if remaining_after <= 0:
            raise TimeoutError(f"Overall monitoring time budget exceeded waiting to retry {path}")
        sleep_fn(min(delay, remaining_after))

    raise RuntimeError(f"{path} failed after {attempts} attempts: {last_err}")


def validate_payloads(health: dict, predict: dict, monitoring: dict) -> dict:
    """Validate required fields, numeric finiteness, and structural consistency."""
    # /health
    if health.get("status") != "ok":
        raise ValueError(f"/health status is not 'ok': {health.get('status')!r}")
    health_from = parse_iso_date(health.get("data_from"), "/health.data_from")
    health_until = parse_iso_date(health.get("data_until"), "/health.data_until")
    if health_from > health_until:
        raise ValueError(f"/health data_from ({health_from}) > data_until ({health_until})")
    if not isinstance(health.get("model"), str) or not health["model"].strip():
        raise ValueError("/health missing non-empty 'model'")
    if not is_real_number(health.get("test_mae")):
        raise ValueError(f"/health invalid 'test_mae': {health.get('test_mae')!r}")

    # /predict
    pred_ref = parse_iso_date(predict.get("date"), "/predict.date")
    pred_target = parse_iso_date(predict.get("target_date"), "/predict.target_date")
    if pred_target != pred_ref + timedelta(days=1):
        raise ValueError(
            f"/predict target_date ({pred_target}) must equal date + 1 day ({pred_ref + timedelta(days=1)})"
        )
    for num_key in ("today_pm25", "pm25"):
        if not is_real_number(predict.get(num_key)):
            raise ValueError(f"/predict invalid '{num_key}': {predict.get(num_key)!r}")
    if not isinstance(predict.get("category"), str) or not predict["category"].strip():
        raise ValueError("/predict missing non-empty 'category'")
    history = predict.get("history")
    if not isinstance(history, list) or len(history) == 0:
        raise ValueError("/predict 'history' must be a non-empty list")
    for idx, item in enumerate(history):
        if not isinstance(item, dict):
            raise ValueError(f"/predict history[{idx}] must be an object")
        parse_iso_date(item.get("date"), f"/predict.history[{idx}].date")
        if not is_real_number(item.get("pm25")):
            raise ValueError(f"/predict.history[{idx}].pm25 invalid: {item.get('pm25')!r}")
    if predict.get("actual") is not None:
        raise ValueError(
            f"/predict without date param returned non-null actual={predict.get('actual')!r}; "
            "expected latest unactualized forecast."
        )

    # /monitoring
    mon_until_raw = monitoring.get("data_until") or monitoring.get("checked_at")
    mon_until = parse_iso_date(mon_until_raw, "/monitoring.data_until")
    if not is_real_number(monitoring.get("window_days")) or int(monitoring["window_days"]) <= 0:
        raise ValueError(f"/monitoring invalid 'window_days': {monitoring.get('window_days')!r}")
    for num_key in ("recent_mae", "test_mae", "mae_ratio", "drift_share"):
        if not is_real_number(monitoring.get(num_key)):
            raise ValueError(f"/monitoring invalid '{num_key}': {monitoring.get(num_key)!r}")
    if not (0.0 <= float(monitoring["drift_share"]) <= 1.0):
        raise ValueError(f"/monitoring drift_share out of [0, 1]: {monitoring.get('drift_share')!r}")
    if not isinstance(monitoring.get("retrain_needed"), bool):
        raise ValueError(f"/monitoring 'retrain_needed' must be bool, got {monitoring.get('retrain_needed')!r}")
    if monitoring.get("simulated") is not False:
        raise ValueError(f"/monitoring 'simulated' must be False, got {monitoring.get('simulated')!r}")
    drift_list = monitoring.get("drift")
    if not isinstance(drift_list, list) or len(drift_list) == 0:
        raise ValueError("/monitoring 'drift' must be a non-empty list")
    for idx, d in enumerate(drift_list):
        if not isinstance(d, dict) or not isinstance(d.get("column"), str):
            raise ValueError(f"/monitoring drift[{idx}] invalid object")
        if not is_real_number(d.get("p_value")):
            raise ValueError(f"/monitoring drift[{idx}].p_value invalid: {d.get('p_value')!r}")
        if not isinstance(d.get("drifted"), bool):
            raise ValueError(f"/monitoring drift[{idx}].drifted must be bool")

    eval_pairs = monitoring.get("evaluation_pairs")
    if eval_pairs is not None and (not is_real_number(eval_pairs) or int(eval_pairs) <= 0):
        raise ValueError(f"/monitoring invalid 'evaluation_pairs': {eval_pairs!r}")

    op = monitoring.get("operational_forecasts")
    if op is not None:
        if not isinstance(op, dict):
            raise ValueError("/monitoring 'operational_forecasts' must be an object")
        ev_count_raw = op.get("operational_evaluated_count", op.get("evaluated_count"))
        if ev_count_raw is None or not is_real_number(ev_count_raw):
            raise ValueError(f"/monitoring operational_evaluated_count invalid: {ev_count_raw!r}")
        ev_count = int(ev_count_raw)
        op_mae = op.get("operational_mean_abs_error", op.get("mean_abs_error"))
        if ev_count == 0 and op_mae is not None:
            raise ValueError(
                f"/monitoring operational_evaluated_count=0 must have null MAE, got {op_mae!r}"
            )
        if ev_count > 0 and not is_real_number(op_mae):
            raise ValueError(
                f"/monitoring operational_evaluated_count={ev_count} has invalid MAE: {op_mae!r}"
            )

    if health_until != mon_until:
        raise ValueError(
            f"Dataset date mismatch between /health ({health_until}) and /monitoring ({mon_until})"
        )
    if pred_ref != health_until:
        raise ValueError(
            f"/predict reference date ({pred_ref}) does not match /health data_until ({health_until})"
        )

    return {
        "data_from": health_from.isoformat(),
        "data_until": health_until.isoformat(),
        "reference_date": pred_ref.isoformat(),
        "target_date": pred_target.isoformat(),
    }


def evaluate_freshness(
    data_until: date,
    target_date: date,
    now_wib: datetime,
    tolerance_cutoff_hour_wib: int = DEFAULT_TOLERANCE_CUTOFF_HOUR_WIB,
) -> dict:
    """Assess dataset freshness in Asia/Jakarta with pre-cutoff tolerance."""
    today_wib = now_wib.date()
    d_minus_1 = today_wib - timedelta(days=1)
    d_minus_2 = today_wib - timedelta(days=2)
    in_grace_window = now_wib.hour < tolerance_cutoff_hour_wib

    if data_until >= d_minus_1:
        status = "fresh"
        is_stale = False
        note = f"Dataset lengkap hingga D-1 WIB ({data_until.isoformat()}); target hari ini ({target_date.isoformat()})."
    elif in_grace_window and data_until == d_minus_2:
        status = "within_update_grace_window"
        is_stale = False
        note = (
            f"Masih dalam masa toleransi pembaruan harian (< {tolerance_cutoff_hour_wib:02d}:00 WIB); "
            f"data_until={data_until.isoformat()} (D-2)."
        )
    else:
        status = "stale"
        is_stale = True
        expected = d_minus_1 if not in_grace_window else d_minus_2
        note = (
            f"Data tertinggal: data_until={data_until.isoformat()}, diharapkan minimal "
            f"{expected.isoformat()} (waktu WIB {now_wib:%Y-%m-%d %H:%M})."
        )

    return {
        "freshness_status": status,
        "is_stale": is_stale,
        "in_grace_window": in_grace_window,
        "tolerance_cutoff_hour_wib": tolerance_cutoff_hour_wib,
        "today_wib": today_wib.isoformat(),
        "expected_min_data_until": (d_minus_2 if in_grace_window else d_minus_1).isoformat(),
        "target_is_past": target_date < today_wib,
        "note": note,
    }


def format_operational_summary(monitoring: dict) -> dict:
    op = monitoring.get("operational_forecasts")
    if not isinstance(op, dict):
        return {
            "available": False,
            "issued_count": None,
            "evaluated_count": None,
            "pending_count": None,
            "mean_abs_error": None,
            "mean_abs_error_display": "Belum tersedia",
        }
    issued = op.get("operational_issued_count", op.get("total_issued"))
    evaluated = op.get("operational_evaluated_count", op.get("evaluated_count"))
    pending = op.get("operational_pending_count", op.get("pending_count"))
    mae = op.get("operational_mean_abs_error", op.get("mean_abs_error"))
    if evaluated == 0 or mae is None:
        mae_display = "Belum tersedia"
    else:
        mae_display = f"{float(mae):.3f}"
    return {
        "available": True,
        "issued_count": int(issued) if issued is not None else None,
        "evaluated_count": int(evaluated) if evaluated is not None else None,
        "pending_count": int(pending) if pending is not None else None,
        "mean_abs_error": float(mae) if mae is not None else None,
        "mean_abs_error_display": mae_display,
    }


def run_monitor(
    base_url: str | None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    max_total_seconds: float = DEFAULT_MAX_TOTAL_SECONDS,
    tolerance_cutoff_hour_wib: int = DEFAULT_TOLERANCE_CUTOFF_HOUR_WIB,
    now_utc: datetime | None = None,
    transport: Callable[[str, float], tuple[int, dict[str, str], bytes]] = _default_transport,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> dict:
    checked_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    checked_wib = checked_utc.astimezone(WIB_TZ)
    deadline_mono = monotonic_fn() + max_total_seconds

    base_report: dict[str, Any] = {
        "checked_at_utc": checked_utc.isoformat(),
        "checked_at_wib": checked_wib.isoformat(),
        "base_url": base_url or "",
        "data_source_nature": "Open-Meteo CAMS Global atmospheric composition model (not ground sensor).",
        "status": "ERROR",
        "exit_code": 1,
        "errors": [],
        "warnings": [],
    }

    if not base_url or not str(base_url).strip():
        base_report["errors"].append(
            "JAKARTA_API_BASE_URL is not configured. Set the repository variable JAKARTA_API_BASE_URL "
            "to your public backend URL (e.g. https://jakartaair-northania.malaysiawest.cloudapp.azure.com)."
        )
        return base_report

    clean_url = str(base_url).strip().rstrip("/")
    base_report["base_url"] = clean_url

    version_retry_count = 0
    version_skew_persisted = False
    res_h = res_p = res_m = None

    try:
        while True:
            res_h = fetch_json_endpoint(
                clean_url, "/health", timeout, max_retries, deadline_mono, transport, sleep_fn, monotonic_fn
            )
            res_p = fetch_json_endpoint(
                clean_url, "/predict", timeout, max_retries, deadline_mono, transport, sleep_fn, monotonic_fn
            )
            res_m = fetch_json_endpoint(
                clean_url, "/monitoring", timeout, max_retries, deadline_mono, transport, sleep_fn, monotonic_fn
            )
            versions = {
                res_h["payload"].get("data_version"),
                res_p["payload"].get("data_version"),
                res_m["payload"].get("data_version"),
            }
            if len(versions) <= 1:
                break
            if version_retry_count >= MAX_CONSISTENCY_RETRIES:
                version_skew_persisted = True
                break
            version_retry_count += 1
            remaining = deadline_mono - monotonic_fn()
            if remaining <= 0:
                version_skew_persisted = True
                break
            sleep_fn(min(0.5, remaining))
    except Exception as exc:
        base_report["errors"].append(f"API fetch failure: {exc}")
        return base_report

    assert res_h and res_p and res_m
    health = res_h["payload"]
    predict = res_p["payload"]
    monitoring = res_m["payload"]

    base_report["requests"] = {
        "health": {"duration_ms": res_h["duration_ms"], "attempts": res_h["attempts"]},
        "predict": {"duration_ms": res_p["duration_ms"], "attempts": res_p["attempts"]},
        "monitoring": {"duration_ms": res_m["duration_ms"], "attempts": res_m["attempts"]},
        "version_consistency_retries": version_retry_count,
    }

    try:
        dates_info = validate_payloads(health, predict, monitoring)
    except Exception as exc:
        base_report["errors"].append(f"Payload validation error: {exc}")
        return base_report

    data_until_date = date.fromisoformat(dates_info["data_until"])
    target_date = date.fromisoformat(dates_info["target_date"])
    freshness = evaluate_freshness(
        data_until_date,
        target_date,
        now_wib=checked_wib,
        tolerance_cutoff_hour_wib=tolerance_cutoff_hour_wib,
    )
    op_summary = format_operational_summary(monitoring)

    warnings: list[str] = []
    if version_skew_persisted:
        warnings.append(
            "data_version differed across /health, /predict, and /monitoring even after consistency retries."
        )
    if freshness["is_stale"]:
        warnings.append(freshness["note"])
        if freshness["target_is_past"]:
            warnings.append(
                f"Prediksi default mengarah ke tanggal lampau ({dates_info['target_date']}) "
                f"dibandingkan tanggal WIB sekarang ({freshness['today_wib']})."
            )
    if health.get("api_disk_in_sync") is False or monitoring.get("api_disk_in_sync") is False:
        warnings.append(
            f"API RAM ({health.get('api_served_data_version')}) belum sinkron dengan disk "
            f"({health.get('disk_active_data_version')})."
        )
    last_update_status = health.get("last_update_status")
    if isinstance(last_update_status, str) and "fail" in last_update_status.lower():
        warnings.append(f"Status update data terakhir gagal: {last_update_status}.")
    if health.get("last_reload_status") == "failed":
        warnings.append(f"Status reload API terakhir gagal: {health.get('last_reload_error')}.")
    forecast_kind = predict.get("forecast_kind")
    if forecast_kind in {"retrospective", "late_after_cutoff"}:
        warnings.append(f"/predict melaporkan forecast_kind={forecast_kind} (bukan operational_live).")
    if monitoring.get("retrain_needed") is True:
        warnings.append(
            f"Rekomendasi evaluasi model (retrain_needed=true): drift_share={monitoring.get('drift_share')}, "
            f"mae_ratio={monitoring.get('mae_ratio')} (layanan API tetap sehat dan aktif)."
        )

    final_status = "WARNING" if warnings else "OK"
    base_report.update(
        {
            "status": final_status,
            "exit_code": 0,
            "warnings": warnings,
            "data_from": dates_info["data_from"],
            "data_until": dates_info["data_until"],
            "reference_date": dates_info["reference_date"],
            "target_date": dates_info["target_date"],
            "prediction": {
                "today_pm25": predict["today_pm25"],
                "pm25": predict["pm25"],
                "category": predict["category"],
                "forecast_kind": forecast_kind,
                "prediction_issued_at": predict.get("prediction_issued_at"),
            },
            "runtime_sync": {
                "data_version": health.get("data_version"),
                "api_served_data_version": health.get("api_served_data_version"),
                "disk_active_data_version": health.get("disk_active_data_version"),
                "api_disk_in_sync": health.get("api_disk_in_sync"),
                "data_updated_at": health.get("data_updated_at"),
                "last_update_status": last_update_status,
                "last_reload_status": health.get("last_reload_status"),
            },
            "model_evaluation": {
                "archive_recent_mae": monitoring.get("recent_mae"),
                "test_mae": monitoring.get("test_mae"),
                "mae_ratio": monitoring.get("mae_ratio"),
                "drift_share": monitoring.get("drift_share"),
                "retrain_needed": monitoring.get("retrain_needed"),
                "input_window_days": monitoring.get("input_window_days", monitoring.get("window_days")),
                "evaluation_pairs": monitoring.get("evaluation_pairs"),
                "operational_forecasts": op_summary,
            },
            "freshness": freshness,
        }
    )
    return base_report


def render_markdown_summary(report: dict) -> str:
    status = report["status"]
    badge = {"OK": "OK", "WARNING": "WARNING", "ERROR": "ERROR"}.get(status, status)
    lines = [
        f"## JakartaAir Production Monitor — {badge}",
        "",
        f"- **Checked (UTC)**: `{report['checked_at_utc']}`",
        f"- **Checked (WIB)**: `{format_wib_display(report['checked_at_wib'])}`",
        f"- **Backend URL**: `{report.get('base_url') or '(belum diset)'}`",
        f"- **Sumber Data**: {report['data_source_nature']}",
        "",
    ]

    if report["errors"]:
        lines.append("### Errors")
        for err in report["errors"]:
            lines.append(f"- {err}")
        lines.append("")

    if report["warnings"]:
        lines.append("### Warnings")
        for warn in report["warnings"]:
            lines.append(f"- {warn}")
        lines.append("")

    if "requests" in report and "prediction" in report:
        reqs = report["requests"]
        sync = report["runtime_sync"]
        mev = report["model_evaluation"]
        op = mev["operational_forecasts"]
        pred = report["prediction"]
        fresh = report["freshness"]

        lines.extend(
            [
                "### Status Layanan & Data",
                "",
                "| Aspek | Nilai |",
                "|---|---|",
                f"| `data_until` | `{report['data_until']}` ({fresh['freshness_status']}) |",
                f"| `reference_date -> target_date` | `{report['reference_date']}` -> `{report['target_date']}` |",
                f"| Prediksi (`pm25` / kategori) | `{pred['pm25']}` µg/m³ (`{pred['category']}`, kind=`{pred.get('forecast_kind')}`) |",
                f"| `data_version` | `{sync.get('data_version')}` |",
                f"| `api_disk_in_sync` | `{sync.get('api_disk_in_sync')}` |",
                f"| `last_update_status` | `{sync.get('last_update_status')}` |",
                f"| `data_updated_at` | `{format_wib_display(sync.get('data_updated_at'))}` |",
                f"| `prediction_issued_at` | `{format_wib_display(pred.get('prediction_issued_at'))}` |",
                f"| Durasi GET (ms) | `/health`: `{reqs['health']['duration_ms']}`, `/predict`: `{reqs['predict']['duration_ms']}`, `/monitoring`: `{reqs['monitoring']['duration_ms']}` |",
                "",
                "### Evaluasi Model (Arsip vs Operasional)",
                "",
                "| Metrik | Nilai |",
                "|---|---|",
                f"| MAE arsip (`recent_mae`) | `{mev['archive_recent_mae']}` (rasio `{mev['mae_ratio']}`, pasangan=`{mev.get('evaluation_pairs')}`) |",
                f"| `drift_share` / `retrain_needed` | `{mev['drift_share']}` / `{mev['retrain_needed']}` |",
                f"| Prakiraan operasional diterbitkan | `{op.get('issued_count')}` |",
                f"| Prakiraan operasional dievaluasi | `{op.get('evaluated_count')}` (pending: `{op.get('pending_count')}`) |",
                f"| MAE operasional live | `{op['mean_abs_error_display']}` |",
                "",
            ]
        )
    return "\n".join(lines)


def emit_github_annotations(report: dict) -> None:
    for err in report.get("errors", []):
        print(f"::error::{err}")
    for warn in report.get("warnings", []):
        print(f"::warning::{warn}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only production monitor for JakartaAir API.")
    parser.add_argument("--base-url", default=os.getenv("JAKARTA_API_BASE_URL", ""))
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("MONITOR_REQUEST_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=int(os.getenv("MONITOR_MAX_RETRIES", str(DEFAULT_MAX_RETRIES))),
    )
    parser.add_argument(
        "--max-total-seconds",
        type=float,
        default=float(os.getenv("MONITOR_MAX_TOTAL_SECONDS", str(DEFAULT_MAX_TOTAL_SECONDS))),
    )
    parser.add_argument(
        "--tolerance-cutoff-hour",
        type=int,
        default=int(
            os.getenv("MONITOR_TOLERANCE_CUTOFF_HOUR_WIB")
            or str(DEFAULT_TOLERANCE_CUTOFF_HOUR_WIB)
        ),
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/production_monitor_report.json"))
    parser.add_argument("--summary-file", type=Path, default=None)
    args = parser.parse_args()

    report = run_monitor(
        base_url=args.base_url,
        timeout=args.timeout,
        max_retries=args.max_retries,
        max_total_seconds=args.max_total_seconds,
        tolerance_cutoff_hour_wib=args.tolerance_cutoff_hour,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary_md = render_markdown_summary(report)
    summary_target = args.summary_file
    if summary_target is None and os.getenv("GITHUB_STEP_SUMMARY", "").strip():
        summary_target = Path(os.environ["GITHUB_STEP_SUMMARY"])
    if summary_target is not None:
        summary_target.parent.mkdir(parents=True, exist_ok=True)
        with summary_target.open("a", encoding="utf-8") as f:
            f.write(summary_md + "\n")

    emit_github_annotations(report)
    print(summary_md)
    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
