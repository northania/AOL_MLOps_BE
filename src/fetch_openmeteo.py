"""Open-Meteo CAMS Global fetcher, validator, and candidate dataset builder.

Note: Open-Meteo ``cams_global`` provides atmospheric composition model output
(CAMS Global forecasts/archived forecasts), not physical ground sensor readings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from calendar import monthrange
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.core import AQI, DATA_PATH, MODEL_PATH, POLUTAN, ROOT, clean, validate

API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
LATITUDE = -6.21462
LONGITUDE = 106.84513
DOMAIN = "cams_global"
TIMEZONE = "Asia/Jakarta"
WIB_OFFSET = timezone(timedelta(hours=7), name="Asia/Jakarta")
EXPECTED_UTC_OFFSET_SECONDS = 25200

VARIABLES = POLUTAN + AQI
EXPECTED_UNITS = {
    "pm10": "µg/m³",
    "pm2_5": "µg/m³",
    "carbon_monoxide": "µg/m³",
    "nitrogen_dioxide": "µg/m³",
    "sulphur_dioxide": "µg/m³",
    "ozone": "µg/m³",
    "aerosol_optical_depth": "",
    "dust": "µg/m³",
    "uv_index": "",
    "us_aqi": "USAQI",
    "european_aqi": "EAQI",
}

CANDIDATE_DIR = ROOT / "data/candidates"
RAW_DIR = CANDIDATE_DIR / "raw"
BACKFILL_DAILY_PATH = CANDIDATE_DIR / "openmeteo_backfill_daily.csv"
CANDIDATE_RAW_MERGED_PATH = CANDIDATE_DIR / "air_quality_historical_candidate.csv"
CANDIDATE_CLEAN_PATH = CANDIDATE_DIR / "air_quality_clean_candidate.csv"
MANIFEST_PATH = CANDIDATE_DIR / "manifest.json"
HISTORICAL_CUTOFF_DATE = "2026-02-18"
USER_AGENT = "JakartaAir-Backfill/1.0 (academic-project)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def current_wib_datetime(now_wib: datetime | None = None) -> datetime:
    if now_wib is None:
        return datetime.now(WIB_OFFSET)
    if now_wib.tzinfo is None:
        return now_wib.replace(tzinfo=WIB_OFFSET)
    return now_wib.astimezone(WIB_OFFSET)


def default_end_date(now_wib: datetime | None = None) -> date:
    """Return yesterday in Asia/Jakarta (latest possibly complete calendar day)."""
    return current_wib_datetime(now_wib).date() - timedelta(days=1)


def parse_iso_date(value: str | date) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    return date.fromisoformat(str(value))


def validate_requested_range(
    start: date, end: date, now_wib: datetime | None = None
) -> None:
    today_wib = current_wib_datetime(now_wib).date()
    if start > end:
        raise ValueError(f"start_date ({start}) must be <= end_date ({end})")
    if end >= today_wib:
        raise ValueError(
            f"end_date ({end}) must be strictly before today WIB ({today_wib}); "
            "current day and future dates are rejected."
        )


def iter_month_ranges(start: date, end: date) -> list[tuple[date, date]]:
    ranges: list[tuple[date, date]] = []
    cur = start
    while cur <= end:
        last_day = monthrange(cur.year, cur.month)[1]
        chunk_end = min(end, date(cur.year, cur.month, last_day))
        ranges.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return ranges


def build_request_url(start: date, end: date) -> str:
    params = urllib.parse.urlencode(
        {
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "hourly": ",".join(VARIABLES),
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "timezone": TIMEZONE,
            "domains": DOMAIN,
        }
    )
    return f"{API_URL}?{params}"


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    text = value.strip()
    try:
        delay = float(text)
        return max(0.0, min(delay, 60.0))
    except ValueError:
        return None


def _default_transport(url: str, timeout: float) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, headers, resp.read()
    except urllib.error.HTTPError as err:
        headers = {k.lower(): v for k, v in (err.headers.items() if err.headers else [])}
        body = err.read() if hasattr(err, "read") else b""
        return err.code, headers, body


def fetch_with_retry(
    url: str,
    timeout: float = 20.0,
    max_retries: int = 3,
    backoff_base: float = 1.0,
    transport: Callable[[str, float], tuple[int, dict[str, str], bytes]] = _default_transport,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[dict, int]:
    """Fetch JSON from Open-Meteo with limited retries and Retry-After handling."""
    attempts = 0
    last_error: Exception | None = None
    while attempts <= max_retries:
        attempts += 1
        try:
            status, headers, body = transport(url, timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempts > max_retries:
                break
            sleep_fn(backoff_base * (2 ** (attempts - 1)))
            continue

        if status == 200:
            return json.loads(body.decode("utf-8")), attempts

        retryable = status == 429 or 500 <= status < 600
        if not retryable or attempts > max_retries:
            snippet = body.decode("utf-8", errors="replace")[:200]
            raise RuntimeError(f"HTTP {status} from Open-Meteo: {snippet}")

        lower_headers = {k.lower(): v for k, v in headers.items()}
        retry_after = _parse_retry_after(lower_headers.get("retry-after"))
        delay = retry_after if retry_after is not None else backoff_base * (2 ** (attempts - 1))
        last_error = RuntimeError(f"Transient HTTP {status}")
        sleep_fn(delay)

    raise RuntimeError(f"Failed after {attempts} attempts: {last_error}")


def _normalize_unit(unit: str) -> str:
    return unit.replace("\u03bc", "µ").replace("\u00b5", "µ").strip()


def validate_and_aggregate_hourly(
    payload: dict,
    expected_start: date,
    expected_end: date,
    now_wib: datetime | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Validate hourly Open-Meteo payload strictly and aggregate to daily mean."""
    if payload.get("utc_offset_seconds") != EXPECTED_UTC_OFFSET_SECONDS:
        raise ValueError(
            f"Unexpected utc_offset_seconds={payload.get('utc_offset_seconds')}; "
            f"expected {EXPECTED_UTC_OFFSET_SECONDS} for {TIMEZONE}."
        )

    hourly_units = payload.get("hourly_units", {})
    for col, expected_unit in EXPECTED_UNITS.items():
        actual_unit = _normalize_unit(str(hourly_units.get(col, "")))
        if actual_unit != _normalize_unit(expected_unit):
            raise ValueError(f"Unexpected unit for {col}: {actual_unit!r} != {expected_unit!r}")

    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError("Payload missing 'hourly.time'")

    raw_times = hourly["time"]
    n_rows = len(raw_times)
    if n_rows == 0:
        raise ValueError("Payload 'hourly.time' is empty")

    for col in VARIABLES:
        if col not in hourly:
            raise ValueError(f"Missing variable '{col}' in hourly payload")
        if len(hourly[col]) != n_rows:
            raise ValueError(f"Length mismatch for '{col}': {len(hourly[col])} != {n_rows}")

    parsed_times = pd.to_datetime(raw_times, format="%Y-%m-%dT%H:%M", errors="raise")
    if parsed_times.has_duplicates:
        dups = parsed_times[parsed_times.duplicated()].astype(str).tolist()[:5]
        raise ValueError(f"Duplicate hourly timestamps found: {dups}")
    if not parsed_times.is_monotonic_increasing:
        raise ValueError("Hourly timestamps are not strictly increasing")

    today_wib = current_wib_datetime(now_wib).date()
    if any(ts.date() >= today_wib for ts in parsed_times):
        raise ValueError(
            f"Payload contains current/future WIB timestamps (>= {today_wib}); rejected."
        )

    df = pd.DataFrame({"time": parsed_times})
    for col in VARIABLES:
        vals = pd.to_numeric(pd.Series(hourly[col]), errors="coerce")
        if not np.isfinite(vals.to_numpy(dtype=float)).all():
            bad_count = int((~np.isfinite(vals.to_numpy(dtype=float))).sum())
            raise ValueError(f"Non-finite or missing hourly values in '{col}': {bad_count} rows")
        df[col] = vals.astype(float)

    df["date_obj"] = df["time"].dt.date
    df["hour"] = df["time"].dt.hour

    expected_days = [
        expected_start + timedelta(days=i)
        for i in range((expected_end - expected_start).days + 1)
    ]
    actual_days = sorted(df["date_obj"].unique())
    if actual_days != expected_days:
        missing_days = sorted(set(expected_days) - set(actual_days))
        extra_days = sorted(set(actual_days) - set(expected_days))
        raise ValueError(
            f"Day coverage mismatch. missing={missing_days[:5]}, extra={extra_days[:5]}"
        )

    expected_hours = list(range(24))
    for d, grp in df.groupby("date_obj", sort=True):
        hours = sorted(grp["hour"].tolist())
        if hours != expected_hours:
            raise ValueError(
                f"Incomplete/invalid hours for {d}: count={len(hours)}, unique={len(set(hours))}"
            )

    df["date"] = df["time"].dt.strftime("%Y-%m-%d")
    daily = df.groupby("date", sort=True)[VARIABLES].mean().reset_index()
    stats = {
        "hourly_rows": int(n_rows),
        "daily_rows": int(len(daily)),
        "start_date": expected_start.isoformat(),
        "end_date": expected_end.isoformat(),
        "min_hour_count_per_day": 24,
        "max_hour_count_per_day": 24,
    }
    return daily, stats


def merge_candidate_dataset(
    historical_df: pd.DataFrame,
    backfill_daily_df: pd.DataFrame,
    historical_cutoff: str = HISTORICAL_CUTOFF_DATE,
) -> tuple[pd.DataFrame, dict]:
    """Merge new daily rows after historical_cutoff without altering historical rows."""
    hist = historical_df.copy()
    hist["date"] = pd.to_datetime(hist["date"]).dt.strftime("%Y-%m-%d")
    preserved = hist[hist["date"] <= historical_cutoff].copy()

    incoming = backfill_daily_df.copy()
    incoming["date"] = pd.to_datetime(incoming["date"]).dt.strftime("%Y-%m-%d")
    overlap_dates = sorted(set(preserved["date"]).intersection(set(incoming["date"])))

    # Keep historical values <= cutoff intact; only append dates strictly after cutoff.
    after_cutoff = incoming[incoming["date"] > historical_cutoff].copy()
    existing_after = hist[hist["date"] > historical_cutoff].copy()

    combined_after = pd.concat([existing_after, after_cutoff], ignore_index=True)
    combined_after = (
        combined_after.sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )

    cols = list(historical_df.columns)
    merged = (
        pd.concat([preserved[cols], combined_after[cols]], ignore_index=True)
        .sort_values("date")
        .reset_index(drop=True)
    )
    info = {
        "preserved_rows_up_to_cutoff": int(len(preserved)),
        "historical_cutoff": historical_cutoff,
        "overlap_dates_ignored_from_backfill": overlap_dates,
        "appended_rows_after_cutoff": int(len(combined_after)),
        "total_merged_rows": int(len(merged)),
    }
    return merged, info


def audit_dataframe(raw_df: pd.DataFrame) -> dict:
    """Inspect gaps, duplicate dates, missing values, and Spearman AQI before cleaning."""
    df = raw_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    dup_dates = df[df["date_dt"].duplicated(keep=False)]["date"].astype(str).tolist()

    unique_dates = pd.DatetimeIndex(sorted(df["date_dt"].dropna().unique()))
    full_range = pd.date_range(unique_dates.min(), unique_dates.max(), freq="D")
    missing_calendar_dates = [d.strftime("%Y-%m-%d") for d in full_range.difference(unique_dates)]

    nan_counts = {col: int(df[col].isna().sum()) for col in VARIABLES}
    rows_with_any_nan = df[df[VARIABLES].isna().any(axis=1)]["date"].astype(str).tolist()

    valid_aqi = df[["pm2_5", "us_aqi"]].dropna()
    spearman_raw = float(valid_aqi["pm2_5"].corr(valid_aqi["us_aqi"], method="spearman"))

    return {
        "row_count": int(len(df)),
        "date_min": unique_dates.min().strftime("%Y-%m-%d"),
        "date_max": unique_dates.max().strftime("%Y-%m-%d"),
        "duplicate_dates": dup_dates,
        "missing_calendar_dates": missing_calendar_dates,
        "nan_counts_per_column": nan_counts,
        "rows_with_any_nan_count": len(rows_with_any_nan),
        "rows_with_any_nan_sample": rows_with_any_nan[:10],
        "spearman_pm25_vs_us_aqi_raw": round(spearman_raw, 4),
    }


def run_backfill(
    start_date_str: str | None = None,
    end_date_str: str | None = None,
    timeout: float = 20.0,
    max_retries: int = 3,
    pause_seconds: float = 0.5,
    now_wib: datetime | None = None,
) -> dict:
    old_raw = pd.read_csv(DATA_PATH)
    old_max_date = date.fromisoformat(str(old_raw["date"].max()))
    start = parse_iso_date(start_date_str) if start_date_str else (old_max_date + timedelta(days=1))
    end = parse_iso_date(end_date_str) if end_date_str else default_end_date(now_wib)
    validate_requested_range(start, end, now_wib=now_wib)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)

    month_chunks = iter_month_ranges(start, end)
    chunk_frames: list[pd.DataFrame] = []
    chunk_logs: list[dict] = []

    for idx, (c_start, c_end) in enumerate(month_chunks):
        url = build_request_url(c_start, c_end)
        payload, attempts = fetch_with_retry(url, timeout=timeout, max_retries=max_retries)
        daily_df, stats = validate_and_aggregate_hourly(
            payload, expected_start=c_start, expected_end=c_end, now_wib=now_wib
        )
        raw_file = RAW_DIR / f"cams_{c_start.isoformat()}_{c_end.isoformat()}.json"
        raw_file.write_text(json.dumps(payload), encoding="utf-8")

        chunk_frames.append(daily_df)
        chunk_logs.append(
            {
                **stats,
                "attempts": attempts,
                "request_url": url,
                "raw_file": str(raw_file.relative_to(ROOT)),
            }
        )
        if pause_seconds > 0 and idx < len(month_chunks) - 1:
            time.sleep(pause_seconds)

    backfill_daily = pd.concat(chunk_frames, ignore_index=True).sort_values("date").reset_index(drop=True)
    backfill_daily.to_csv(BACKFILL_DAILY_PATH, index=False)

    merged_candidate, merge_info = merge_candidate_dataset(old_raw, backfill_daily)
    merged_candidate.to_csv(CANDIDATE_RAW_MERGED_PATH, index=False)

    pre_clean_audit_old = audit_dataframe(old_raw)
    pre_clean_audit_backfill = audit_dataframe(backfill_daily)
    pre_clean_audit_merged = audit_dataframe(merged_candidate)

    cleaned_candidate = clean(pd.read_csv(CANDIDATE_RAW_MERGED_PATH, parse_dates=["date"]))
    validate(cleaned_candidate)
    cleaned_candidate.to_csv(CANDIDATE_CLEAN_PATH, index=False)

    spearman_backfill = float(backfill_daily["pm2_5"].corr(backfill_daily["us_aqi"], method="spearman"))
    spearman_clean_all = float(cleaned_candidate["pm2_5"].corr(cleaned_candidate["us_aqi"], method="spearman"))

    manifest = {
        "source": {
            "provider": "Open-Meteo Air Quality API",
            "endpoint": API_URL,
            "domain": DOMAIN,
            "data_nature": "Atmospheric composition model output (CAMS Global), not physical ground sensor measurements.",
            "license": "CC BY 4.0 (attribution required to Open-Meteo and Copernicus/CAMS; non-commercial/academic tier).",
        },
        "request_parameters": {
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "timezone": TIMEZONE,
            "hourly": VARIABLES,
            "domains": DOMAIN,
            "requested_start_date": start.isoformat(),
            "requested_end_date": end.isoformat(),
            "monthly_chunks_count": len(month_chunks),
            "timeout_seconds": timeout,
            "max_retries": max_retries,
        },
        "fetched_at_wib": current_wib_datetime(now_wib).isoformat(),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "historical_preservation_note": (
            "Original data/dataset/air_quality_historical.csv up to 2026-02-18 was preserved unchanged. "
            "In Stage 1 overlap checks, 2026-02-17 and 2026-02-18 in the old CSV differed slightly from "
            "Open-Meteo's later CAMS archive (approx 5.4 and 1.3 ug/m3 for pm2_5); those two historical "
            "days were NOT silently revised."
        ),
        "merge_info": merge_info,
        "pre_clean_audit": {
            "original_historical": pre_clean_audit_old,
            "backfill_only": pre_clean_audit_backfill,
            "merged_candidate": pre_clean_audit_merged,
        },
        "spearman_checks": {
            "backfill_only_pm25_vs_us_aqi": round(spearman_backfill, 4),
            "cleaned_merged_pm25_vs_us_aqi": round(spearman_clean_all, 4),
        },
        "artifacts": {
            "original_historical_csv": {
                "path": str(DATA_PATH.relative_to(ROOT)),
                "rows": int(len(old_raw)),
                "sha256": sha256_file(DATA_PATH),
            },
            "model_joblib": {
                "path": str(MODEL_PATH.relative_to(ROOT)),
                "sha256": sha256_file(MODEL_PATH),
            },
            "backfill_daily_csv": {
                "path": str(BACKFILL_DAILY_PATH.relative_to(ROOT)),
                "rows": int(len(backfill_daily)),
                "sha256": sha256_file(BACKFILL_DAILY_PATH),
            },
            "candidate_merged_csv": {
                "path": str(CANDIDATE_RAW_MERGED_PATH.relative_to(ROOT)),
                "rows": int(len(merged_candidate)),
                "sha256": sha256_file(CANDIDATE_RAW_MERGED_PATH),
            },
            "candidate_clean_csv": {
                "path": str(CANDIDATE_CLEAN_PATH.relative_to(ROOT)),
                "rows": int(len(cleaned_candidate)),
                "sha256": sha256_file(CANDIDATE_CLEAN_PATH),
            },
        },
        "chunks": chunk_logs,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Open-Meteo CAMS backfill into candidate dataset.")
    parser.add_argument("--start-date", default=None, help="YYYY-MM-DD (default: day after old CSV max)")
    parser.add_argument("--end-date", default=None, help="YYYY-MM-DD (default: yesterday WIB)")
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--max-retries", type=int, default=3)
    args = parser.parse_args()

    manifest = run_backfill(
        start_date_str=args.start_date,
        end_date_str=args.end_date,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )
    print(
        f"Backfill selesai: {manifest['request_parameters']['requested_start_date']} s.d. "
        f"{manifest['request_parameters']['requested_end_date']} | "
        f"candidate_rows={manifest['artifacts']['candidate_merged_csv']['rows']} | "
        f"manifest={MANIFEST_PATH.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
