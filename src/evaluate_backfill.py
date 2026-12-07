"""Offline evaluation of existing model.joblib on post-cutoff candidate backfill."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.core import (
    COMPARISON_PATH,
    MODEL_PATH,
    ROOT,
    TEST_DAYS,
    WINDOW_DAYS,
    build_features,
    check_model,
    clean,
    validate,
)
from src.fetch_openmeteo import (
    CANDIDATE_RAW_MERGED_PATH,
    HISTORICAL_CUTOFF_DATE,
    sha256_file,
)

EVAL_REPORT_PATH = ROOT / "data/candidates/evaluation_report.json"


def evaluate_post_cutoff(
    candidate_csv: Path = CANDIDATE_RAW_MERGED_PATH,
    cutoff_date: str = HISTORICAL_CUTOFF_DATE,
) -> dict:
    model_sha_before = sha256_file(MODEL_PATH)
    model = joblib.load(MODEL_PATH)
    comparison = json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))
    old_test_metrics = comparison["LightGBM + Optuna"]

    raw_df = pd.read_csv(candidate_csv, parse_dates=["date"])
    cleaned_df = clean(raw_df)
    validate(cleaned_df)

    # Features at row t only use data <= t; target y at row t is pm2_5 at t+1.
    features = build_features(cleaned_df)
    target = cleaned_df.set_index("date")["pm2_5"].shift(-1).rename("y")
    full = features.join(target).dropna()
    full["target_date"] = full.index + pd.Timedelta(days=1)

    cutoff_ts = pd.Timestamp(cutoff_date)
    # Two clear slices:
    # 1) All pairs whose target_date > cutoff_date (ref >= 2026-02-18)
    # 2) Strictly post-cutoff pairs where both reference and target > cutoff_date (ref >= 2026-02-19)
    slices = {}
    for label, mask in [
        ("target_after_cutoff", full["target_date"] > cutoff_ts),
        ("both_ref_and_target_after_cutoff", full.index > cutoff_ts),
    ]:
        sub = full[mask].copy()
        X = sub.drop(columns=["y", "target_date"])
        y_true = sub["y"]
        y_pred_model = model.predict(X) + X["pm25_today"].to_numpy()
        y_pred_persist = X["pm25_today"].to_numpy()

        model_mae = float(mean_absolute_error(y_true, y_pred_model))
        model_rmse = float(root_mean_squared_error(y_true, y_pred_model))
        persist_mae = float(mean_absolute_error(y_true, y_pred_persist))
        persist_rmse = float(root_mean_squared_error(y_true, y_pred_persist))

        eval_df = pd.DataFrame(
            {
                "ref_date": sub.index,
                "target_date": sub["target_date"],
                "y_true": y_true.to_numpy(),
                "y_pred_model": y_pred_model,
                "y_pred_persist": y_pred_persist,
            }
        )
        eval_df["target_month"] = eval_df["target_date"].dt.strftime("%Y-%m")

        monthly_rows = []
        for month, grp in eval_df.groupby("target_month", sort=True):
            m_mae = float(mean_absolute_error(grp["y_true"], grp["y_pred_model"]))
            m_rmse = float(root_mean_squared_error(grp["y_true"], grp["y_pred_model"]))
            p_mae = float(mean_absolute_error(grp["y_true"], grp["y_pred_persist"]))
            p_rmse = float(root_mean_squared_error(grp["y_true"], grp["y_pred_persist"]))
            monthly_rows.append(
                {
                    "target_month": month,
                    "pairs": int(len(grp)),
                    "model_mae": round(m_mae, 3),
                    "model_rmse": round(m_rmse, 3),
                    "persistence_mae": round(p_mae, 3),
                    "persistence_rmse": round(p_rmse, 3),
                    "model_beats_persistence": bool(m_mae < p_mae),
                }
            )

        slices[label] = {
            "valid_pairs": int(len(sub)),
            "reference_date_from": sub.index.min().strftime("%Y-%m-%d"),
            "reference_date_to": sub.index.max().strftime("%Y-%m-%d"),
            "target_date_from": sub["target_date"].min().strftime("%Y-%m-%d"),
            "target_date_to": sub["target_date"].max().strftime("%Y-%m-%d"),
            "model": {
                "mae": round(model_mae, 3),
                "rmse": round(model_rmse, 3),
            },
            "persistence_baseline": {
                "mae": round(persist_mae, 3),
                "rmse": round(persist_rmse, 3),
            },
            "mae_improvement_vs_persistence_pct": round((1 - model_mae / persist_mae) * 100, 2),
            "monthly_breakdown": monthly_rows,
        }

    # Monitoring exactly as implemented in src.core.check_model
    mon_end = cleaned_df["date"].max()
    mon_start = mon_end - pd.Timedelta(days=WINDOW_DAYS - 1)
    one_year = pd.Timedelta(days=365)
    monitoring_result = check_model(
        cleaned_df, model, old_test_metrics["mae"], simulate_drift=False
    )
    monitoring_details = {
        "result": monitoring_result,
        "mae_window_reference_dates": f"{mon_start:%Y-%m-%d} s.d. {(mon_end - pd.Timedelta(days=1)):%Y-%m-%d}",
        "mae_window_target_dates": f"{(mon_start + pd.Timedelta(days=1)):%Y-%m-%d} s.d. {mon_end:%Y-%m-%d}",
        "drift_current_window": f"{mon_start:%Y-%m-%d} s.d. {mon_end:%Y-%m-%d}",
        "drift_reference_year_ago_window": f"{(mon_start - one_year):%Y-%m-%d} s.d. {(mon_end - one_year):%Y-%m-%d}",
    }

    model_sha_after = sha256_file(MODEL_PATH)
    assert model_sha_before == model_sha_after, "model.joblib hash changed unexpectedly!"

    report = {
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "model_sha256_before": model_sha_before,
        "model_sha256_after": model_sha_after,
        "candidate_csv": str(candidate_csv.relative_to(ROOT)),
        "old_test_metrics": {
            "test_days": TEST_DAYS,
            "target_period": "2025-08-23 s.d. 2026-02-18",
            **old_test_metrics,
        },
        "archive_backtest_disclaimer": (
            "Offline evaluation on archived CAMS data; NOT a claim of live forecasts published in the past. "
            "Different seasonal window (~9.5 months Feb-Dec 2026 vs Aug 2025-Feb 2026) and possible CAMS archive "
            "revisions (including 2026-02-17..18 differences) can shift MAE/RMSE compared to old_test_metrics."
        ),
        "evaluations": slices,
        "monitoring": monitoring_details,
    }
    EVAL_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = evaluate_post_cutoff()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
