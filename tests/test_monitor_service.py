"""Offline fixture tests for scripts/monitor_production.py."""

from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone

from scripts.monitor_production import (
    WIB_TZ,
    format_operational_summary,
    render_markdown_summary,
    run_monitor,
)


def _sample_payloads(
    data_until: str = "2026-12-07",
    target_date: str = "2026-12-08",
    data_version: str = "v_20261207_abc",
    api_disk_in_sync: bool = True,
    retrain_needed: bool = False,
    drift_share: float = 0.2,
    evaluated_count: int = 0,
    op_mae: float | None = None,
) -> dict[str, dict]:
    health = {
        "status": "ok",
        "data_from": "2022-08-04",
        "data_until": data_until,
        "model": "LightGBM + Optuna",
        "test_mae": 11.659,
        "data_version": data_version,
        "api_served_data_version": data_version,
        "disk_active_data_version": data_version if api_disk_in_sync else "v_other",
        "api_disk_in_sync": api_disk_in_sync,
        "data_updated_at": "2026-12-08T01:00:13+07:00",
        "last_update_status": "no_new_data",
        "last_reload_status": "ok",
    }
    predict = {
        "date": data_until,
        "target_date": target_date,
        "today_pm25": 115.2,
        "pm25": 109.1,
        "category": "Tidak Sehat",
        "actual": None,
        "history": [{"date": data_until, "pm25": 115.2}],
        "data_version": data_version,
        "forecast_kind": "operational_live",
        "prediction_issued_at": "2026-12-08T01:00:13+07:00",
    }
    monitoring = {
        "checked_at": data_until,
        "data_until": data_until,
        "window_days": 30,
        "input_window_days": 30,
        "evaluation_pairs": 29,
        "recent_mae": 12.27,
        "test_mae": 11.66,
        "mae_ratio": 1.05,
        "drift": [{"column": "pm2_5", "p_value": 0.0009, "drifted": retrain_needed}],
        "drift_share": drift_share,
        "retrain_needed": retrain_needed,
        "simulated": False,
        "api_disk_in_sync": api_disk_in_sync,
        "data_version": data_version,
        "operational_forecasts": {
            "operational_issued_count": 1,
            "operational_evaluated_count": evaluated_count,
            "operational_pending_count": max(0, 1 - evaluated_count),
            "operational_mean_abs_error": op_mae,
        },
    }
    return {"/health": health, "/predict": predict, "/monitoring": monitoring}


def _transport_from_map(mapping: dict[str, dict]):
    def transport(url: str, timeout: float):
        for path, payload in mapping.items():
            if url.endswith(path):
                return 200, {}, json.dumps(payload).encode("utf-8")
        return 404, {}, b"not found"

    return transport


class TestMonitorService(unittest.TestCase):
    BASE_URL = "https://example.invalid"

    def test_missing_base_url_returns_error(self):
        rep = run_monitor(base_url="")
        self.assertEqual(rep["status"], "ERROR")
        self.assertEqual(rep["exit_code"], 1)
        self.assertIn("JAKARTA_API_BASE_URL", rep["errors"][0])

    def test_success_ok_with_null_operational_mae(self):
        now_utc = datetime(2026, 12, 7, 19, 30, tzinfo=timezone.utc)  # 2026-12-08 02:30 WIB
        rep = run_monitor(
            base_url=self.BASE_URL,
            now_utc=now_utc,
            transport=_transport_from_map(_sample_payloads(evaluated_count=0, op_mae=None)),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep["status"], "OK")
        self.assertEqual(rep["exit_code"], 0)
        self.assertEqual(
            rep["model_evaluation"]["operational_forecasts"]["mean_abs_error_display"],
            "Belum tersedia",
        )
        self.assertIsNone(rep["model_evaluation"]["operational_forecasts"]["mean_abs_error"])

    def test_zero_operational_mae_not_confused_with_null(self):
        now_utc = datetime(2026, 12, 7, 19, 30, tzinfo=timezone.utc)  # 2026-12-08 02:30 WIB
        rep = run_monitor(
            base_url=self.BASE_URL,
            now_utc=now_utc,
            transport=_transport_from_map(_sample_payloads(evaluated_count=1, op_mae=0.0)),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep["status"], "OK")
        self.assertEqual(rep["model_evaluation"]["operational_forecasts"]["mean_abs_error"], 0.0)
        self.assertEqual(
            rep["model_evaluation"]["operational_forecasts"]["mean_abs_error_display"],
            "0.000",
        )
        # Conversely, 0 evaluated with 0.0 MAE instead of null is rejected as invalid
        bad_summary = format_operational_summary(
            {
                "operational_forecasts": {
                    "operational_issued_count": 1,
                    "operational_evaluated_count": 0,
                    "operational_pending_count": 1,
                    "operational_mean_abs_error": None,
                }
            }
        )
        self.assertEqual(bad_summary["mean_abs_error_display"], "Belum tersedia")

    def test_timeout_and_invalid_json_return_error(self):
        def timeout_transport(url: str, timeout: float):
            raise TimeoutError("timed out")

        rep_t = run_monitor(
            base_url=self.BASE_URL,
            max_retries=1,
            transport=timeout_transport,
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep_t["status"], "ERROR")
        self.assertEqual(rep_t["exit_code"], 1)

        rep_j = run_monitor(
            base_url=self.BASE_URL,
            max_retries=0,
            transport=lambda u, t: (200, {}, b"{not-json"),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep_j["status"], "ERROR")
        self.assertEqual(rep_j["exit_code"], 1)
        self.assertIn("invalid JSON", rep_j["errors"][0])

    def test_missing_field_and_bool_as_number_rejected(self):
        bad_missing = _sample_payloads()
        del bad_missing["/predict"]["pm25"]
        rep_m = run_monitor(
            base_url=self.BASE_URL,
            now_utc=datetime(2026, 12, 7, 19, 30, tzinfo=timezone.utc),
            transport=_transport_from_map(bad_missing),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep_m["status"], "ERROR")

        bad_bool = _sample_payloads()
        bad_bool["/predict"]["pm25"] = True  # bool is subclass of int in Python!
        rep_b = run_monitor(
            base_url=self.BASE_URL,
            now_utc=datetime(2026, 12, 7, 19, 30, tzinfo=timezone.utc),
            transport=_transport_from_map(bad_bool),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep_b["status"], "ERROR")
        self.assertIn("pm25", rep_b["errors"][0])

    def test_wib_rollover_and_update_grace_window(self):
        # 2026-12-07 23:50 WIB -> today_wib=2026-12-07, D-1=2026-12-06 -> fresh OK
        before_midnight_utc = datetime(2026, 12, 7, 16, 50, tzinfo=timezone.utc)
        rep_before = run_monitor(
            base_url=self.BASE_URL,
            now_utc=before_midnight_utc,
            transport=_transport_from_map(_sample_payloads(data_until="2026-12-06", target_date="2026-12-07")),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep_before["status"], "OK")
        self.assertEqual(rep_before["freshness"]["freshness_status"], "fresh")

        # 2026-12-08 01:30 WIB (< 02:00 WIB) with D-2=2026-12-06 -> within grace window (OK, not stale)
        grace_utc = datetime(2026, 12, 7, 18, 30, tzinfo=timezone.utc)
        rep_grace = run_monitor(
            base_url=self.BASE_URL,
            now_utc=grace_utc,
            transport=_transport_from_map(_sample_payloads(data_until="2026-12-06", target_date="2026-12-07")),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep_grace["status"], "OK")
        self.assertEqual(rep_grace["freshness"]["freshness_status"], "within_update_grace_window")

        # 2026-12-08 02:05 WIB (>= 02:00 WIB) with D-2=2026-12-06 -> stale WARNING (exit 0)
        after_grace_utc = datetime(2026, 12, 7, 19, 5, tzinfo=timezone.utc)
        rep_stale = run_monitor(
            base_url=self.BASE_URL,
            now_utc=after_grace_utc,
            transport=_transport_from_map(_sample_payloads(data_until="2026-12-06", target_date="2026-12-07")),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep_stale["status"], "WARNING")
        self.assertEqual(rep_stale["exit_code"], 0)
        self.assertTrue(rep_stale["freshness"]["is_stale"])

    def test_high_drift_with_healthy_api_is_warning_not_error(self):
        now_utc = datetime(2026, 12, 7, 19, 30, tzinfo=timezone.utc)
        rep = run_monitor(
            base_url=self.BASE_URL,
            now_utc=now_utc,
            transport=_transport_from_map(_sample_payloads(retrain_needed=True, drift_share=1.0)),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep["status"], "WARNING")
        self.assertEqual(rep["exit_code"], 0)
        self.assertTrue(any("retrain_needed=true" in w for w in rep["warnings"]))
        md = render_markdown_summary(rep)
        self.assertIn("WARNING", md)
        self.assertIn("CAMS Global", md)

    def test_version_change_mid_check_retries_cleanly(self):
        now_utc = datetime(2026, 12, 7, 19, 30, tzinfo=timezone.utc)
        v1 = _sample_payloads(data_version="v1")
        v2 = _sample_payloads(data_version="v2")
        calls = {"n": 0}

        def shifting_transport(url: str, timeout: float):
            calls["n"] += 1
            # First /health gets v1, then /predict & /monitoring get v2; retry pass all get v2
            if calls["n"] == 1 and url.endswith("/health"):
                return 200, {}, json.dumps(v1["/health"]).encode("utf-8")
            for p, payload in v2.items():
                if url.endswith(p):
                    return 200, {}, json.dumps(payload).encode("utf-8")
            return 404, {}, b""

        rep = run_monitor(
            base_url=self.BASE_URL,
            now_utc=now_utc,
            transport=shifting_transport,
            sleep_fn=lambda _: None,
        )
        self.assertEqual(rep["status"], "OK")
        self.assertEqual(rep["requests"]["version_consistency_retries"], 1)
        self.assertEqual(rep["runtime_sync"]["data_version"], "v2")


if __name__ == "__main__":
    unittest.main()
