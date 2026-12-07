"""Offline automated tests for hardened Stage 3 runtime, ledger, locks, and API sync."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd

import api.main as api_main
from src.core import DATA_PATH, MODEL_PATH, check_model, clean
from src.fetch_openmeteo import (
    EXPECTED_UNITS,
    EXPECTED_UTC_OFFSET_SECONDS,
    VARIABLES,
    WIB_OFFSET,
    default_end_date,
    sha256_file,
)
from src.runtime_store import (
    RuntimeLockError,
    acquire_update_lock,
    bootstrap_runtime_store,
    classify_forecast_issuance,
    get_current_pointer,
    get_runtime_status,
    load_forecast_ledger,
    migrate_forecast_ledger,
    reconcile_forecast_ledger,
    record_operational_forecast,
    rollback_snapshot,
    run_daily_update,
    summarize_forecast_ledger,
)


def _hourly_fixture(day: date, pm25_base: float = 65.0, drop_last_hour: bool = False) -> bytes:
    hours = 23 if drop_last_hour else 24
    times = [f"{day.isoformat()}T{h:02d}:00" for h in range(hours)]
    hourly: dict = {"time": times}
    for idx, col in enumerate(VARIABLES):
        if col == "pm2_5":
            hourly[col] = [pm25_base + (h % 5) for h in range(hours)]
        elif col == "us_aqi":
            hourly[col] = [140.0 + (h % 5) * 3 for h in range(hours)]
        else:
            hourly[col] = [float(20 + idx + (h % 4)) for h in range(hours)]
    return json.dumps(
        {
            "utc_offset_seconds": EXPECTED_UTC_OFFSET_SECONDS,
            "hourly_units": dict(EXPECTED_UNITS),
            "hourly": hourly,
        }
    ).encode("utf-8")


async def _asgi_call(method: str, path: str, query: str = "", headers: dict[str, str] | None = None):
    raw_headers = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": query.encode(),
        "headers": raw_headers,
        "client": ("127.0.0.1", 1000),
        "server": ("127.0.0.1", 8000),
    }
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await asyncio.sleep(0.01)
        return {"type": "http.disconnect"}

    status = None
    chunks = []

    async def send(msg):
        nonlocal status
        if msg["type"] == "http.response.start":
            status = msg["status"]
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))

    await api_main.app(scope, receive, send)
    return status, json.loads(b"".join(chunks).decode("utf-8"))


class TestStage3Hardening(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rdir = Path(self.tmp.name) / "runtime"
        full_old = pd.read_csv(DATA_PATH)
        self.seed_csv = Path(self.tmp.name) / "seed.csv"
        full_old.tail(410).to_csv(self.seed_csv, index=False)
        self.seed_max = date.fromisoformat(str(full_old["date"].max()))  # 2026-02-18

        self._orig_env = {
            k: os.environ.get(k)
            for k in (
                "JAKARTA_RUNTIME_DIR",
                "JAKARTA_DATA_PATH",
                "RELOAD_TOKEN",
                "PUBLIC_RELOAD_MODE",
            )
        }
        os.environ["JAKARTA_RUNTIME_DIR"] = str(self.rdir)
        os.environ.pop("JAKARTA_DATA_PATH", None)
        os.environ.pop("RELOAD_TOKEN", None)
        os.environ["PUBLIC_RELOAD_MODE"] = "demo"

    def tearDown(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        api_main.load(data_path=DATA_PATH)
        self.tmp.cleanup()

    def test_bootstrap_emits_no_forecast_and_stale_bootstrap_cannot_emit_live(self):
        # Bootstrap must ONLY create snapshot, zero operational forecasts
        boot = bootstrap_runtime_store(seed_csv=self.seed_csv, runtime_dir=self.rdir)
        self.assertTrue(boot["bootstrapped"])
        self.assertEqual(load_forecast_ledger(self.rdir), [])
        summary = summarize_forecast_ledger(self.rdir)
        self.assertEqual(summary["operational_evaluated_count"], 0)
        self.assertIsNone(summary["operational_mean_abs_error"])
        self.assertEqual(summary["operational_evaluation_status"], "belum tersedia")

        # Stale seed (2026-02-18) running on 2026-12-08 with no_new_data override must NOT issue live forecast
        now_dec8 = datetime(2026, 12, 8, 1, 0, tzinfo=WIB_OFFSET)
        res = run_daily_update(
            runtime_dir=self.rdir,
            seed_csv=self.seed_csv,
            end_date_override=self.seed_max,  # stale vs 2026-12-08
            now_wib=now_dec8,
            transport=lambda u, t: (_ for _ in ()).throw(AssertionError("Should not fetch")),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(res["status"], "no_new_data")
        self.assertFalse(res["forecast"]["recorded"])
        self.assertEqual(res["forecast"]["forecast_kind"], "retrospective")
        self.assertEqual(load_forecast_ledger(self.rdir), [])

    def test_cutoff_boundary_late_retrospective_and_wib_rollover(self):
        # 2026-12-08 issued with target_date 2026-12-07 is retrospective, NOT live
        kind_retro, op_retro, _ = classify_forecast_issuance(
            "2026-12-06", "2026-12-07", datetime(2026, 12, 8, 0, 10, tzinfo=WIB_OFFSET)
        )
        self.assertEqual(kind_retro, "retrospective")
        self.assertFalse(op_retro)

        # 05:59 WIB on 2026-02-20 with ref 2026-02-19 -> target 2026-02-20 is operational_live
        kind_ok, op_ok, _ = classify_forecast_issuance(
            "2026-02-19", "2026-02-20", datetime(2026, 2, 20, 5, 59, tzinfo=WIB_OFFSET)
        )
        self.assertEqual(kind_ok, "operational_live")
        self.assertTrue(op_ok)

        # 06:00 WIB on 2026-02-20 is late_after_cutoff and excluded from operational metrics
        kind_late, op_late, _ = classify_forecast_issuance(
            "2026-02-19", "2026-02-20", datetime(2026, 2, 20, 6, 0, tzinfo=WIB_OFFSET)
        )
        self.assertEqual(kind_late, "late_after_cutoff")
        self.assertFalse(op_late)

        # WIB date rollover check: 23:55 vs 00:05 WIB changes default_end_date
        before_midnight = datetime(2026, 12, 7, 23, 55, tzinfo=WIB_OFFSET)
        after_midnight = datetime(2026, 12, 8, 0, 5, tzinfo=WIB_OFFSET)
        self.assertEqual(default_end_date(before_midnight), date(2026, 12, 6))
        self.assertEqual(default_end_date(after_midnight), date(2026, 12, 7))

        # Late update at 10:00 WIB updates snapshot cleanly but does NOT emit operational_live forecast
        day1 = self.seed_max + timedelta(days=1)  # 2026-02-19
        late_day2 = datetime(2026, 2, 20, 10, 0, tzinfo=WIB_OFFSET)
        res_late = run_daily_update(
            runtime_dir=self.rdir,
            seed_csv=self.seed_csv,
            now_wib=late_day2,
            transport=lambda u, t: (200, {}, _hourly_fixture(day1, pm25_base=60.0)),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(res_late["status"], "updated")
        self.assertFalse(res_late["forecast"]["recorded"])
        self.assertEqual(res_late["forecast"]["forecast_kind"], "late_after_cutoff")
        self.assertEqual(summarize_forecast_ledger(self.rdir)["operational_issued_count"], 0)

    def test_legacy_ledger_migration_tags_retrospective_without_deletion(self):
        ledger_file = self.rdir / "forecasts" / "forecast_ledger.json"
        ledger_file.parent.mkdir(parents=True, exist_ok=True)
        legacy_entries = [
            {
                "forecast_id": "2026-12-06->2026-12-07#r1",
                "revision": 1,
                "issued_at": "2026-12-08T00:09:00+07:00",
                "reference_date": "2026-12-06",
                "target_date": "2026-12-07",
                "predicted_pm25": 76.6,
                "category": "Tidak Sehat",
                "data_version": "v_old",
                "model_sha256": "abc",
                "evaluation": None,
            }
        ]
        ledger_file.write_text(json.dumps(legacy_entries), encoding="utf-8")

        mig = migrate_forecast_ledger(runtime_dir=self.rdir)
        self.assertEqual(mig["migrated_count"], 1)
        tagged = load_forecast_ledger(self.rdir)
        self.assertEqual(len(tagged), 1)
        self.assertEqual(tagged[0]["forecast_kind"], "retrospective")
        self.assertFalse(tagged[0]["counts_for_operational_metrics"])
        self.assertEqual(tagged[0]["predicted_pm25"], 76.6)  # preserved untouched

        summary = summarize_forecast_ledger(self.rdir)
        self.assertEqual(summary["operational_issued_count"], 0)
        self.assertEqual(summary["non_operational_entries_count"], 1)
        self.assertIsNone(summary["operational_mean_abs_error"])

    def test_update_idempotency_archive_revision_and_reconciliation(self):
        day1 = self.seed_max + timedelta(days=1)  # 2026-02-19
        day2 = self.seed_max + timedelta(days=2)  # 2026-02-20
        day3 = self.seed_max + timedelta(days=3)  # 2026-02-21
        now_day2 = datetime(day2.year, day2.month, day2.day, 1, 0, tzinfo=WIB_OFFSET)

        res1 = run_daily_update(
            runtime_dir=self.rdir,
            seed_csv=self.seed_csv,
            now_wib=now_day2,
            transport=lambda u, t: (200, {}, _hourly_fixture(day1, pm25_base=60.0)),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(res1["status"], "updated")
        self.assertTrue(res1["forecast"]["recorded"])
        entry1 = res1["forecast"]["entry"]
        self.assertEqual(entry1["forecast_kind"], "operational_live")
        self.assertEqual(entry1["data_version"], res1["active_version"])
        self.assertEqual(entry1["model_sha256"], sha256_file(MODEL_PATH))

        # Repeat on same day -> no duplicate snapshot, no overwrite of r1
        res_repeat = run_daily_update(
            runtime_dir=self.rdir,
            seed_csv=self.seed_csv,
            now_wib=now_day2,
            transport=lambda u, t: (_ for _ in ()).throw(AssertionError("Should not fetch")),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(res_repeat["status"], "no_new_data")
        self.assertFalse(res_repeat["forecast"]["recorded"])

        # Next day arrives -> reconciles day1->day2 with exact source version
        now_day3 = datetime(day3.year, day3.month, day3.day, 1, 0, tzinfo=WIB_OFFSET)
        res2 = run_daily_update(
            runtime_dir=self.rdir,
            seed_csv=self.seed_csv,
            now_wib=now_day3,
            transport=lambda u, t: (200, {}, _hourly_fixture(day2, pm25_base=70.0)),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(res2["reconcile"]["evaluated_count"], 1)
        ledger2 = load_forecast_ledger(self.rdir)
        self.assertAlmostEqual(ledger2[0]["evaluation"]["actual_pm25"], 71.917, places=3)
        self.assertEqual(ledger2[0]["evaluation"]["actual_source_version"], res2["active_version"])

        # If a revised archive changes actual_pm25 for day2, keep original evaluation and log revision
        ptr = get_current_pointer(self.rdir)
        revised_df = clean(pd.read_csv(self.rdir / ptr["csv_path"], parse_dates=["date"]))
        revised_df.loc[revised_df["date"] == pd.Timestamp(day2), "pm2_5"] = 85.0
        rec_rev = reconcile_forecast_ledger(
            revised_df,
            data_version="v_revised_archive",
            data_sha256="revsha256",
            runtime_dir=self.rdir,
            now_wib=now_day3,
        )
        self.assertEqual(rec_rev["revision_events_count"], 1)
        ledger3 = load_forecast_ledger(self.rdir)
        self.assertAlmostEqual(ledger3[0]["evaluation"]["actual_pm25"], 71.917, places=3)
        self.assertEqual(len(ledger3[0]["evaluation_revisions"]), 1)
        self.assertEqual(ledger3[0]["evaluation_revisions"][0]["actual_source_version"], "v_revised_archive")
        self.assertAlmostEqual(ledger3[0]["evaluation_revisions"][0]["actual_pm25"], 85.0, places=3)

    def test_post_promote_ledger_failure_and_reload_failure_recovery(self):
        day1 = self.seed_max + timedelta(days=1)
        now_day2 = datetime(day1.year, day1.month, day1.day + 1, 1, 0, tzinfo=WIB_OFFSET)
        boot = bootstrap_runtime_store(seed_csv=self.seed_csv, runtime_dir=self.rdir)
        v0 = boot["version_id"]
        api_main.load()  # API starts serving v0

        # 1) Crash right after snapshot promotion BEFORE ledger write
        with self.assertRaisesRegex(RuntimeError, "simulated crash"):
            run_daily_update(
                runtime_dir=self.rdir,
                seed_csv=self.seed_csv,
                now_wib=now_day2,
                transport=lambda u, t: (200, {}, _hourly_fixture(day1, pm25_base=65.0)),
                sleep_fn=lambda _: None,
                post_promote_hook=lambda promo: (_ for _ in ()).throw(RuntimeError("simulated crash")),
            )
        promoted_ver = get_current_pointer(self.rdir)["version_id"]
        self.assertNotEqual(promoted_ver, v0)
        self.assertEqual(load_forecast_ledger(self.rdir), [])

        # Before API reload, disk is ahead of API RAM (v1 vs v0) -> health must clearly show out-of-sync!
        st_h, body_h = asyncio.run(_asgi_call("GET", "/health"))
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["api_served_data_version"], v0)
        self.assertEqual(body_h["disk_active_data_version"], promoted_ver)
        self.assertFalse(body_h["api_disk_in_sync"])

        # 2) Retry via no_new_data path recovers the missing ledger entry!
        retry_res = run_daily_update(
            runtime_dir=self.rdir,
            seed_csv=self.seed_csv,
            now_wib=now_day2,
            transport=lambda u, t: (_ for _ in ()).throw(AssertionError("Should not re-fetch")),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(retry_res["status"], "no_new_data")
        self.assertTrue(retry_res["forecast"]["recorded"])
        self.assertEqual(len(load_forecast_ledger(self.rdir)), 1)

        # 3) Reload failure keeps old API state, and successful /internal/reload restores sync
        os.environ["RELOAD_TOKEN"] = "internal-secret"
        ptr = get_current_pointer(self.rdir)
        csv_file = self.rdir / ptr["csv_path"]
        saved_csv = csv_file.read_bytes()
        try:
            csv_file.write_text("corrupted\n", encoding="utf-8")
            st_fail, body_fail = asyncio.run(
                _asgi_call("POST", "/internal/reload", headers={"X-Reload-Token": "internal-secret"})
            )
            self.assertEqual(st_fail, 500)
            self.assertIn("previous valid state kept active", body_fail["detail"])
            _, h_after_fail = asyncio.run(_asgi_call("GET", "/health"))
            self.assertEqual(h_after_fail["last_reload_status"], "failed")
            self.assertFalse(h_after_fail["api_disk_in_sync"])
        finally:
            csv_file.write_bytes(saved_csv)

        st_ok, body_ok = asyncio.run(
            _asgi_call("POST", "/internal/reload", headers={"X-Reload-Token": "internal-secret"})
        )
        self.assertEqual(st_ok, 200)
        self.assertEqual(body_ok["data_version"], promoted_ver)
        _, h_synced = asyncio.run(_asgi_call("GET", "/health"))
        self.assertTrue(h_synced["api_disk_in_sync"])
        self.assertEqual(h_synced["last_reload_status"], "ok")

    def test_dead_pid_lock_recovers_while_active_pid_lock_is_preserved(self):
        self.rdir.mkdir(parents=True, exist_ok=True)
        lock_path = self.rdir / "update.lock"
        lock_path.write_text(json.dumps({"pid": 999999, "acquired_at_wib": "2026-02-20T00:00:00+07:00"}))

        # Active PID check -> lock MUST NOT be deleted
        with self.assertRaises(RuntimeLockError):
            with acquire_update_lock(self.rdir, pid_alive_fn=lambda pid: True):
                pass
        self.assertTrue(lock_path.exists())

        # Dead PID check -> stale lock is safely recovered
        with acquire_update_lock(self.rdir, pid_alive_fn=lambda pid: False):
            meta = json.loads(lock_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["pid"], os.getpid())
        self.assertFalse(lock_path.exists())

    def test_demo_reload_button_and_internal_reload_separation(self):
        bootstrap_runtime_store(seed_csv=self.seed_csv, runtime_dir=self.rdir)
        os.environ["RELOAD_TOKEN"] = "vm-cron-secret"
        os.environ["PUBLIC_RELOAD_MODE"] = "demo"

        # Demo UI Reload Model button works without token in demo mode
        st_demo, body_demo = asyncio.run(_asgi_call("POST", "/reload"))
        self.assertEqual(st_demo, 200)
        self.assertEqual(body_demo["status"], "reloaded")

        # Internal automation endpoint ALWAYS requires token even in demo mode
        st_int_noauth, _ = asyncio.run(_asgi_call("POST", "/internal/reload"))
        self.assertEqual(st_int_noauth, 403)
        st_int_ok, _ = asyncio.run(
            _asgi_call("POST", "/internal/reload", headers={"X-Reload-Token": "vm-cron-secret"})
        )
        self.assertEqual(st_int_ok, 200)

        # Monitoring separates archive_recent_mae from operational_mean_abs_error
        st_mon, mon = asyncio.run(_asgi_call("GET", "/monitoring"))
        self.assertEqual(st_mon, 200)
        self.assertEqual(mon["input_window_days"], 30)
        self.assertEqual(mon["evaluation_pairs"], 29)
        self.assertEqual(mon["archive_recent_mae"], mon["recent_mae"])
        self.assertEqual(mon["operational_forecasts"]["operational_evaluated_count"], 0)
        self.assertIsNone(mon["operational_forecasts"]["operational_mean_abs_error"])
        self.assertEqual(mon["operational_forecasts"]["operational_evaluation_status"], "belum tersedia")

    def test_rollback_and_source_failure_preserve_integrity(self):
        day1 = self.seed_max + timedelta(days=1)
        now_day2 = datetime(day1.year, day1.month, day1.day + 1, 1, 0, tzinfo=WIB_OFFSET)
        boot = bootstrap_runtime_store(seed_csv=self.seed_csv, runtime_dir=self.rdir)
        v0 = boot["version_id"]

        upd = run_daily_update(
            runtime_dir=self.rdir,
            seed_csv=self.seed_csv,
            now_wib=now_day2,
            transport=lambda u, t: (200, {}, _hourly_fixture(day1)),
            sleep_fn=lambda _: None,
        )
        v1 = upd["active_version"]

        with self.assertRaises(RuntimeError):
            run_daily_update(
                runtime_dir=self.rdir,
                seed_csv=self.seed_csv,
                now_wib=now_day2 + timedelta(days=1),
                max_retries=1,
                transport=lambda u, t: (503, {}, b"down"),
                sleep_fn=lambda _: None,
            )
        self.assertEqual(get_current_pointer(self.rdir)["version_id"], v1)
        self.assertEqual(get_runtime_status(self.rdir)["last_update_status"], "failed_kept_active")

        rb = rollback_snapshot(runtime_dir=self.rdir)
        self.assertEqual(rb["active_version"], v0)
        self.assertEqual(get_current_pointer(self.rdir)["version_id"], v0)


if __name__ == "__main__":
    unittest.main()
