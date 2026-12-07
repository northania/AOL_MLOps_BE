"""Offline unit tests for Open-Meteo CAMS fetcher and candidate merge logic."""

from __future__ import annotations

import unittest
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from src.fetch_openmeteo import (
    EXPECTED_UNITS,
    EXPECTED_UTC_OFFSET_SECONDS,
    VARIABLES,
    WIB_OFFSET,
    default_end_date,
    fetch_with_retry,
    iter_month_ranges,
    merge_candidate_dataset,
    validate_and_aggregate_hourly,
    validate_requested_range,
)


def _make_hourly_payload(
    start_day: date,
    num_days: int,
    hours_override: list[str] | None = None,
    utc_offset: int = EXPECTED_UTC_OFFSET_SECONDS,
    drop_last_hours: int = 0,
    nan_at: tuple[str, int] | None = None,
) -> dict:
    times: list[str] = []
    if hours_override is not None:
        times = list(hours_override)
    else:
        for d in range(num_days):
            cur = start_day + timedelta(days=d)
            for h in range(24):
                times.append(f"{cur.isoformat()}T{h:02d}:00")
        if drop_last_hours > 0:
            times = times[:-drop_last_hours]

    n = len(times)
    hourly: dict = {"time": times}
    for idx, col in enumerate(VARIABLES):
        vals: list[float | None] = [float(10 + idx + (i % 24)) for i in range(n)]
        if nan_at and nan_at[0] == col:
            vals[nan_at[1]] = None
        hourly[col] = vals

    return {
        "utc_offset_seconds": utc_offset,
        "hourly_units": dict(EXPECTED_UNITS),
        "hourly": hourly,
    }


class TestOpenMeteoBackfill(unittest.TestCase):
    NOW_WIB = datetime(2026, 12, 7, 23, 30, tzinfo=WIB_OFFSET)

    def test_default_end_date_and_month_chunking(self):
        self.assertEqual(default_end_date(self.NOW_WIB), date(2026, 12, 6))
        chunks = iter_month_ranges(date(2026, 2, 19), date(2026, 4, 5))
        self.assertEqual(
            chunks,
            [
                (date(2026, 2, 19), date(2026, 2, 28)),
                (date(2026, 3, 1), date(2026, 3, 31)),
                (date(2026, 4, 1), date(2026, 4, 5)),
            ],
        )

    def test_hourly_to_daily_aggregation(self):
        payload = _make_hourly_payload(date(2026, 12, 5), 2)
        daily, stats = validate_and_aggregate_hourly(
            payload, date(2026, 12, 5), date(2026, 12, 6), now_wib=self.NOW_WIB
        )
        self.assertEqual(stats["hourly_rows"], 48)
        self.assertEqual(stats["daily_rows"], 2)
        self.assertEqual(daily["date"].tolist(), ["2026-12-05", "2026-12-06"])
        # pm2_5 has idx=1 -> values 11 + (0..23) -> mean = 11 + 11.5 = 22.5
        self.assertAlmostEqual(daily.loc[0, "pm2_5"], 22.5, places=6)

    def test_rejects_duplicate_timestamps_even_with_24_rows(self):
        # 24 rows total, but 01:00 duplicated and 23:00 missing
        hours = [f"2026-12-06T{h:02d}:00" for h in range(23)]
        hours.insert(2, "2026-12-06T01:00")
        self.assertEqual(len(hours), 24)
        payload = _make_hourly_payload(date(2026, 12, 6), 1, hours_override=hours)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_and_aggregate_hourly(
                payload, date(2026, 12, 6), date(2026, 12, 6), now_wib=self.NOW_WIB
            )

    def test_rejects_out_of_order_timestamps(self):
        hours = [f"2026-12-06T{h:02d}:00" for h in range(24)]
        hours[5], hours[6] = hours[6], hours[5]
        payload = _make_hourly_payload(date(2026, 12, 6), 1, hours_override=hours)
        with self.assertRaisesRegex(ValueError, "not strictly increasing"):
            validate_and_aggregate_hourly(
                payload, date(2026, 12, 6), date(2026, 12, 6), now_wib=self.NOW_WIB
            )

    def test_rejects_partial_day(self):
        payload = _make_hourly_payload(date(2026, 12, 6), 1, drop_last_hours=1)
        with self.assertRaisesRegex(ValueError, "Incomplete/invalid hours"):
            validate_and_aggregate_hourly(
                payload, date(2026, 12, 6), date(2026, 12, 6), now_wib=self.NOW_WIB
            )

    def test_rejects_current_and_future_dates(self):
        with self.assertRaisesRegex(ValueError, "strictly before today WIB"):
            validate_requested_range(date(2026, 12, 1), date(2026, 12, 7), now_wib=self.NOW_WIB)

        with self.assertRaisesRegex(ValueError, "strictly before today WIB"):
            validate_requested_range(date(2026, 12, 1), date(2026, 12, 8), now_wib=self.NOW_WIB)

        payload_today = _make_hourly_payload(date(2026, 12, 7), 1)
        with self.assertRaisesRegex(ValueError, "current/future WIB"):
            validate_and_aggregate_hourly(
                payload_today, date(2026, 12, 7), date(2026, 12, 7), now_wib=self.NOW_WIB
            )

    def test_rejects_missing_values_and_wrong_timezone(self):
        payload_nan = _make_hourly_payload(date(2026, 12, 6), 1, nan_at=("pm2_5", 4))
        with self.assertRaisesRegex(ValueError, "Non-finite or missing"):
            validate_and_aggregate_hourly(
                payload_nan, date(2026, 12, 6), date(2026, 12, 6), now_wib=self.NOW_WIB
            )

        payload_utc = _make_hourly_payload(date(2026, 12, 6), 1, utc_offset=0)
        with self.assertRaisesRegex(ValueError, "utc_offset_seconds"):
            validate_and_aggregate_hourly(
                payload_utc, date(2026, 12, 6), date(2026, 12, 6), now_wib=self.NOW_WIB
            )

    def test_retry_honors_retry_after_and_respects_limit(self):
        sleeps: list[float] = []
        calls = 0

        def flaky_transport(url: str, timeout: float):
            nonlocal calls
            calls += 1
            if calls == 1:
                return 429, {"Retry-After": "3"}, b"rate limited"
            if calls == 2:
                return 503, {}, b"temporary unavailable"
            return 200, {}, b'{"ok": true}'

        data, attempts = fetch_with_retry(
            "https://example.test",
            max_retries=3,
            backoff_base=0.5,
            transport=flaky_transport,
            sleep_fn=sleeps.append,
        )
        self.assertEqual(data, {"ok": True})
        self.assertEqual(attempts, 3)
        self.assertEqual(sleeps, [3.0, 1.0])

        # Exhausts retries cleanly
        sleeps2: list[float] = []

        def always_fail(url: str, timeout: float):
            return 503, {"Retry-After": "2"}, b"down"

        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            fetch_with_retry(
                "https://example.test",
                max_retries=2,
                transport=always_fail,
                sleep_fn=sleeps2.append,
            )
        self.assertEqual(sleeps2, [2.0, 2.0])

    def test_overlap_merge_preserves_old_cutoff_and_is_idempotent(self):
        cols = ["date"] + VARIABLES
        old_df = pd.DataFrame(
            [
                ["2026-02-17"] + [42.0] * len(VARIABLES),
                ["2026-02-18"] + [55.0] * len(VARIABLES),
            ],
            columns=cols,
        )
        new_df = pd.DataFrame(
            [
                # Overlap with 2026-02-18 has different values — must NOT overwrite old_df
                ["2026-02-18"] + [99.0] * len(VARIABLES),
                ["2026-02-19"] + [56.0] * len(VARIABLES),
                ["2026-02-20"] + [39.0] * len(VARIABLES),
            ],
            columns=cols,
        )
        merged_once, info = merge_candidate_dataset(old_df, new_df, historical_cutoff="2026-02-18")
        self.assertEqual(info["overlap_dates_ignored_from_backfill"], ["2026-02-18"])
        self.assertEqual(merged_once["date"].tolist(), ["2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20"])
        self.assertEqual(merged_once.loc[merged_once["date"] == "2026-02-18", "pm2_5"].iloc[0], 55.0)

        # Re-running merge on already-merged dataset must NOT duplicate dates
        merged_twice, _ = merge_candidate_dataset(merged_once, new_df, historical_cutoff="2026-02-18")
        self.assertEqual(len(merged_twice), 4)
        self.assertTrue(merged_twice["date"].is_unique)
        pd.testing.assert_frame_equal(merged_once, merged_twice)


if __name__ == "__main__":
    unittest.main()
