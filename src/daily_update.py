"""CLI for idempotent daily runtime updates, snapshots, ledger migration, and rollback."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from src.core import DATA_PATH
from src.runtime_store import (
    FORECAST_ISSUE_CUTOFF_HOUR_WIB,
    bootstrap_runtime_store,
    get_current_pointer,
    get_runtime_dir,
    get_runtime_status,
    migrate_forecast_ledger,
    rollback_snapshot,
    run_daily_update,
    summarize_forecast_ledger,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="JakartaAir runtime dataset & snapshot CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_boot = sub.add_parser("bootstrap", help="Seed runtime snapshot store from a CSV (no forecast issued).")
    p_boot.add_argument("--seed-csv", type=Path, default=DATA_PATH)
    p_boot.add_argument("--runtime-dir", type=Path, default=None)

    p_upd = sub.add_parser("update", help="Run idempotent daily Open-Meteo update.")
    p_upd.add_argument("--seed-csv", type=Path, default=DATA_PATH)
    p_upd.add_argument("--runtime-dir", type=Path, default=None)
    p_upd.add_argument("--end-date", default=None, help="Optional YYYY-MM-DD (< today WIB)")
    p_upd.add_argument("--allow-revision", action="store_true")
    p_upd.add_argument("--cutoff-hour", type=int, default=FORECAST_ISSUE_CUTOFF_HOUR_WIB)

    p_rb = sub.add_parser("rollback", help="Roll back active snapshot to previous valid version.")
    p_rb.add_argument("--to-version", default=None)
    p_rb.add_argument("--runtime-dir", type=Path, default=None)

    p_mig = sub.add_parser("migrate-ledger", help="Tag legacy ledger rows non-destructively.")
    p_mig.add_argument("--runtime-dir", type=Path, default=None)
    p_mig.add_argument("--cutoff-hour", type=int, default=FORECAST_ISSUE_CUTOFF_HOUR_WIB)

    p_st = sub.add_parser("status", help="Show active snapshot, last update status, and ledger summary.")
    p_st.add_argument("--runtime-dir", type=Path, default=None)

    args = parser.parse_args()
    rdir = get_runtime_dir(args.runtime_dir)

    if args.command == "bootstrap":
        res = bootstrap_runtime_store(seed_csv=args.seed_csv, runtime_dir=rdir)
    elif args.command == "update":
        end_d = date.fromisoformat(args.end_date) if args.end_date else None
        res = run_daily_update(
            runtime_dir=rdir,
            seed_csv=args.seed_csv,
            end_date_override=end_d,
            allow_forecast_revision=args.allow_revision,
            forecast_cutoff_hour=args.cutoff_hour,
        )
    elif args.command == "rollback":
        res = rollback_snapshot(target_version=args.to_version, runtime_dir=rdir)
    elif args.command == "migrate-ledger":
        res = migrate_forecast_ledger(runtime_dir=rdir, cutoff_hour=args.cutoff_hour)
    else:
        res = {
            "runtime_dir": str(rdir),
            "current": get_current_pointer(rdir),
            "status": get_runtime_status(rdir),
            "forecasts": summarize_forecast_ledger(rdir),
        }

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
