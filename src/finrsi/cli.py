"""CLI Entrypoint for FinRSI-Agent reproducible ablation benchmark, real A-share AkShare run, and PIT audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finrsi.ablation import run_ablation_suite
from finrsi.pit_data import build_canonical_openworld_dataset
from finrsi.real_market import run_real_ashare_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="finrsi",
        description="FinRSI-Agent: Point-in-Time Stock Research Agent & Validation-Gated RSI Harness",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run-ablation", help="Run 3-round RSI evolution and 5-way ablation benchmark")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--output-dir", type=str, default="artifacts")

    p_real = sub.add_parser("run-akshare", help="Run PIT RSI benchmark on live A-share history via AkShare")
    p_real.add_argument("--start-date", type=str, default="20240101")
    p_real.add_argument("--end-date", type=str, default="20251231")
    p_real.add_argument("--output-dir", type=str, default="artifacts")

    p_audit = sub.add_parser("audit-pit", help="Verify strict Point-in-Time zero-leakage guarantees")
    p_audit.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "run-ablation":
        out = run_ablation_suite(seed=args.seed, output_dir=Path(args.output_dir))
        print(out["markdown"])
        print(f"[FinRSI] Saved reproducible artifacts to: {Path(args.output_dir).resolve()}")
    elif args.command == "run-akshare":
        out = run_real_ashare_experiment(
            start_date=args.start_date,
            end_date=args.end_date,
            output_dir=Path(args.output_dir),
        )
        print(out["markdown"])
    elif args.command == "audit-pit":
        store = build_canonical_openworld_dataset(seed=args.seed)
        sample_tasks = store.tasks_by_split("held_out")[:10]
        for t in sample_tasks:
            store.get_bars(t.symbol, as_of=t.decision_timestamp)
            store.get_filings(t.symbol, as_of=t.decision_timestamp)
            store.get_events(t.symbol, as_of=t.decision_timestamp)
        summary = store.audit_log.assert_zero_leakage()
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
