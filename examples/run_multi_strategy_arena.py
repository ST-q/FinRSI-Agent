"""Runs the 8-Strategy Concurrent RSI Optimization Arena on both Canonical 24-Stock and Real 28-Stock A-Share PIT Benchmarks."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finrsi.ablation import ABLATION_CONFIGS, run_single_variant  # noqa: E402
from finrsi.multi_strategy import run_multi_strategy_arena  # noqa: E402
from finrsi.pit_data import build_canonical_openworld_dataset  # noqa: E402
from finrsi.real_market import build_real_ashare_pit_store  # noqa: E402


def main() -> None:
    artifacts = ROOT / "artifacts"

    # 1. Real 5-Sector 28-Stock 3-Year (2024-2026) Multi-Modal A-Share PIT Benchmark
    real_store = build_real_ashare_pit_store(start_date="20240101", end_date="20261225")
    real_baselines = []
    for name, cfg in ABLATION_CONFIGS:
        real_store.audit_log.entries.clear()
        real_baselines.append(run_single_variant(name=name, cfg=cfg, store=real_store))

    real_arena = run_multi_strategy_arena(
        store=real_store,
        benchmark_label="Real A-Share 5-Sector 28-Stock Multi-Modal PIT (2024-2026)",
        baseline_results=real_baselines,
        output_json=artifacts / "real_ashare_28_arena.json",
        output_md=artifacts / "real_ashare_28_arena.md",
    )
    print(real_arena["markdown"])

    # 2. Canonical 4-Sector 24-Stock Multi-Regime Benchmark
    syn_store = build_canonical_openworld_dataset(seed=42)
    syn_baselines = []
    for name, cfg in ABLATION_CONFIGS:
        syn_store.audit_log.entries.clear()
        syn_baselines.append(run_single_variant(name=name, cfg=cfg, store=syn_store))

    syn_arena = run_multi_strategy_arena(
        store=syn_store,
        benchmark_label="Canonical 4-Sector 24-Stock Multi-Regime PIT (Seed=42)",
        baseline_results=syn_baselines,
        output_json=artifacts / "canonical_24_arena.json",
        output_md=artifacts / "canonical_24_arena.md",
    )
    print(syn_arena["markdown"])


if __name__ == "__main__":
    main()
