"""Standalone script to execute live A-Share 5-Sector 28-Stock Multi-Modal PIT RSI backtest via AkShare."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finrsi.real_market import run_real_ashare_experiment  # noqa: E402


if __name__ == "__main__":
    out = run_real_ashare_experiment(
        start_date="20240101",
        end_date="20261225",
        output_dir=ROOT / "artifacts",
    )
    store = out["store"]
    n_fil = sum(len(v) for v in store._filings_by_symbol.values())
    n_ev = sum(len(v) for v in store._events_by_symbol.values())
    n_bars = sum(len(v) for v in store._bars_by_symbol.values())
    print(f"[Real-PIT] Loaded {len(store._bars_by_symbol)} stocks | {n_bars} bars | {n_fil} CNINFO-gated filings | {n_ev} PIT events")
    print(out["markdown"])
