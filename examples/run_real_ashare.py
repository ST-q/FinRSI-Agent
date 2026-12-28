"""Standalone script to execute live A-Share 4-Sector Point-in-Time RSI backtest via AkShare."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finrsi.real_market import run_real_ashare_experiment  # noqa: E402


if __name__ == "__main__":
    out = run_real_ashare_experiment(
        start_date="20240101",
        end_date="20251231",
        output_dir=ROOT / "artifacts",
    )
    print(out["markdown"])
