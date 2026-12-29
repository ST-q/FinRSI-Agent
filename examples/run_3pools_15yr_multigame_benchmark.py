"""Executes the 15-Year (2012-2021 10Y Train + 2022-2026 5Y OOS) x 3-Universe (CSI300/CSI500/CSI2000) x 3-Frequency Benchmark.

Evaluates 837,839 real daily causal HFQ bars across 298 stratified constituents of CSI 300, CSI 500, and CSI 2000
over High-Frequency (2D T+1 Microstructure Game), Mid-Frequency (5D Swing/Crowding Game), and Low-Frequency (20D Institutional Game).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finrsi.llm_client import OpenAICompatibleLLMClient  # noqa: E402
from finrsi.multiscale_evolution import (  # noqa: E402
    prepare_universe_tensor,
    run_pool_horizon_experiment,
)


def _load_key(token_file: str | None) -> str:
    if token_file and Path(token_file).exists():
        obj = json.loads(Path(token_file).read_text(encoding="utf-8"))
        return str(obj.get("token") or obj.get("access_token") or obj.get("sdk_token") or "")
    return os.getenv("MODELSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY") or ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-file", type=str, default=None)
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B")
    args = parser.parse_args()

    npz_path = ROOT / "data" / "cache" / "ashare_3pools_100each_2011_2026_hfq.npz"
    meta_path = ROOT / "data" / "cache" / "ashare_3pools_100each_2011_2026_meta.json"
    if not npz_path.exists():
        raise FileNotFoundError(f"Run examples/fetch_3pools_15yr.py first: missing {npz_path}")

    npz_data = np.load(npz_path, allow_pickle=False)
    meta_info = json.loads(meta_path.read_text(encoding="utf-8"))

    api_key = _load_key(args.token_file)
    llm_client = OpenAICompatibleLLMClient(api_key=api_key, model=args.model) if api_key else None

    # Load verified Qwen4-35B-A3B evolution events cache if already recorded so re-runs don't burn API quota
    prev_ms_file = ROOT / "artifacts" / "multiscale_3pools_15yr.json"
    qwen_cache_by_cell: dict[tuple[str, str], dict[str, dict]] = {}
    if prev_ms_file.exists():
        try:
            prev_payload = json.loads(prev_ms_file.read_text(encoding="utf-8"))
            for pc in prev_payload.get("cells", []):
                qr = next((r for r in pc.get("results", []) if "LiveQwen4" in r.get("variant", "")), None)
                if qr and qr.get("evolution_events"):
                    qwen_cache_by_cell[(pc["pool_name"], pc["horizon_tag"])] = {
                        str(ev["date"])[:4]: ev for ev in qr["evolution_events"] if ev.get("ast_expr")
                    }
        except Exception:
            pass

    pool_configs = [
        ("CSI300", "沪深300 (大盘蓝筹机构博弈池)", 8.0),
        ("CSI500", "中证500 (中盘景气轮动博弈池)", 10.0),
        ("CSI2000", "中证2000 (小微盘高换手微观博弈池)", 14.0),
    ]
    horizon_configs = [
        (2, "HF_2D (高频 2日 T+1 微观博弈)"),
        (5, "MF_5D (中频 5日 波段拥挤博弈)"),
        (20, "LF_20D (低频 20日 机构趋势配置博弈)"),
    ]

    all_cells: list[dict] = []
    md_lines = [
        "# FinEvo 15-Year (2012–2021 10Y Train → 2022–2026 5Y OOS) Multi-Universe × Multi-Frequency Game Benchmark",
        "",
        f"- **Data Scale**: **298 Stratified A-Share Constituents (`沪深300` + `中证500` + `中证2000`) × 3,797 Trading Days = 837,839 Real Causal `HFQ` (`后复权`) Daily Bars** (`0` look-ahead leakage, dynamic 60d post-IPO + suspension + `±9.7%` limit-lock execution filters).",
        f"- **Chronological Protocol**: **10-Year Training & Evolutionary Warmup (`2012-01-04 ~ 2021-12-31`)** → **5-Year Out-of-Sample Continual Backtest (`2022-01-04 ~ 2026-12-25`)**.",
        "",
    ]

    t_start = time.perf_counter()
    for pool_code, pool_title, base_cost_bps in pool_configs:
        t_p = time.perf_counter()
        ut = prepare_universe_tensor(npz_data, pool_code)
        print(f"[Prepared {pool_code}] 18 multi-scale factors extracted in {time.perf_counter()-t_p:.2f}s", flush=True)

        for h_days, h_title in horizon_configs:
            t_c = time.perf_counter()
            cell = run_pool_horizon_experiment(
                ut=ut,
                horizon_days=h_days,
                horizon_tag=h_title,
                cost_bps=base_cost_bps,
                llm_client=llm_client,
                cached_qwen_events=qwen_cache_by_cell.get((pool_code, h_title)),
            )
            cell["pool_title"] = pool_title
            all_cells.append(cell)
            best_r = max(cell["results"], key=lambda r: r["oos_metrics"]["rank_ic_mean"])
            bm = best_r["oos_metrics"]
            print(
                f"  -> [{pool_code} | {h_title}] ({time.perf_counter()-t_c:.1f}s) "
                f"Best={best_r['variant']} RankIC={bm['rank_ic_mean']:+.4f} (NW t={bm['nw_t_stat_rank_ic']:+.2f}), "
                f"Q-Mono={bm['quantile_monotonicity']:+.2f}, LO-Excess={bm['long_only_excess_ann_ret']:+.2%} (IR={bm['long_only_ir']:+.2f}), "
                f"L/S Sharpe={bm['sharpe_ratio']:+.2f}",
                flush=True,
            )

            md_lines.append(f"## {pool_title} × {h_title} (10Y Train 2012–2021 → 5Y OOS 2022–2026)")
            md_lines.append("")
            md_lines.append(
                "| Method / Variant | Deploy Mode | 5Y OOS RankIC | RankIC IR | NW t-Stat | Q-Mono | Q5-Q1 Spread | Qlib Long-Only Excess | Long-Only IR | L/S Sharpe | PSR | Max DD | 2022 IC | 2023 IC | 2024 IC | 2025 IC | 2026 IC |"
            )
            md_lines.append(
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
            )
            for r in cell["results"]:
                m = r["oos_metrics"]
                yr = m["yearly_2022_2026"]
                md_lines.append(
                    f"| **{r['variant']}** | {r['deploy_mode']} | **{m['rank_ic_mean']:+.4f}** | {m['rank_ic_ir']:+.2f} | "
                    f"**{m['nw_t_stat_rank_ic']:+.2f}** | {m['quantile_monotonicity']:+.2f} | {m['q5_q1_spread_ann']:+.2%} | "
                    f"**{m['long_only_excess_ann_ret']:+.2%}** | {m['long_only_ir']:+.2f} | **{m['sharpe_ratio']:+.2f}** | "
                    f"{m['probabilistic_sharpe_ratio']:.1%} | {m['max_drawdown']:.2%} | "
                    f"{yr['2022']['rank_ic']:+.3f} | {yr['2023']['rank_ic']:+.3f} | {yr['2024']['rank_ic']:+.3f} | "
                    f"{yr['2025']['rank_ic']:+.3f} | {yr['2026']['rank_ic']:+.3f} |"
                )
            md_lines.append("")

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    payload = {
        "title": "FinEvo 15-Year (2012-2026) 3-Universe (CSI300/CSI500/CSI2000) x 3-Frequency Game Benchmark",
        "total_stocks": sum(p["stock_count"] for p in meta_info["pools"].values()),
        "total_daily_hfq_bars": sum(p["total_daily_bars"] for p in meta_info["pools"].values()),
        "trading_days": meta_info["n_days"],
        "train_window": "2012-01-04 ~ 2021-12-31 (10 Years)",
        "oos_window": "2022-01-04 ~ 2026-12-25 (5 Years)",
        "llm_model": args.model if api_key else "None",
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "cells": all_cells,
    }
    (artifacts / "multiscale_3pools_15yr.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_text = "\n".join(md_lines) + "\n"
    (artifacts / "multiscale_3pools_15yr.md").write_text(md_text, encoding="utf-8")
    print(f"\n[All 9 Universe x Horizon 15-Year Experiments Completed in {payload['elapsed_sec']}s]")


if __name__ == "__main__":
    main()
