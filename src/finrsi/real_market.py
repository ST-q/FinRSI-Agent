"""Real A-Share Multi-Sector Point-in-Time Backtest & Controlled RSI Runner via AkShare."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
from typing import Any

import numpy as np

from finrsi.ablation import ABLATION_CONFIGS, format_markdown_report, run_single_variant
from finrsi.pit_data import (
    PITSnapshotStore,
    load_ashare_bars_via_akshare,
)
from finrsi.schemas import FinancialFiling, MarketBar, NewsEvent, PITTaskSample, SectorType


DEFAULT_REAL_POOL: list[tuple[str, SectorType]] = [
    ("002371.SZ", "tech_semiconductor"),  # 北方华创
    ("603501.SH", "tech_semiconductor"),  # 韦尔股份
    ("603986.SH", "tech_semiconductor"),  # 兆易创新
    ("300750.SZ", "new_energy"),          # 宁德时代
    ("002594.SZ", "new_energy"),          # 比亚迪
    ("601012.SH", "new_energy"),          # 隆基绿能
    ("600276.SH", "biopharma"),           # 恒瑞医药
    ("300760.SZ", "biopharma"),           # 迈瑞医疗
    ("000661.SZ", "biopharma"),           # 长春高新
    ("600519.SH", "consumer_staples"),    # 贵州茅台
    ("000858.SZ", "consumer_staples"),    # 五粮液
    ("600887.SH", "consumer_staples"),    # 伊利股份
]


def build_real_ashare_pit_store(
    pool: list[tuple[str, SectorType]] | None = None,
    start_date: str = "20240101",
    end_date: str = "20251231",
) -> PITSnapshotStore:
    """Fetches real A-share daily OHLCV bars via AkShare and constructs purged 5-day PIT tasks."""
    selected = pool or DEFAULT_REAL_POOL
    bars_by_sym: dict[str, list[MarketBar]] = {}
    date_sets: list[set[str]] = []

    for sym, sec in selected:
        sym_bars = load_ashare_bars_via_akshare(
            symbol=sym, sector=sec, start_date=start_date, end_date=end_date
        )
        if len(sym_bars) >= 120:
            bars_by_sym[sym] = sym_bars
            date_sets.append({b.trade_date for b in sym_bars})

    if len(bars_by_sym) < 4:
        raise RuntimeError(f"Insufficient symbols loaded from AkShare (got {len(bars_by_sym)}).")

    common_dates = sorted(set.intersection(*date_sets))
    if len(common_dates) < 130:
        raise RuntimeError(f"Insufficient common trading dates ({len(common_dates)} < 130).")

    # Compute cross-sectional equal-weighted daily market return strictly per date
    aligned_bars: dict[str, list[MarketBar]] = {s: [] for s in bars_by_sym}
    daily_rets_by_sym: dict[str, np.ndarray] = {}

    for sym, raw_bars in bars_by_sym.items():
        b_map = {b.trade_date: b for b in raw_bars}
        ordered = [b_map[d] for d in common_dates]
        closes = np.array([b.close for b in ordered], dtype=np.float64)
        rets = np.zeros(len(closes), dtype=np.float64)
        rets[1:] = np.diff(closes) / np.maximum(closes[:-1], 1e-8)
        daily_rets_by_sym[sym] = rets
        aligned_bars[sym] = ordered

    mkt_ret_vec = np.mean(np.vstack(list(daily_rets_by_sym.values())), axis=0)
    all_bars: list[MarketBar] = []
    excess_by_sym: dict[str, np.ndarray] = {}

    for sym, ordered in aligned_bars.items():
        excess_by_sym[sym] = daily_rets_by_sym[sym] - mkt_ret_vec
        for idx, b in enumerate(ordered):
            all_bars.append(b.model_copy(update={"market_return": round(float(mkt_ret_vec[idx]), 6)}))

    n_days = len(common_dates)
    # Chronological 5-day non-overlapping schedule across real trading days
    usable_indices = list(range(30, n_days - 6, 5))
    n_u = len(usable_indices)
    r1_end = max(3, int(n_u * 0.18))
    r2_end = max(r1_end + 3, int(n_u * 0.36))
    r3_end = max(r2_end + 3, int(n_u * 0.54))
    val_end = max(r3_end + 4, int(n_u * 0.74))

    tasks: list[PITTaskSample] = []
    ground_truth: dict[str, float] = {}
    realized_at: dict[str, datetime] = {}

    sym_sector = dict(selected)
    for pos, d_idx in enumerate(usable_indices):
        if pos < r1_end:
            split_name, round_num = "evolution", 1
        elif pos < r2_end:
            split_name, round_num = "evolution", 2
        elif pos < r3_end:
            split_name, round_num = "evolution", 3
        elif pos < val_end:
            split_name, round_num = "validation", 0
        else:
            split_name, round_num = "held_out", 0

        d_str = common_dates[d_idx]
        decision_ts = datetime.fromisoformat(f"{d_str}T15:00:00")
        realize_ts = datetime.fromisoformat(f"{common_dates[d_idx + 5]}T15:00:00")

        # Classify realized historical regime strictly for post-hoc breakdown reporting
        trail_mkt = float(np.sum(mkt_ret_vec[max(0, d_idx - 10) : d_idx + 1]))
        trail_vol = float(np.std(mkt_ret_vec[max(0, d_idx - 10) : d_idx + 1]))
        if trail_mkt <= -0.012 or trail_vol >= 0.015:
            reg = "bear_drawdown"
        elif trail_mkt >= 0.012:
            reg = "bull_growth"
        else:
            reg = "sideways_rotation"

        for sym in aligned_bars:
            tid = f"real_{split_name}_{d_str}_{sym}"
            fwd_5d = float(np.sum(excess_by_sym[sym][d_idx + 1 : d_idx + 6]))
            tasks.append(
                PITTaskSample(
                    task_id=tid,
                    symbol=sym,
                    sector=sym_sector[sym],
                    trade_date=d_str,
                    decision_timestamp=decision_ts,
                    horizon_days=5,
                    split=split_name,  # type: ignore[arg-type]
                    evolution_round=round_num,
                    regime_tag=reg,  # type: ignore[arg-type]
                )
            )
            ground_truth[tid] = round(fwd_5d, 6)
            realized_at[tid] = realize_ts

    return PITSnapshotStore(
        bars=all_bars,
        filings=[],
        events=[],
        tasks=tasks,
        ground_truth_returns=ground_truth,
        horizon_realized_at=realized_at,
    )


def run_real_ashare_experiment(
    start_date: str = "20240101",
    end_date: str = "20251231",
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    base_store = build_real_ashare_pit_store(start_date=start_date, end_date=end_date)
    results: list[dict[str, Any]] = []
    for name, cfg in ABLATION_CONFIGS:
        # Clone clean audit log per variant
        base_store.audit_log.entries.clear()
        res = run_single_variant(name=name, cfg=cfg, store=base_store)
        results.append(res)

    md = format_markdown_report(results, seed=2027).replace(
        "Seed=2027", f"Real A-Share AkShare {start_date}~{end_date}"
    )
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "real_ashare_results.json").write_text(
            json.dumps({"start_date": start_date, "end_date": end_date, "results": results}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (out / "real_ashare_report.md").write_text(md, encoding="utf-8")
    return {"results": results, "markdown": md}
