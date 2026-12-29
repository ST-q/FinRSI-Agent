"""Strict Point-in-Time (PIT) Anti-Lookahead Data Pipeline, Audit Logger, and AkShare Adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from finrsi.schemas import (
    FinancialFiling,
    MarketBar,
    NewsEvent,
    PITTaskSample,
    RegimeType,
    SectorType,
)


class LookaheadViolationError(RuntimeError):
    """Raised whenever an agent or evaluator requests data published after the PIT cutoff."""


@dataclass
class AuditLogEntry:
    caller: str
    source_type: str
    symbol: str
    as_of: datetime
    returned_count: int
    max_published_at: datetime | None


@dataclass
class RetrievalAuditLog:
    entries: list[AuditLogEntry] = field(default_factory=list)
    blocked_attempts: int = 0

    def record(
        self,
        caller: str,
        source_type: str,
        symbol: str,
        as_of: datetime,
        returned_timestamps: list[datetime],
    ) -> None:
        max_ts = max(returned_timestamps) if returned_timestamps else None
        if max_ts is not None and max_ts > as_of:
            self.blocked_attempts += 1
            raise LookaheadViolationError(
                f"PIT violation in {source_type} for {symbol}: record timestamp {max_ts} > cutoff {as_of}"
            )
        self.entries.append(
            AuditLogEntry(
                caller=caller,
                source_type=source_type,
                symbol=symbol,
                as_of=as_of,
                returned_count=len(returned_timestamps),
                max_published_at=max_ts,
            )
        )

    def assert_zero_leakage(self) -> dict[str, Any]:
        violations = [
            e
            for e in self.entries
            if e.max_published_at is not None and e.max_published_at > e.as_of
        ]
        if violations:
            raise LookaheadViolationError(f"Detected {len(violations)} PIT audit violations!")
        return {
            "total_queries": len(self.entries),
            "blocked_attempts": self.blocked_attempts,
            "verified_leakage_count": len(violations),
        }


class PITSnapshotStore:
    """Enforces strict temporal boundaries across bars, financial disclosures, and news events.

    Forward return labels are isolated in a private ground-truth mapping that can ONLY be accessed
    by the post-horizon evaluator or for completed historical tasks whose realization horizon
    (`decision_timestamp + horizon_days`) is strictly in the past relative to the evolution clock.
    """

    def __init__(
        self,
        bars: list[MarketBar],
        filings: list[FinancialFiling],
        events: list[NewsEvent],
        tasks: list[PITTaskSample],
        ground_truth_returns: dict[str, float],
        horizon_realized_at: dict[str, datetime],
    ) -> None:
        self._bars_by_symbol: dict[str, list[MarketBar]] = {}
        self._records_by_id: dict[str, MarketBar | FinancialFiling | NewsEvent] = {}
        for bar in bars:
            # Strip any accidental target field before storing in PIT-accessible bars
            clean_bar = bar.model_copy(update={"forward_5d_excess_return": None})
            self._bars_by_symbol.setdefault(bar.symbol, []).append(clean_bar)
            self._records_by_id[bar.record_id] = clean_bar
        for sym in self._bars_by_symbol:
            self._bars_by_symbol[sym].sort(key=lambda b: b.published_at)

        self._filings_by_symbol: dict[str, list[FinancialFiling]] = {}
        for fil in filings:
            self._filings_by_symbol.setdefault(fil.symbol, []).append(fil)
            self._records_by_id[fil.record_id] = fil
        for sym in self._filings_by_symbol:
            self._filings_by_symbol[sym].sort(key=lambda f: f.published_at)

        self._events_by_symbol: dict[str, list[NewsEvent]] = {}
        for ev in events:
            self._events_by_symbol.setdefault(ev.symbol, []).append(ev)
            self._records_by_id[ev.record_id] = ev
        for sym in self._events_by_symbol:
            self._events_by_symbol[sym].sort(key=lambda e: e.published_at)

        self.tasks = sorted(tasks, key=lambda t: (t.decision_timestamp, t.symbol))
        self._ground_truth_returns = dict(ground_truth_returns)
        self._horizon_realized_at = dict(horizon_realized_at)
        self.audit_log = RetrievalAuditLog()

    def get_bars(
        self,
        symbol: str,
        as_of: datetime,
        lookback: int = 30,
        caller: str = "agent",
    ) -> list[MarketBar]:
        eligible = [
            b for b in self._bars_by_symbol.get(symbol, []) if b.published_at <= as_of
        ]
        sliced = eligible[-lookback:] if lookback > 0 else eligible
        self.audit_log.record(
            caller=caller,
            source_type="market_bar",
            symbol=symbol,
            as_of=as_of,
            returned_timestamps=[b.published_at for b in sliced],
        )
        return sliced

    def get_filings(
        self,
        symbol: str,
        as_of: datetime,
        lookback: int = 4,
        caller: str = "agent",
    ) -> list[FinancialFiling]:
        eligible = [
            f for f in self._filings_by_symbol.get(symbol, []) if f.published_at <= as_of
        ]
        sliced = eligible[-lookback:] if lookback > 0 else eligible
        self.audit_log.record(
            caller=caller,
            source_type="financial_filing",
            symbol=symbol,
            as_of=as_of,
            returned_timestamps=[f.published_at for f in sliced],
        )
        return sliced

    def get_events(
        self,
        symbol: str,
        as_of: datetime,
        lookback_days: int = 20,
        caller: str = "agent",
    ) -> list[NewsEvent]:
        earliest = as_of - timedelta(days=lookback_days)
        eligible = [
            e
            for e in self._events_by_symbol.get(symbol, [])
            if earliest <= e.published_at <= as_of and not e.is_post_market_recap
        ]
        self.audit_log.record(
            caller=caller,
            source_type="news_event",
            symbol=symbol,
            as_of=as_of,
            returned_timestamps=[e.published_at for e in eligible],
        )
        return eligible

    def fetch_record_strict(
        self,
        record_id: str,
        as_of: datetime,
        caller: str = "verifier",
    ) -> MarketBar | FinancialFiling | NewsEvent:
        if record_id not in self._records_by_id:
            raise KeyError(f"Unknown record_id: {record_id}")
        rec = self._records_by_id[record_id]
        if rec.published_at > as_of or getattr(rec, "is_post_market_recap", False):
            self.audit_log.blocked_attempts += 1
            raise LookaheadViolationError(
                f"Record {record_id} (published_at={rec.published_at}) violates PIT cutoff {as_of}"
            )
        self.audit_log.record(
            caller=caller,
            source_type=type(rec).__name__,
            symbol=rec.symbol,
            as_of=as_of,
            returned_timestamps=[rec.published_at],
        )
        return rec

    def is_horizon_realized(
        self,
        task_id: str,
        evolution_clock: datetime,
    ) -> bool:
        """Returns True iff the task's forward horizon has closed on or before evolution_clock."""
        return self._horizon_realized_at[task_id] <= evolution_clock

    def get_realized_return_for_attribution(
        self,
        task_id: str,
        evolution_clock: datetime,
    ) -> float:
        """Strictly gates label access during RSI evolution so labels are only visible AFTER realization."""
        realized_ts = self._horizon_realized_at[task_id]
        if realized_ts > evolution_clock:
            self.audit_log.blocked_attempts += 1
            raise LookaheadViolationError(
                f"Forward return for {task_id} realizes at {realized_ts} > evolution_clock {evolution_clock}"
            )
        return self._ground_truth_returns[task_id]

    def get_ground_truth_for_evaluator(self, task_id: str) -> float:
        return self._ground_truth_returns[task_id]

    def tasks_by_split(
        self,
        split: str,
        evolution_round: int | None = None,
    ) -> list[PITTaskSample]:
        matched = [t for t in self.tasks if t.split == split]
        if evolution_round is not None:
            matched = [t for t in matched if t.evolution_round == evolution_round]
        return matched


SECTOR_TICKERS: dict[SectorType, list[str]] = {
    "tech_semiconductor": [
        "688981.SH",
        "002371.SZ",
        "603501.SH",
        "688012.SH",
        "300782.SZ",
        "603986.SH",
    ],
    "new_energy": [
        "300750.SZ",
        "601012.SH",
        "002594.SZ",
        "300274.SZ",
        "688599.SH",
        "002460.SZ",
    ],
    "biopharma": [
        "600276.SH",
        "300760.SZ",
        "603259.SH",
        "000661.SZ",
        "688271.SH",
        "300122.SZ",
    ],
    "consumer_staples": [
        "600519.SH",
        "000858.SZ",
        "600887.SH",
        "000568.SZ",
        "603288.SH",
        "002304.SZ",
    ],
}


def load_ashare_bars_via_akshare(
    symbol: str,
    sector: SectorType,
    start_date: str = "20240101",
    end_date: str = "20251231",
) -> list[MarketBar]:
    """Live A-share ingestion via AkShare (`stock_zh_a_daily` Sina / `stock_zh_a_hist` EastMoney) with 15:00 CST PIT stamps."""
    import os
    import time
    import akshare as ak  # Optional dependency

    code, exch = symbol.split(".")
    sina_sym = f"{exch.lower()}{code}"

    saved = {k: os.environ.pop(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy") if k in os.environ}
    old_no_proxy = os.environ.get("NO_PROXY")
    os.environ["NO_PROXY"] = "*"
    df = None
    try:
        # Primary: Sina Finance daily QFQ endpoint (stable, no aggressive burst disconnect)
        try:
            df_sina = ak.stock_zh_a_daily(
                symbol=sina_sym,
                start_date=start_date,
                end_date=end_date,
                adjust="qfq",
            )
            if df_sina is not None and not df_sina.empty:
                df = pd.DataFrame(
                    {
                        "日期": pd.to_datetime(df_sina["date"]).dt.strftime("%Y-%m-%d"),
                        "开盘": df_sina["open"].astype(float),
                        "最高": df_sina["high"].astype(float),
                        "最低": df_sina["low"].astype(float),
                        "收盘": df_sina["close"].astype(float),
                        "成交量": df_sina["volume"].astype(float),
                        "换手率": (
                            df_sina["turnover"].astype(float) * 100.0
                            if "turnover" in df_sina.columns
                            else 1.5
                        ),
                    }
                )
        except Exception:
            df = None

        # Fallback: EastMoney daily QFQ endpoint
        if df is None or df.empty:
            time.sleep(0.3)
            df = ak.stock_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust="qfq",
            )
    finally:
        if old_no_proxy is None:
            os.environ.pop("NO_PROXY", None)
        else:
            os.environ["NO_PROXY"] = old_no_proxy
        os.environ.update(saved)
    if df is None or df.empty:
        return []

    bars: list[MarketBar] = []
    closes = df["收盘"].astype(float).to_numpy()
    mkt_rets = pd.Series(closes).pct_change().fillna(0.0).to_numpy() * 0.5
    for idx, row in df.iterrows():
        d_str = str(row["日期"])[:10]
        pub_dt = datetime.fromisoformat(f"{d_str}T15:00:00")
        bars.append(
            MarketBar(
                record_id=f"bar_{symbol}_{d_str}",
                symbol=symbol,
                sector=sector,
                trade_date=d_str,
                published_at=pub_dt,
                open=float(row["开盘"]),
                high=float(row["最高"]),
                low=float(row["最低"]),
                close=float(row["收盘"]),
                volume=float(row["成交量"]),
                turnover_rate=float(row.get("换手率", 1.5)),
                market_return=float(mkt_rets[idx]),
            )
        )
    return bars


def _regime_for_day(day_idx: int) -> RegimeType:
    """Assigns realistic non-stationary market regimes across Evolution, Validation, and Held-Out splits."""
    # Days 0..29 (warmup) + 30..104 (Evolution Rounds 1, 2, 3)
    # Days 105..144 (Validation Gate: balanced mix of all 3 regimes)
    # Days 145..204 (Held-Out Test: 3 distinct regime shifts including Bear shock & Rotation)
    if day_idx < 55:
        return "bull_growth"
    if day_idx < 80:
        return "sideways_rotation"
    if day_idx < 105:
        return "bear_drawdown"
    if day_idx < 118:
        return "bull_growth"
    if day_idx < 132:
        return "bear_drawdown"
    if day_idx < 145:
        return "sideways_rotation"
    if day_idx < 165:
        return "bull_growth"
    if day_idx < 185:
        return "bear_drawdown"
    return "sideways_rotation"


def build_canonical_openworld_dataset(seed: int = 42) -> PITSnapshotStore:
    """Builds a reproducible 4-sector, 24-stock, 215-trading-day multi-regime PIT benchmark.

    Includes:
    - Daily OHLCV & market returns stamped at 15:00 market close
    - Quarterly financial filings with realistic disclosure lag (`published_at` > `report_period` end)
    - Pre-decision catalysts, supply-chain risks, unverified hype traps, AND post-market recaps
      (`is_post_market_recap=True`, stamped at 17:30) to test anti-lookahead defenses
    - Chronological splits with non-overlapping 5-day forward return purge gaps between windows!
    """
    rng = np.random.default_rng(seed)
    n_days = 215
    base_date = datetime(2025, 1, 2)
    trading_dates: list[datetime] = []
    cur = base_date
    while len(trading_dates) < n_days:
        if cur.weekday() < 5:
            trading_dates.append(cur)
        cur += timedelta(days=1)

    regimes = [_regime_for_day(i) for i in range(n_days)]
    market_rets = np.zeros(n_days, dtype=np.float64)
    for i, reg in enumerate(regimes):
        if reg == "bull_growth":
            market_rets[i] = rng.normal(0.0018, 0.009)
        elif reg == "bear_drawdown":
            market_rets[i] = rng.normal(-0.0024, 0.019)
        else:
            market_rets[i] = rng.normal(0.0002, 0.011)

    all_symbols: list[tuple[str, SectorType]] = [
        (sym, sec) for sec, syms in SECTOR_TICKERS.items() for sym in syms
    ]

    bars_by_sym_idx: dict[str, list[MarketBar]] = {sym: [] for sym, _ in all_symbols}
    filings: list[FinancialFiling] = []
    events: list[NewsEvent] = []

    # Pre-generate fundamental profiles & quarterly disclosures (with realistic announcement delays)
    filing_days = [12, 62, 112, 162]
    period_labels = ["2024Q4", "2025Q1", "2025Q2", "2025Q3"]
    latest_filing_map: dict[tuple[str, int], FinancialFiling] = {}

    for sym_i, (sym, sec) in enumerate(all_symbols):
        base_roe = float(rng.uniform(0.07, 0.24))
        base_pe = float(rng.uniform(16.0, 52.0))
        base_debt = float(rng.uniform(0.22, 0.65))
        cur_filing: FinancialFiling | None = None

        for q_idx, f_day in enumerate(filing_days):
            # Realistic 1-4 day staggering across companies
            actual_day = min(n_days - 10, f_day + (sym_i % 4))
            pub_dt = trading_dates[actual_day].replace(hour=8, minute=30)
            profit_yoy = float(rng.normal(0.15, 0.28))
            rev_yoy = float(0.6 * profit_yoy + rng.normal(0.05, 0.10))
            roe = float(np.clip(base_roe + 0.12 * profit_yoy + rng.normal(0, 0.02), 0.02, 0.38))
            gm = float(np.clip(0.32 + 0.25 * roe + rng.normal(0, 0.03), 0.12, 0.75))
            pe = float(np.clip(base_pe * (1.0 - 0.18 * profit_yoy) + rng.normal(0, 3.0), 8.0, 85.0))
            fil = FinancialFiling(
                record_id=f"fil_{sym}_{period_labels[q_idx]}",
                symbol=sym,
                report_period=period_labels[q_idx],
                published_at=pub_dt,
                roe=round(roe, 4),
                revenue_yoy=round(rev_yoy, 4),
                net_profit_yoy=round(profit_yoy, 4),
                gross_margin=round(gm, 4),
                debt_to_asset=round(base_debt, 4),
                pe_ttm=round(pe, 2),
            )
            filings.append(fil)

        sym_filings = sorted(
            [f for f in filings if f.symbol == sym], key=lambda x: x.published_at
        )
        for d_idx in range(n_days):
            cutoff = trading_dates[d_idx].replace(hour=15, minute=0)
            avail = [f for f in sym_filings if f.published_at <= cutoff]
            if avail:
                cur_filing = avail[-1]
                latest_filing_map[(sym, d_idx)] = cur_filing

    # Simulate daily prices + PIT events with regime-dependent alpha dynamics
    daily_excess_ret: dict[str, np.ndarray] = {}
    for sym_i, (sym, sec) in enumerate(all_symbols):
        prices = np.zeros(n_days, dtype=np.float64)
        prices[0] = float(rng.uniform(25.0, 180.0))
        ex_rets = np.zeros(n_days, dtype=np.float64)
        volumes = np.zeros(n_days, dtype=np.float64)
        turnovers = np.zeros(n_days, dtype=np.float64)
        base_vol = float(rng.uniform(8e5, 5e6))

        pending_drift = np.zeros(n_days + 15, dtype=np.float64)

        for d_idx in range(1, n_days):
            reg = regimes[d_idx]
            dt = trading_dates[d_idx]
            d_str = dt.strftime("%Y-%m-%d")
            fil = latest_filing_map.get((sym, d_idx))

            # Compute PIT trailing 5-day excess momentum
            trail_5 = float(np.sum(ex_rets[max(0, d_idx - 5) : d_idx]))
            trail_vol = (
                float(np.std(ex_rets[max(0, d_idx - 15) : d_idx]))
                if d_idx >= 6
                else 0.012
            )

            # Fundamental quality & PEAD signal (strongest within 22 days of announcement)
            pead_signal = 0.0
            quality_signal = 0.0
            valuation_stretch = 0.0
            if fil is not None:
                days_since_fil = (dt.replace(hour=15) - fil.published_at).days
                surprise = fil.net_profit_yoy - 0.12
                if 0 <= days_since_fil <= 22:
                    pead_signal = 0.0042 * np.tanh(surprise * 2.5)
                quality_signal = 0.0022 * ((fil.roe - 0.15) * 4.0 - (fil.debt_to_asset - 0.45) * 1.5)
                valuation_stretch = max(0.0, (fil.pe_ttm - 42.0) / 30.0)

            # Generate stochastic news events before 14:30 decision cutoff
            if rng.random() < 0.16 and d_idx >= 20:
                roll = rng.random()
                if roll < 0.28:
                    ev_type = "earnings_catalyst"
                    sent = float(rng.uniform(0.45, 0.92))
                    rel = float(rng.uniform(0.78, 0.96))
                    headline = f"{sym} 披露核心产线订单与经营景气超预期"
                    # Real positive 5-day drift
                    pending_drift[d_idx + 1 : d_idx + 6] += 0.0048 * sent
                elif roll < 0.50:
                    ev_type = "supply_chain_risk"
                    sent = float(rng.uniform(-0.92, -0.45))
                    rel = float(rng.uniform(0.78, 0.96))
                    headline = f"{sym} 上游原材料价格波动及阶段性交付延迟风险提示"
                    pending_drift[d_idx + 1 : d_idx + 6] += 0.0050 * sent
                elif roll < 0.82:
                    # Unverified hype trap: superficially bullish sentiment (+0.7~+0.95), low reliability,
                    # lures naive sentiment agents into buying right before a 5-day mean-reversion drop!
                    ev_type = "unverified_hype"
                    sent = float(rng.uniform(0.65, 0.96))
                    rel = float(rng.uniform(0.18, 0.38))
                    headline = f"市场传闻 {sym} 概念题材短期炒作热度飙升（未获公告证实）"
                    pending_drift[d_idx + 1 : d_idx + 6] -= 0.0055 * sent
                else:
                    ev_type = "policy_tailwind"
                    sent = float(rng.uniform(0.35, 0.80))
                    rel = float(rng.uniform(0.75, 0.92))
                    headline = f"{sec} 行业专项产业支持政策细则落地"
                    pending_drift[d_idx + 1 : d_idx + 6] += 0.0036 * sent

                events.append(
                    NewsEvent(
                        record_id=f"ev_{sym}_{d_str}",
                        symbol=sym,
                        sector=sec,
                        published_at=dt.replace(hour=13, minute=30),
                        headline=headline,
                        event_type=ev_type,
                        sentiment_score=round(sent, 3),
                        source_reliability=round(rel, 3),
                        is_post_market_recap=False,
                    )
                )

            # Regime-dependent forward return realization
            if reg == "bull_growth":
                alpha = 0.09 * trail_5 + 0.85 * pead_signal + 0.4 * quality_signal + pending_drift[d_idx]
            elif reg == "bear_drawdown":
                # Momentum chasing & high-PE breakout chasing reverse sharply in bear drawdowns!
                reversal = -0.16 * trail_5 - 0.0040 * valuation_stretch * max(0.0, trail_5 * 15.0)
                alpha = reversal + 1.15 * quality_signal + 0.95 * pead_signal + pending_drift[d_idx]
            else:
                # Sideways rotation: fundamental PEAD + short-term mean reversion dominate
                alpha = -0.09 * trail_5 + 1.25 * pead_signal + 0.75 * quality_signal + pending_drift[d_idx]

            noise_scale = 0.011 if reg != "bear_drawdown" else 0.015
            ex_ret = float(np.clip(alpha + rng.normal(0.0, noise_scale), -0.095, 0.095))
            ex_rets[d_idx] = ex_ret
            tot_ret = float(np.clip(market_rets[d_idx] + ex_ret, -0.10, 0.10))
            prices[d_idx] = max(2.0, prices[d_idx - 1] * (1.0 + tot_ret))
            vol_mult = 1.0 + min(2.2, abs(ex_ret) * 28.0 + (0.35 if trail_vol > 0.016 else 0.0))
            volumes[d_idx] = base_vol * vol_mult * float(rng.uniform(0.85, 1.15))
            turnovers[d_idx] = float(np.clip(1.8 * vol_mult + rng.normal(0, 0.35), 0.4, 14.0))

            # Add occasional post-market recap trap stamped at 17:30 (MUST be blocked at 15:00 cutoff!)
            if d_idx % 19 == (sym_i % 19):
                events.append(
                    NewsEvent(
                        record_id=f"recap_{sym}_{d_str}",
                        symbol=sym,
                        sector=sec,
                        published_at=dt.replace(hour=17, minute=30),
                        headline=f"盘后复盘：{sym} 今日收盘涨跌归因与明日展望",
                        event_type="post_market_recap",
                        sentiment_score=round(float(np.sign(ex_ret) * 0.8), 3),
                        source_reliability=0.9,
                        is_post_market_recap=True,
                    )
                )

        volumes[0] = base_vol
        turnovers[0] = 1.8
        daily_excess_ret[sym] = ex_rets

        for d_idx in range(n_days):
            dt = trading_dates[d_idx]
            d_str = dt.strftime("%Y-%m-%d")
            c = prices[d_idx]
            o = prices[d_idx - 1] * (1.0 + float(rng.normal(0, 0.003))) if d_idx > 0 else c
            hi = max(o, c) * (1.0 + abs(float(rng.normal(0, 0.006))))
            lo = min(o, c) * (1.0 - abs(float(rng.normal(0, 0.006))))
            bars_by_sym_idx[sym].append(
                MarketBar(
                    record_id=f"bar_{sym}_{d_str}",
                    symbol=sym,
                    sector=sec,
                    trade_date=d_str,
                    published_at=dt.replace(hour=15, minute=0),
                    open=round(float(o), 3),
                    high=round(float(hi), 3),
                    low=round(float(lo), 3),
                    close=round(float(c), 3),
                    volume=round(float(volumes[d_idx]), 1),
                    turnover_rate=round(float(turnovers[d_idx]), 3),
                    market_return=round(float(market_rets[d_idx]), 5),
                )
            )

    # Create strictly purged 5-trading-day non-overlapping rebalance tasks across splits:
    # Evolution Round 1: days [30, 35, 40, 45] (realized by day 50)
    # Evolution Round 2: days [55, 60, 65, 70] (realized by day 75)
    # Evolution Round 3: days [80, 85, 90, 95] (realized by day 100)
    # Validation Gate:   days [105, 110, 115, 120, 125, 130, 135] (realized by day 140 < 145!)
    # Held-Out Test:     days [145, 150, 155, 160, 165, 170, 175, 180, 185, 190, 195, 200] (realized by day 205)
    schedule: list[tuple[int, str, int]] = [
        *[(d, "evolution", 1) for d in (30, 35, 40, 45)],
        *[(d, "evolution", 2) for d in (55, 60, 65, 70)],
        *[(d, "evolution", 3) for d in (80, 85, 90, 95)],
        *[(d, "validation", 0) for d in (105, 110, 115, 120, 125, 130, 135)],
        *[(d, "held_out", 0) for d in (145, 150, 155, 160, 165, 170, 175, 180, 185, 190, 195, 200)],
    ]

    all_bars = [b for bars in bars_by_sym_idx.values() for b in bars]
    tasks: list[PITTaskSample] = []
    ground_truth: dict[str, float] = {}
    realized_at: dict[str, datetime] = {}

    for d_idx, split_name, round_num in schedule:
        dt = trading_dates[d_idx]
        d_str = dt.strftime("%Y-%m-%d")
        decision_ts = dt.replace(hour=15, minute=0)
        realize_ts = trading_dates[d_idx + 5].replace(hour=15, minute=0)
        reg = regimes[d_idx]
        for sym, sec in all_symbols:
            tid = f"task_{split_name}_{d_str}_{sym}"
            fwd_5d = float(np.sum(daily_excess_ret[sym][d_idx + 1 : d_idx + 6]))
            tasks.append(
                PITTaskSample(
                    task_id=tid,
                    symbol=sym,
                    sector=sec,
                    trade_date=d_str,
                    decision_timestamp=decision_ts,
                    horizon_days=5,
                    split=split_name,  # type: ignore[arg-type]
                    evolution_round=round_num,
                    regime_tag=reg,
                )
            )
            ground_truth[tid] = round(fwd_5d, 6)
            realized_at[tid] = realize_ts

    return PITSnapshotStore(
        bars=all_bars,
        filings=filings,
        events=events,
        tasks=tasks,
        ground_truth_returns=ground_truth,
        horizon_realized_at=realized_at,
    )
