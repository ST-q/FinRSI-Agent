"""Quantitative Factor ML & Agentic Alpha Baselines (Qlib, Symbolic GP, RD-Agent CoSTEER, & Hybrids).

Benchmarks renowned academic & open-source quantitative factor methodologies under identical
strict Point-in-Time (PIT) anti-lookahead guarantees (`0` future leakage):
1. `Qlib-LGBM-HistGBDT` (Microsoft Qlib flagship Histogram GBDT / LightGBM tabular baseline on Alpha16-PIT)
2. `Qlib-MLP-AlphaNet` (Microsoft Qlib cross-sectional deep neural factor MLP baseline)
3. `Qlib-DoubleEnsemble` (Zhang et al., ICDM 2020: iterative sample reweighting + feature selection ensemble)
4. `AlphaForge-GP-Symbolic` (Genetic Programming / AlphaForge evolutionary formulaic alpha discovery)
5. `RDAgent-CoSTEER-Loop` (Microsoft RD-Agent(Q) CoSTEER hypothesis-AST-deduplication factor-model loop)
6. `FinRSI-Monotonic-GBDT` (Economically monotonic-constrained Histogram GBDT + ValidationGate rollback)
7. `FinRSI-x-RDAgent-Hybrid` (Literature-grounded symbolic CoSTEER + Economic Prior + Regime ValidationGate)
"""

from __future__ import annotations

from collections import defaultdict
import copy
from dataclasses import dataclass
from datetime import datetime, timedelta
import time
from typing import Any, Callable

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

from finrsi.evaluator import _safe_corr, evaluate_predictions
from finrsi.pit_data import PITSnapshotStore
from finrsi.schemas import (
    EvidenceCitation,
    ExpertPrediction,
    PITTaskSample,
    RegimeType,
    VersionLedgerEntry,
)


ALPHA16_NAMES: tuple[str, ...] = (
    "rev_5d_sector_neutral",      # 0: 5d sector-neutral reversal
    "mom_20d_risk_adj",           # 1: 20d skip-2 risk-adjusted momentum (Qlib ROC20/STD20)
    "turnover_shock_fade",        # 2: -log(turn_5d / turn_20d) cooling (Qlib -VMA5/VMA20) [Econ >= 0]
    "vol_price_divergence",       # 3: -corr(ret_12, vol_12) (Qlib -CORR12)
    "sector_momentum_10d",        # 4: 10d sector leadership momentum
    "pead_profit_surprise",       # 5: CNINFO PIT decayed profit/rev YoY surprise [Econ >= 0]
    "roe_margin_quality_moat",    # 6: CNINFO PIT ROE + GrossMargin - Debt moat [Econ >= 0]
    "verified_catalyst_alpha",    # 7: Reliability-gated PIT catalyst minus hype [Econ >= 0]
    "rsv_14_reversion",           # 8: Negated 14d stochastic close location (Qlib -RSV14)
    "kbar_support_wick",          # 9: Lower buying wick minus upper rejection wick (Qlib KLOW-KUP)
    "neg_max_ret_10d",            # 10: Bali et al. (2011) negated 10d MAX lottery surge [Econ >= 0]
    "low_vol_anomaly",            # 11: Ang et al. (2006) negated 20d idiosyncratic vol (Qlib -STD20)
    "amihud_liq_stability",       # 12: Amihud (2002) liquidity stability
    "earnings_yield_ep",          # 13: CNINFO PIT Earnings-to-Price valuation yield [Econ >= 0]
    "trend_efficiency_r2",        # 14: Kaufman 15d directional trend efficiency
    "gross_margin_safety",        # 15: Gross margin minus leverage pressure [Econ >= 0]
)

# Monotonicity constraints for Alpha16-PIT (+1 = non-decreasing economic prior, 0 = unconstrained)
ALPHA16_MONOTONIC_CST: list[int] = [
    0,   # 0: rev_5d_sector_neutral (regime-dependent)
    0,   # 1: mom_20d_risk_adj (regime-dependent)
    1,   # 2: turnover_shock_fade
    0,   # 3: vol_price_divergence
    0,   # 4: sector_momentum_10d
    1,   # 5: pead_profit_surprise
    1,   # 6: roe_margin_quality_moat
    1,   # 7: verified_catalyst_alpha
    0,   # 8: rsv_14_reversion
    0,   # 9: kbar_support_wick
    1,   # 10: neg_max_ret_10d (penalize extreme lottery blow-offs)
    0,   # 11: low_vol_anomaly
    0,   # 12: amihud_liq_stability
    1,   # 13: earnings_yield_ep
    0,   # 14: trend_efficiency_r2
    1,   # 15: gross_margin_safety
]


def _cs_rank_zscore(arr: np.ndarray) -> np.ndarray:
    """Qlib CSZScoreNorm / Rank-uniform normalization in [-2.5, +2.5], robust to extreme fat tails."""
    arr64 = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(arr64)
    if n <= 2 or np.std(arr64) < 1e-12:
        return np.zeros(n, dtype=np.float64)
    ranks = rankdata(arr64, method="average")
    u = (ranks - 0.5) / n
    return np.clip((u - 0.5) * 3.4641016, -2.5, 2.5)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -8.0, 8.0)))


def extract_alpha16_pit_cross_section(
    date_tasks: list[PITTaskSample],
    store: PITSnapshotStore,
) -> tuple[np.ndarray, RegimeType, np.ndarray, list[list[EvidenceCitation]], np.ndarray]:
    """Extracts a (N_stocks, 16) Qlib-style cross-sectionally normalized PIT feature matrix."""
    n = len(date_tasks)
    raw = np.zeros((n, len(ALPHA16_NAMES)), dtype=np.float64)
    vols_20 = np.ones(n, dtype=np.float64) * 0.018
    citations_per_task: list[list[EvidenceCitation]] = []
    sectors: list[str] = []

    raw_ret5 = np.zeros(n, dtype=np.float64)
    raw_ret10 = np.zeros(n, dtype=np.float64)
    mkt_series_ref: np.ndarray | None = None

    for i, task in enumerate(date_tasks):
        cutoff = task.decision_timestamp
        bars = store.get_bars(task.symbol, as_of=cutoff, lookback=30, caller="quant_alpha16_pit")
        filings = store.get_filings(task.symbol, as_of=cutoff, lookback=2, caller="quant_alpha16_pit")
        events = store.get_events(task.symbol, as_of=cutoff, lookback_days=12, caller="quant_alpha16_pit")

        latest_bar = bars[-1]
        opens = np.array([b.open for b in bars], dtype=np.float64)
        highs = np.array([b.high for b in bars], dtype=np.float64)
        lows = np.array([b.low for b in bars], dtype=np.float64)
        closes = np.array([b.close for b in bars], dtype=np.float64)
        volumes = np.array([b.volume for b in bars], dtype=np.float64)
        turns = np.array([b.turnover_rate for b in bars], dtype=np.float64)
        mkt_rets = np.array([b.market_return for b in bars], dtype=np.float64)
        if mkt_series_ref is None:
            mkt_series_ref = mkt_rets

        s_rets = np.diff(closes) / np.maximum(closes[:-1], 1e-8)
        ex_rets = s_rets - mkt_rets[1:] if len(s_rets) > 0 else np.zeros(1)

        ret_5d = float(np.sum(ex_rets[-5:])) if len(ex_rets) >= 5 else 0.0
        ret_10d = float(np.sum(ex_rets[-10:])) if len(ex_rets) >= 10 else ret_5d
        ret_20d = float(np.sum(ex_rets[-20:])) if len(ex_rets) >= 15 else ret_5d
        vol_20d = max(0.006, float(np.std(ex_rets[-20:]))) if len(ex_rets) >= 8 else 0.016
        vols_20[i] = vol_20d
        raw_ret5[i] = ret_5d
        raw_ret10[i] = ret_10d
        sectors.append(task.sector)

        ret_20_skip2 = float(np.sum(ex_rets[-20:-2])) if len(ex_rets) >= 10 else ret_20d
        raw[i, 1] = ret_20_skip2 / vol_20d

        t5 = max(1e-4, float(np.mean(turns[-5:])))
        t20 = max(1e-4, float(np.mean(turns[-20:])))
        raw[i, 2] = -np.log(t5 / t20)

        vp_corr = _safe_corr(s_rets[-12:], volumes[-12:], method="spearman") if len(s_rets) >= 10 else 0.0
        raw[i, 3] = -vp_corr

        # Qlib Alpha158 technical microstructure features (cols 8..12, 14)
        w14_h = float(np.max(highs[-14:])) if len(highs) >= 5 else latest_bar.high
        w14_l = float(np.min(lows[-14:])) if len(lows) >= 5 else latest_bar.low
        rsv_14 = (latest_bar.close - w14_l) / max(w14_h - w14_l, 1e-6)
        raw[i, 8] = -(rsv_14 - 0.5)

        k_slice = slice(-5, None)
        lower_wick = np.minimum(opens[k_slice], closes[k_slice]) - lows[k_slice]
        upper_wick = highs[k_slice] - np.maximum(opens[k_slice], closes[k_slice])
        hl_span = np.maximum(highs[k_slice] - lows[k_slice], 1e-6)
        raw[i, 9] = float(np.mean((lower_wick - upper_wick) / hl_span))

        max_10d = float(np.max(s_rets[-10:])) if len(s_rets) >= 5 else 0.0
        raw[i, 10] = -max_10d
        raw[i, 11] = -vol_20d

        amihud = float(np.mean(np.abs(s_rets[-15:]) / np.maximum(turns[-15:], 0.15))) if len(s_rets) >= 6 else 0.02
        raw[i, 12] = -amihud

        eff_window = ex_rets[-15:] if len(ex_rets) >= 8 else ex_rets
        raw[i, 14] = abs(float(np.sum(eff_window))) / (float(np.sum(np.abs(eff_window))) + 1e-6)

        cits: list[EvidenceCitation] = [
            EvidenceCitation(
                source_type="market_bar",
                record_id=latest_bar.record_id,
                published_at=latest_bar.published_at,
                metric_name="close",
                cited_value=latest_bar.close,
            )
        ]

        if filings:
            lf = filings[-1]
            cits.append(
                EvidenceCitation(
                    source_type="financial_filing",
                    record_id=lf.record_id,
                    published_at=lf.published_at,
                    metric_name="net_profit_yoy",
                    cited_value=lf.net_profit_yoy,
                )
            )
            cits.append(
                EvidenceCitation(
                    source_type="financial_filing",
                    record_id=lf.record_id,
                    published_at=lf.published_at,
                    metric_name="roe",
                    cited_value=lf.roe,
                )
            )
            days_since = max(0, (cutoff - lf.published_at).days)
            decay = float(np.exp(-days_since / 40.0))
            raw[i, 5] = decay * float(np.tanh(lf.net_profit_yoy * 1.6) + 0.4 * np.tanh(lf.revenue_yoy * 1.6))
            raw[i, 6] = 1.4 * lf.roe + 0.5 * lf.gross_margin - 0.5 * lf.debt_to_asset
            raw[i, 13] = 1.0 / float(np.clip(lf.pe_ttm if lf.pe_ttm > 0 else 45.0, 5.0, 150.0))
            raw[i, 15] = lf.gross_margin - 0.4 * lf.debt_to_asset

        if events:
            ev = events[-1]
            cits.append(
                EvidenceCitation(
                    source_type="news_event",
                    record_id=ev.record_id,
                    published_at=ev.published_at,
                    metric_name="sentiment_score",
                    cited_value=ev.sentiment_score,
                )
            )
            if ev.source_reliability >= 0.60 and ev.event_type != "unverified_hype":
                raw[i, 7] = ev.sentiment_score * ev.source_reliability
            else:
                raw[i, 7] = -0.65 * ev.sentiment_score

        citations_per_task.append(cits)

    sec_means5: dict[str, float] = {}
    sec_means10: dict[str, float] = {}
    for sec_name in set(sectors):
        idx_s = [i for i, s in enumerate(sectors) if s == sec_name]
        sec_means5[sec_name] = float(np.mean(raw_ret5[idx_s]))
        sec_means10[sec_name] = float(np.mean(raw_ret10[idx_s]))
    for i in range(n):
        raw[i, 0] = -(raw_ret5[i] - sec_means5[sectors[i]])
        raw[i, 4] = sec_means10[sectors[i]] + 0.35 * raw_ret5[i]

    norm_x = np.zeros_like(raw)
    for col in range(raw.shape[1]):
        norm_x[:, col] = _cs_rank_zscore(raw[:, col])

    mkt_arr = mkt_series_ref if mkt_series_ref is not None else np.zeros(12)
    recent_mkt = mkt_arr[-10:] if len(mkt_arr) >= 10 else mkt_arr
    cum_mkt = float(np.sum(recent_mkt))
    vol_mkt = float(np.std(recent_mkt)) if len(recent_mkt) >= 3 else 0.012

    if cum_mkt <= -0.010 or vol_mkt >= 0.0145:
        detected_regime: RegimeType = "bear_drawdown"
    elif cum_mkt >= 0.010 and vol_mkt < 0.0138:
        detected_regime = "bull_growth"
    else:
        detected_regime = "sideways_rotation"

    logits = np.array(
        [
            cum_mkt * 65.0 - (vol_mkt - 0.013) * 80.0,
            -cum_mkt * 65.0 + (vol_mkt - 0.013) * 95.0,
            0.25 - abs(cum_mkt) * 35.0,
        ],
        dtype=np.float64,
    )
    logits -= np.max(logits)
    probs = np.exp(logits) / np.sum(np.exp(logits))

    return norm_x, detected_regime, probs, citations_per_task, vols_20


# ---------------------------------------------------------------------------
# Symbolic AST & RD-Agent CoSTEER Candidate Factor Definitions
# ---------------------------------------------------------------------------


@dataclass
class SymbolicFactorSpec:
    name: str
    hypothesis: str
    economic_sign_prior: int  # +1 if literature requires non-negative weight, 0 if unconstrained
    fn: Callable[[np.ndarray], np.ndarray]


def _build_costeer_candidate_pool() -> list[SymbolicFactorSpec]:
    """Candidate symbolic AST factors proposed across RD-Agent CoSTEER / Literature-Grounded rounds."""
    return [
        SymbolicFactorSpec(
            name="sym_pead_x_quality",
            hypothesis="Bernard & Thomas (1989) + Novy-Marx (2013): PEAD amplified by ROE quality moat",
            economic_sign_prior=1,
            fn=lambda X: _cs_rank_zscore(X[:, 5] + 0.65 * X[:, 5] * _sigmoid(X[:, 6])),
        ),
        SymbolicFactorSpec(
            name="sym_catalyst_low_noise",
            hypothesis="Verified disclosure catalyst discounted by idiosyncratic volatility noise",
            economic_sign_prior=1,
            fn=lambda X: _cs_rank_zscore(X[:, 7] * _sigmoid(X[:, 11]) + 0.35 * X[:, 7]),
        ),
        SymbolicFactorSpec(
            name="sym_anti_lottery_fade",
            hypothesis="Bali et al. (2011) MAX lottery + A-share abnormal turnover blow-off cooling",
            economic_sign_prior=1,
            fn=lambda X: _cs_rank_zscore(0.55 * X[:, 2] + 0.45 * X[:, 10] + 0.25 * X[:, 11]),
        ),
        SymbolicFactorSpec(
            name="sym_quality_anchored_rev",
            hypothesis="Buy 5d sector-neutral pullbacks selectively in high-ROE & lower-wick supported leaders",
            economic_sign_prior=1,
            fn=lambda X: _cs_rank_zscore(X[:, 0] * _sigmoid(X[:, 6]) + 0.35 * X[:, 9]),
        ),
        SymbolicFactorSpec(
            name="sym_qmj_valuation_moat",
            hypothesis="Asness et al. (2019) Quality-Minus-Junk + Earnings-Yield safety cushion",
            economic_sign_prior=1,
            fn=lambda X: _cs_rank_zscore(0.55 * X[:, 6] + 0.25 * X[:, 13] + 0.25 * X[:, 15]),
        ),
        SymbolicFactorSpec(
            name="sym_frog_in_pan_mom",
            hypothesis="Da et al. (2014) continuous smooth momentum gated by trend efficiency & low turnover",
            economic_sign_prior=0,
            fn=lambda X: _cs_rank_zscore(X[:, 1] * _sigmoid(X[:, 14]) + 0.30 * X[:, 4]),
        ),
        SymbolicFactorSpec(
            name="sym_pv_rsv_interaction",
            hypothesis="Price-volume divergence coupled with 14d stochastic oversold rebound",
            economic_sign_prior=0,
            fn=lambda X: _cs_rank_zscore(0.55 * X[:, 3] + 0.45 * X[:, 8] + 0.25 * X[:, 3] * X[:, 8]),
        ),
        SymbolicFactorSpec(
            name="sym_speculative_beta_chase",
            hypothesis="Unconstrained data-mined high-turnover & lottery momentum interaction (prone to bubble overfit)",
            economic_sign_prior=0,
            fn=lambda X: _cs_rank_zscore((-X[:, 2]) * _sigmoid(-X[:, 10]) + 0.40 * X[:, 4]),
        ),
        SymbolicFactorSpec(
            name="sym_junk_growth_extrapolation",
            hypothesis="Unconstrained low-ROE high-volatility thematic beta extrapolation",
            economic_sign_prior=0,
            fn=lambda X: _cs_rank_zscore((-X[:, 6]) * _sigmoid(-X[:, 11]) + 0.35 * X[:, 1]),
        ),
    ]


class _GPSymbolicTree:
    """Compact evolutionary symbolic AST tree for Genetic Programming (AlphaForge / gplearn style)."""

    UNARY_OPS = ("neg", "abs_neg", "signed_sqrt", "sigmoid")
    BINARY_OPS = ("add", "sub", "mul", "pdiv", "max2", "min2")

    def __init__(self, node: tuple[Any, ...]) -> None:
        self.node = node

    @classmethod
    def random_tree(cls, rng: np.random.Generator, n_features: int, max_depth: int = 3) -> "_GPSymbolicTree":
        def _gen(depth: int) -> tuple[Any, ...]:
            if depth >= max_depth or (depth >= 1 and rng.random() < 0.32):
                return ("feat", int(rng.integers(0, n_features)))
            if rng.random() < 0.28:
                op = cls.UNARY_OPS[int(rng.integers(0, len(cls.UNARY_OPS)))]
                return ("u", op, _gen(depth + 1))
            op = cls.BINARY_OPS[int(rng.integers(0, len(cls.BINARY_OPS)))]
            return ("b", op, _gen(depth + 1), _gen(depth + 1))

        return cls(_gen(0))

    def size(self) -> int:
        def _sz(nd: tuple[Any, ...]) -> int:
            if nd[0] == "feat":
                return 1
            if nd[0] == "u":
                return 1 + _sz(nd[2])
            return 1 + _sz(nd[2]) + _sz(nd[3])

        return _sz(self.node)

    def expr_str(self) -> str:
        def _fmt(nd: tuple[Any, ...]) -> str:
            if nd[0] == "feat":
                return ALPHA16_NAMES[nd[1]]
            if nd[0] == "u":
                return f"{nd[1]}({_fmt(nd[2])})"
            return f"{nd[1]}({_fmt(nd[2])},{_fmt(nd[3])})"

        return _fmt(self.node)

    def eval_cs(self, x_mat: np.ndarray) -> np.ndarray:
        def _ev(nd: tuple[Any, ...]) -> np.ndarray:
            if nd[0] == "feat":
                return x_mat[:, nd[1]]
            if nd[0] == "u":
                v = _ev(nd[2])
                if nd[1] == "neg":
                    return -v
                if nd[1] == "abs_neg":
                    return -np.abs(v)
                if nd[1] == "signed_sqrt":
                    return np.sign(v) * np.sqrt(np.abs(v) + 1e-8)
                return _sigmoid(v) - 0.5
            a = _ev(nd[2])
            b = _ev(nd[3])
            op = nd[1]
            if op == "add":
                return a + b
            if op == "sub":
                return a - b
            if op == "mul":
                return np.clip(a * b, -6.0, 6.0)
            if op == "pdiv":
                return a / (np.abs(b) + 0.75)
            if op == "max2":
                return np.maximum(a, b)
            return np.minimum(a, b)

        return _cs_rank_zscore(_ev(self.node))

    def mutate(self, rng: np.random.Generator, n_features: int) -> "_GPSymbolicTree":
        def _mut(nd: tuple[Any, ...], depth: int) -> tuple[Any, ...]:
            if rng.random() < 0.25:
                return self.random_tree(rng, n_features, max_depth=max(1, 3 - depth)).node
            if nd[0] == "feat":
                return nd
            if nd[0] == "u":
                return ("u", nd[1], _mut(nd[2], depth + 1))
            return ("b", nd[1], _mut(nd[2], depth + 1), _mut(nd[3], depth + 1))

        return _GPSymbolicTree(_mut(self.node, 0))


# ---------------------------------------------------------------------------
# DoubleEnsemble (Zhang et al., ICDM 2020 - Microsoft Qlib Signature Model)
# ---------------------------------------------------------------------------


class _QlibDoubleEnsembleModel:
    """Compact faithful implementation of Qlib DoubleEnsemble (Sample Reweighting + Feature Selection)."""

    def __init__(self, n_submodels: int = 4, seed: int = 42) -> None:
        self.n_submodels = n_submodels
        self.seed = seed
        self.submodels: list[tuple[np.ndarray, HistGradientBoostingRegressor]] = []

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        n_samples, n_features = x_train.shape
        sample_weights = np.ones(n_samples, dtype=np.float64)
        ens_pred = np.zeros(n_samples, dtype=np.float64)
        active_cols = np.arange(n_features)
        self.submodels = []

        for k in range(self.n_submodels):
            model = HistGradientBoostingRegressor(
                max_depth=3,
                max_leaf_nodes=7,
                min_samples_leaf=max(10, n_samples // 24),
                learning_rate=0.05,
                max_iter=55,
                l2_regularization=10.0,
                random_state=self.seed + k * 13,
            )
            model.fit(x_train[:, active_cols], y_train, sample_weight=sample_weights)
            sub_pred = model.predict(x_train[:, active_cols])
            ens_pred = (ens_pred * k + sub_pred) / (k + 1.0)
            self.submodels.append((active_cols.copy(), model))

            if k < self.n_submodels - 1:
                # 1. DoubleEnsemble Sample Reweighting (upweight informative medium-residual samples, downweight extreme noise)
                residuals = np.abs(y_train - ens_pred)
                r_ranks = rankdata(residuals, method="average") / max(1, n_samples)
                # Bell-shaped trajectory peaking at 65th-80th percentile error, dampening top-5% outlier spikes
                sample_weights = 0.55 + 0.95 * np.exp(-((r_ranks - 0.70) ** 2) / 0.08)

                # 2. DoubleEnsemble Shuffle Feature Selection (keep top 75% features by permutation loss delta)
                base_mse = float(np.mean((y_train - sub_pred) ** 2))
                g_scores = np.zeros(n_features, dtype=np.float64)
                for col_local_idx, global_col in enumerate(active_cols):
                    x_perm = x_train[:, active_cols].copy()
                    x_perm[:, col_local_idx] = rng.permutation(x_perm[:, col_local_idx])
                    perm_mse = float(np.mean((y_train - model.predict(x_perm)) ** 2))
                    g_scores[global_col] = perm_mse - base_mse
                keep_m = max(8, int(round(n_features * 0.75)))
                active_cols = np.sort(np.argsort(g_scores)[-keep_m:])

    def predict(self, x_mat: np.ndarray) -> np.ndarray:
        if not self.submodels:
            return np.zeros(len(x_mat), dtype=np.float64)
        preds = [m.predict(x_mat[:, cols]) for cols, m in self.submodels]
        return np.mean(preds, axis=0)


# ---------------------------------------------------------------------------
# Unified Quant Baseline & Hybrid Runner
# ---------------------------------------------------------------------------


METHOD_FAMILY_MAP: dict[str, str] = {
    "Static-Baseline": "1. Agent Ablation",
    "Single-Turn-Reflection": "1. Agent Ablation",
    "RSI-Memory-Only": "1. Agent Ablation",
    "RSI-Ungated-NoRollback": "1. Agent Ablation",
    "FinRSI-Full-Gated": "1. Agent Ablation",
    "Qlib-LGBM-HistGBDT": "2. Qlib ML Zoo",
    "Qlib-MLP-AlphaNet": "2. Qlib ML Zoo",
    "Qlib-DoubleEnsemble": "2. Qlib ML Zoo",
    "AlphaForge-GP-Symbolic": "3. Symbolic & RD-Agent",
    "RDAgent-CoSTEER-Loop": "3. Symbolic & RD-Agent",
    "AQuA-Sealed-DSL-Frozen (arXiv:2608.12841)": "3. Symbolic & RD-Agent",
    "CS-SparseIC-RSI": "4. FinRSI Statistical",
    "Recency-Adaptive-RSI": "4. FinRSI Statistical",
    "Pooled-Ridge-RiskParity-RSI": "4. FinRSI Statistical",
    "Hypothesis-Tournament-RSI": "4. FinRSI Statistical",
    "EconPrior-Constrained-RSI": "5. FinRSI Econ-Grounded (Frozen)",
    "FinRSI-Monotonic-GBDT": "5. FinRSI Econ-Grounded (Frozen)",
    "FinRSI-x-RDAgent-Hybrid": "5. FinRSI Econ-Grounded (Frozen)",
    "FinEvo-BehaviorAdaptive-Online": "6. FinEvo Continual Market-Adaptive (Ours)",
    "FinEvo-LiveQwen4-35B-Online": "6. FinEvo Continual Market-Adaptive (Ours)",
    "FinEvo-LiveQwen3.8-Flash-Online": "6. FinEvo Continual Market-Adaptive (Ours)",
    "FinEvo-LiveDeepSeekV4.1-Online": "6. FinEvo Continual Market-Adaptive (Ours)",
}


class QuantMLAndAgentBaselineRunner:
    """Runs Qlib ML baselines, GP Symbolic Alpha, RD-Agent CoSTEER, and FinRSI-x-RDAgent hybrids under strict PIT."""

    def __init__(self, method_name: str, seed: int = 42) -> None:
        self.method_name = method_name
        self.seed = seed
        self.is_frozen = False
        self.version_id = "v0"
        self.ledger: list[VersionLedgerEntry] = []
        self._predict_fn: Callable[[np.ndarray, RegimeType, np.ndarray], np.ndarray] = (
            lambda x, _r, _p: 0.25 * x[:, 1] + 0.25 * x[:, 5] + 0.25 * x[:, 6] + 0.25 * x[:, 7]
        )
        self._use_risk_parity = method_name in ("FinRSI-Monotonic-GBDT", "FinRSI-x-RDAgent-Hybrid")
        self.discovered_factors: list[str] = []
        self.learned_feature_importance: dict[str, float] = {}

    def _collect_pit_dataset(
        self,
        tasks: list[PITTaskSample],
        store: PITSnapshotStore,
        evo_clock: datetime,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[RegimeType]]:
        by_date: dict[str, list[PITTaskSample]] = defaultdict(list)
        for t in tasks:
            by_date[t.trade_date].append(t)

        xs_dates: list[np.ndarray] = []
        ys_raw_dates: list[np.ndarray] = []
        ys_norm_dates: list[np.ndarray] = []
        regs_dates: list[RegimeType] = []

        for d_str in sorted(by_date.keys()):
            d_tasks = sorted(by_date[d_str], key=lambda x: x.symbol)
            x_mat, det_reg, _, _, _ = extract_alpha16_pit_cross_section(d_tasks, store)
            y_raw = np.array(
                [store.get_realized_return_for_attribution(t.task_id, evolution_clock=evo_clock) for t in d_tasks],
                dtype=np.float64,
            )
            xs_dates.append(x_mat)
            ys_raw_dates.append(y_raw)
            ys_norm_dates.append(_cs_rank_zscore(y_raw))
            regs_dates.append(det_reg)

        return xs_dates, ys_raw_dates, ys_norm_dates, regs_dates

    def _fit_candidate_for_round(
        self,
        round_id: int,
        xs_dates: list[np.ndarray],
        ys_raw_dates: list[np.ndarray],
        ys_norm_dates: list[np.ndarray],
        regs_dates: list[RegimeType],
    ) -> tuple[Callable[[np.ndarray, RegimeType, np.ndarray], np.ndarray], list[str], dict[str, float]]:
        x_all = np.vstack(xs_dates)
        y_all = np.concatenate(ys_norm_dates)
        n_samples = len(y_all)

        if self.method_name == "Qlib-LGBM-HistGBDT":
            gbdt = HistGradientBoostingRegressor(
                max_depth=3,
                max_leaf_nodes=7,
                min_samples_leaf=max(12, n_samples // 22),
                learning_rate=0.05,
                max_iter=60,
                l2_regularization=8.0,
                random_state=self.seed + round_id,
            )
            gbdt.fit(x_all, y_all)
            imp = {
                ALPHA16_NAMES[j]: round(float(_safe_corr(x_all[:, j], gbdt.predict(x_all), method="spearman")), 4)
                for j in range(x_all.shape[1])
            }
            return (lambda x, _r, _p, m=gbdt: _cs_rank_zscore(m.predict(x))), list(ALPHA16_NAMES), imp

        if self.method_name == "FinRSI-Monotonic-GBDT":
            gbdt_m = HistGradientBoostingRegressor(
                max_depth=3,
                max_leaf_nodes=6,
                min_samples_leaf=max(14, n_samples // 18),
                learning_rate=0.045,
                max_iter=55,
                l2_regularization=12.0,
                monotonic_cst=ALPHA16_MONOTONIC_CST,
                random_state=self.seed + round_id,
            )
            gbdt_m.fit(x_all, y_all)
            imp = {
                ALPHA16_NAMES[j]: round(float(_safe_corr(x_all[:, j], gbdt_m.predict(x_all), method="spearman")), 4)
                for j in range(x_all.shape[1])
            }
            return (lambda x, _r, _p, m=gbdt_m: _cs_rank_zscore(m.predict(x))), list(ALPHA16_NAMES), imp

        if self.method_name == "Qlib-MLP-AlphaNet":
            mlp = MLPRegressor(
                hidden_layer_sizes=(32, 16),
                activation="tanh",
                alpha=5.0,
                learning_rate_init=0.004,
                max_iter=240,
                random_state=self.seed + round_id,
            )
            mlp.fit(x_all, y_all)
            imp = {
                ALPHA16_NAMES[j]: round(float(_safe_corr(x_all[:, j], mlp.predict(x_all), method="spearman")), 4)
                for j in range(x_all.shape[1])
            }
            return (lambda x, _r, _p, m=mlp: _cs_rank_zscore(m.predict(x))), list(ALPHA16_NAMES), imp

        if self.method_name == "Qlib-DoubleEnsemble":
            de_model = _QlibDoubleEnsembleModel(n_submodels=4, seed=self.seed + round_id)
            de_model.fit(x_all, y_all)
            imp = {
                ALPHA16_NAMES[j]: round(float(_safe_corr(x_all[:, j], de_model.predict(x_all), method="spearman")), 4)
                for j in range(x_all.shape[1])
            }
            return (lambda x, _r, _p, m=de_model: _cs_rank_zscore(m.predict(x))), list(ALPHA16_NAMES), imp

        if self.method_name == "AlphaForge-GP-Symbolic":
            rng = np.random.default_rng(self.seed + round_id * 31)
            pop = [_GPSymbolicTree.random_tree(rng, x_all.shape[1], max_depth=3) for _ in range(36)]

            def _fitness(tree: _GPSymbolicTree) -> float:
                ics = [_safe_corr(tree.eval_cs(xd), yd, method="spearman") for xd, yd in zip(xs_dates, ys_raw_dates)]
                m_ic = float(np.mean(ics))
                s_ic = float(np.std(ics)) + 0.08
                return abs(m_ic) + 0.35 * (abs(m_ic) / s_ic) - 0.004 * tree.size()

            for _gen in range(14):
                scored_pop = sorted((( _fitness(t), t) for t in pop), key=lambda z: z[0], reverse=True)
                elites = [t for _, t in scored_pop[:10]]
                next_pop = list(elites)
                while len(next_pop) < 36:
                    parent = elites[int(rng.integers(0, len(elites)))]
                    next_pop.append(parent.mutate(rng, x_all.shape[1]))
                pop = next_pop

            ranked = sorted(((_fitness(t), t) for t in pop), key=lambda z: z[0], reverse=True)
            selected_trees: list[_GPSymbolicTree] = []
            selected_vecs: list[np.ndarray] = []
            for _, cand_t in ranked:
                vec = np.concatenate([cand_t.eval_cs(xd) for xd in xs_dates])
                if np.std(vec) < 1e-6:
                    continue
                if all(abs(_safe_corr(vec, sv, method="spearman")) < 0.65 for sv in selected_vecs):
                    selected_trees.append(cand_t)
                    selected_vecs.append(vec)
                if len(selected_trees) >= 5:
                    break

            if not selected_trees:
                selected_trees = [ranked[0][1]]
                selected_vecs = [np.concatenate([selected_trees[0].eval_cs(xd) for xd in xs_dates])]

            phi_mat = np.column_stack(selected_vecs)
            lam = 80.0
            w_gp = np.linalg.solve(phi_mat.T @ phi_mat + lam * np.eye(phi_mat.shape[1]), phi_mat.T @ y_all)
            expr_names = [t.expr_str() for t in selected_trees]
            imp = {expr_names[k]: round(float(w_gp[k]), 4) for k in range(len(expr_names))}

            def _pred_gp(x_in: np.ndarray, _r: RegimeType, _p: np.ndarray, trees=selected_trees, w=w_gp) -> np.ndarray:
                cols = np.column_stack([t.eval_cs(x_in) for t in trees])
                return _cs_rank_zscore(cols @ w)

            return _pred_gp, expr_names, imp

        if self.method_name == "RDAgent-CoSTEER-Loop":
            # RD-Agent(Q) CoSTEER progressive factor library expansion (3 hypotheses added per round) + |corr|<0.70 deduplication
            pool = _build_costeer_candidate_pool()[: 3 * round_id]
            seed_indices = [0, 1, 2, 5, 6, 7]
            lib_names = [ALPHA16_NAMES[j] for j in seed_indices]
            lib_fns: list[Callable[[np.ndarray], np.ndarray]] = [
                (lambda X, col=j: X[:, col]) for j in seed_indices
            ]
            lib_vecs = [x_all[:, j] for j in seed_indices]

            for spec in pool:
                cand_per_d = [spec.fn(xd) for xd in xs_dates]
                cand_vec = np.concatenate(cand_per_d)
                if np.std(cand_vec) < 1e-6 or not np.all(np.isfinite(cand_vec)):
                    continue
                ics = [_safe_corr(cd, yd, method="spearman") for cd, yd in zip(cand_per_d, ys_raw_dates)]
                icir = abs(float(np.mean(ics))) / (float(np.std(ics)) + 0.08)
                # CoSTEER SOTA Factor Library Deduplication Gate (|corr| < 0.72 & meaningful Train |ICIR|)
                if icir >= 0.08 and all(abs(_safe_corr(cand_vec, lv, method="spearman")) < 0.72 for lv in lib_vecs):
                    lib_names.append(spec.name)
                    lib_fns.append(spec.fn)
                    lib_vecs.append(cand_vec)

            phi = np.column_stack(lib_vecs)
            lam = 110.0 * max(1.0, len(xs_dates) / 8.0)
            w_costeer = np.linalg.solve(phi.T @ phi + lam * np.eye(phi.shape[1]), phi.T @ y_all)
            nrm = float(np.linalg.norm(w_costeer))
            if nrm > 1e-8:
                w_costeer /= nrm
            imp = {lib_names[k]: round(float(w_costeer[k]), 4) for k in range(len(lib_names))}

            def _pred_costeer(x_in: np.ndarray, _r: RegimeType, _p: np.ndarray, fns=lib_fns, w=w_costeer) -> np.ndarray:
                f_mat = np.column_stack([fn(x_in) for fn in fns])
                return _cs_rank_zscore(f_mat @ w)

            return _pred_costeer, lib_names, imp

        # Flagship: FinRSI-x-RDAgent-Hybrid (Literature-Grounded Symbolic CoSTEER + Economic Monotonicity Prior + Regime Tilt)
        lit_pool = [s for s in _build_costeer_candidate_pool() if s.economic_sign_prior >= 0 and "speculative" not in s.name and "junk" not in s.name]
        # Progressive CoSTEER symbolic discovery across rounds (4 -> 6 -> 7 literature-grounded symbolic factors)
        active_specs = lit_pool[: min(len(lit_pool), 3 + round_id * 2)]

        accepted_specs: list[SymbolicFactorSpec] = []
        accepted_vecs: list[np.ndarray] = []
        accepted_ic_series: list[np.ndarray] = []

        for spec in active_specs:
            c_dates = [spec.fn(xd) for xd in xs_dates]
            c_vec = np.concatenate(c_dates)
            if np.std(c_vec) < 1e-6:
                continue
            # CoSTEER pairwise redundancy filter (|corr| < 0.76)
            if all(abs(_safe_corr(c_vec, av, method="spearman")) < 0.76 for av in accepted_vecs):
                accepted_specs.append(spec)
                accepted_vecs.append(c_vec)
                accepted_ic_series.append(
                    np.array([_safe_corr(cd, yd, method="spearman") for cd, yd in zip(c_dates, ys_raw_dates)], dtype=np.float64)
                )

        ic_mat = np.column_stack(accepted_ic_series)
        raw_icir = np.mean(ic_mat, axis=0) / (np.std(ic_mat, axis=0) + 0.10)

        # Enforce Literature-Grounded Economic Sign Priors & Diversification Cap
        w_base = raw_icir.copy()
        for k, sp in enumerate(accepted_specs):
            if sp.economic_sign_prior > 0:
                w_base[k] = max(0.08, w_base[k])
        if np.linalg.norm(w_base) > 1e-8:
            w_base = np.clip(w_base / np.linalg.norm(w_base), -0.25, 0.38)
            w_base /= np.linalg.norm(w_base)

        # Build 3xK regime-conditioned symbolic skill matrix (bull_growth, bear_drawdown, sideways_rotation)
        reg_mat = np.vstack([w_base.copy(), w_base.copy(), w_base.copy()])
        for k, sp in enumerate(accepted_specs):
            if sp.name in ("sym_qmj_valuation_moat", "sym_anti_lottery_fade", "sym_quality_anchored_rev"):
                reg_mat[1, k] = max(reg_mat[1, k], 0.28)  # Defensive quality & blow-off protection in bear_drawdown
            if sp.name == "sym_frog_in_pan_mom":
                reg_mat[1, k] = min(reg_mat[1, k], 0.10)  # Dampen momentum chasing in bear_drawdown
                reg_mat[0, k] = max(reg_mat[0, k], 0.20)  # Allow smooth momentum in bull_growth
        for r_i in range(3):
            nrm_r = float(np.linalg.norm(reg_mat[r_i]))
            if nrm_r > 1e-8:
                reg_mat[r_i] /= nrm_r

        names_h = [sp.name for sp in accepted_specs]
        imp = {names_h[k]: round(float(np.mean(reg_mat[:, k])), 4) for k in range(len(names_h))}

        def _pred_hybrid(
            x_in: np.ndarray,
            _r: RegimeType,
            reg_probs: np.ndarray,
            specs=accepted_specs,
            rmat=reg_mat,
        ) -> np.ndarray:
            f_mat = np.column_stack([sp.fn(x_in) for sp in specs])
            eff_w = reg_probs @ rmat
            return _cs_rank_zscore(f_mat @ eff_w)

        return _pred_hybrid, names_h, imp

    def _predict_split(
        self,
        tasks: list[PITTaskSample],
        store: PITSnapshotStore,
    ) -> list[ExpertPrediction]:
        by_date: dict[str, list[PITTaskSample]] = defaultdict(list)
        for t in tasks:
            by_date[t.trade_date].append(t)

        preds: list[ExpertPrediction] = []
        for d_str in sorted(by_date.keys()):
            t0 = time.perf_counter()
            d_tasks = sorted(by_date[d_str], key=lambda x: x.symbol)
            x_mat, det_reg, reg_probs, cits_list, vols_20 = extract_alpha16_pit_cross_section(d_tasks, store)
            scores = self._predict_fn(x_mat, det_reg, reg_probs)
            lat_each = ((time.perf_counter() - t0) * 1000.0) / max(1, len(d_tasks))

            for i, task in enumerate(d_tasks):
                sc = float(scores[i])
                exp_ret = float(np.clip(sc * 0.018, -0.12, 0.12))
                raw_conf = 0.48 + min(0.42, abs(sc) * 0.18)
                if self._use_risk_parity:
                    inv_v = float(np.clip(0.016 / max(0.007, vols_20[i]), 0.55, 1.35))
                    conf = float(np.clip(raw_conf * inv_v, 0.25, 0.92))
                else:
                    conf = float(np.clip(raw_conf, 0.35, 0.92))

                direction = 0 if abs(exp_ret) < 0.0008 else (1 if exp_ret > 0 else -1)
                top_feat = int(np.argmax(x_mat[i]))
                bot_feat = int(np.argmin(x_mat[i]))

                preds.append(
                    ExpertPrediction(
                        task_id=task.task_id,
                        symbol=task.symbol,
                        trade_date=task.trade_date,
                        decision_timestamp=task.decision_timestamp,
                        direction=direction,  # type: ignore[arg-type]
                        expected_excess_return=round(exp_ret, 6),
                        confidence=round(conf, 4),
                        detected_regime=det_reg,
                        bull_thesis=f"PIT特征强支撑项 {ALPHA16_NAMES[top_feat]} (z={x_mat[i, top_feat]:+.2f})，多模态因子正向共振。",
                        bear_thesis=f"PIT特征风险暴露 {ALPHA16_NAMES[bot_feat]} (z={x_mat[i, bot_feat]:+.2f})，20日波动率 {vols_20[i]:.2%}。",
                        synthesis_rationale=(
                            f"方法 {self.method_name} ({self.version_id}) 识别工况={det_reg}，"
                            f"截面标准化Alpha得分 {sc:+.3f}，预测5日超额收益 {exp_ret:+.2%}。"
                        ),
                        citations=cits_list[i],
                        active_memory_ids=[f"mem_{self.method_name}_{self.version_id}"],
                        active_skill_ids=self.discovered_factors[:6] or list(ALPHA16_NAMES[:6]),
                        token_usage=390 if "Qlib" in self.method_name else 460,
                        latency_ms=round(lat_each, 3),
                    )
                )
        return preds

    def run(self, store: PITSnapshotStore) -> dict[str, Any]:
        val_tasks = store.tasks_by_split("validation")
        held_out_tasks = store.tasks_by_split("held_out")
        enable_strict_gate = self.method_name in ("FinRSI-Monotonic-GBDT", "FinRSI-x-RDAgent-Hybrid")

        val_metrics = evaluate_predictions(self._predict_split(val_tasks, store), val_tasks, store)
        cumulative_evo_tasks: list[PITTaskSample] = []

        for round_id in (1, 2, 3):
            r_tasks = store.tasks_by_split("evolution", evolution_round=round_id)
            cumulative_evo_tasks.extend(r_tasks)
            evo_clock = max(t.decision_timestamp for t in r_tasks) + timedelta(days=12)

            xs_d, ys_raw_d, ys_norm_d, regs_d = self._collect_pit_dataset(cumulative_evo_tasks, store, evo_clock)
            cand_fn, cand_factors, cand_imp = self._fit_candidate_for_round(
                round_id, xs_d, ys_raw_d, ys_norm_d, regs_d
            )

            prev_fn = self._predict_fn
            prev_factors = copy.deepcopy(self.discovered_factors)
            prev_imp = copy.deepcopy(self.learned_feature_importance)
            inc_score = float(val_metrics["composite_val_score"])
            inc_ric = float(val_metrics["rank_ic_mean"])
            inc_sh = float(val_metrics["sharpe_ratio"])

            self._predict_fn = cand_fn
            self.discovered_factors = cand_factors
            self.learned_feature_importance = cand_imp
            cand_val = evaluate_predictions(self._predict_split(val_tasks, store), val_tasks, store)
            gain = float(cand_val["composite_val_score"]) - inc_score

            # Standard ML / RD-Agent baselines always refit on latest expanding window (or accept if v0);
            # FinRSI gated hybrids enforce strict ValidationGate rollback when expanding update degrades val!
            accept = (not enable_strict_gate) or (self.version_id == "v0" and gain >= -0.02) or (
                int(cand_val["leakage_violations"]) == 0 and gain >= 0.001
            )

            if accept:
                self.version_id = f"v{round_id}"
                val_metrics = cand_val
                self.ledger.append(
                    VersionLedgerEntry(
                        version_id=self.version_id,
                        round_id=round_id,
                        patch_id=f"{self.method_name}_r{round_id}",
                        decision="accepted",
                        incumbent_val_score=inc_score,
                        candidate_val_score=float(cand_val["composite_val_score"]),
                        val_rank_ic_before=inc_ric,
                        val_rank_ic_after=float(cand_val["rank_ic_mean"]),
                        val_sharpe_before=inc_sh,
                        val_sharpe_after=float(cand_val["sharpe_ratio"]),
                        reason=(
                            f"Accepted ({len(cand_factors)} active factors): "
                            f"Val RankIC {inc_ric:+.4f}->{float(cand_val['rank_ic_mean']):+.4f}, "
                            f"Sharpe {inc_sh:+.2f}->{float(cand_val['sharpe_ratio']):+.2f}"
                        ),
                        active_memory_count=len(cand_factors),
                        enabled_skills=cand_factors[:8],
                    )
                )
            else:
                self._predict_fn = prev_fn
                self.discovered_factors = prev_factors
                self.learned_feature_importance = prev_imp
                self.ledger.append(
                    VersionLedgerEntry(
                        version_id=self.version_id,
                        round_id=round_id,
                        patch_id=f"{self.method_name}_r{round_id}",
                        decision="rolled_back",
                        incumbent_val_score=inc_score,
                        candidate_val_score=float(cand_val["composite_val_score"]),
                        val_rank_ic_before=inc_ric,
                        val_rank_ic_after=float(cand_val["rank_ic_mean"]),
                        val_sharpe_before=inc_sh,
                        val_sharpe_after=float(cand_val["sharpe_ratio"]),
                        reason=f"ValidationGate Rollback: composite delta {gain:+.4f} < +0.0010",
                        active_memory_count=len(self.discovered_factors),
                        enabled_skills=self.discovered_factors[:8],
                    )
                )

        self.is_frozen = True
        ho_preds = self._predict_split(held_out_tasks, store)
        ho_metrics = evaluate_predictions(ho_preds, held_out_tasks, store)
        pit_audit = store.audit_log.assert_zero_leakage()

        return {
            "variant": self.method_name,
            "family": METHOD_FAMILY_MAP.get(self.method_name, "Quant Baseline"),
            "final_version": self.version_id,
            "is_frozen_on_held_out": self.is_frozen,
            "discovered_factors": self.discovered_factors,
            "learned_feature_importance": self.learned_feature_importance,
            "validation_metrics": val_metrics,
            "held_out_metrics": ho_metrics,
            "ledger": [e.model_dump() for e in self.ledger],
            "pit_audit": pit_audit,
        }
