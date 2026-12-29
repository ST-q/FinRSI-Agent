"""Concurrent Multi-Strategy RSI & Quantitative Alpha Arena for Open-World Stock Prediction.

Benchmarks 9 distinct Point-in-Time alpha & Recursive Self-Improvement paradigms across both
synthetic multi-regime and real 5-sector 28-stock A-share multi-modal (OHLCV + CNINFO Filings + Events) datasets:
1. `Static-Baseline`: Un-evolved static weights
2. `Single-Turn-Reflection`: In-task confidence dampening without cross-cycle memory
3. `RSI-Memory-Only`: Persistent L2 memory rules with frozen skill operators
4. `RSI-Ungated-NoRollback`: Memory + skill updates without ValidationGate rollback
5. `FinRSI-Full-Gated`: Rule-based 3-round gated memory + skill evolution
6. `CS-SparseIC-RSI`: Pooled L1 soft-thresholded RankIC-IR sparse skill learner + ValidationGate
7. `Recency-Adaptive-RSI`: Exponential-decay recency-weighted ICIR learner for macro regime shifts
8. `Pooled-Ridge-RiskParity-RSI`: Collinearity-aware high-regularization pooled Ridge + inverse-vol sizing
9. `Hypothesis-Tournament-RSI`: Multi-estimator evolutionary tournament gated by ValidationGate & rollback
"""

from __future__ import annotations

from collections import defaultdict
import copy
from datetime import datetime, timedelta
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.stats import rankdata

from finrsi.evaluator import _safe_corr, evaluate_predictions
from finrsi.pit_data import PITSnapshotStore
from finrsi.schemas import (
    EvidenceCitation,
    ExpertPrediction,
    PITTaskSample,
    RegimeType,
    VersionLedgerEntry,
)


FACTOR_NAMES: tuple[str, ...] = (
    "rev_5d_sector_neutral",      # Short-term 5d sector-neutral mean-reversion (-ret_5d_sec_adj)
    "mom_20d_risk_adj",           # Medium-term 20d risk-adjusted excess momentum (ret_20d / vol_20d)
    "turnover_shock_fade",        # Log 5d/20d turnover ratio (-log(turn_5d / turn_20d); sign learned from data!)
    "vol_price_divergence",       # Price-volume rank correlation (-corr(ret, vol); sign learned from data!)
    "sector_momentum_10d",        # 10-day sector-level leadership rotation momentum
    "pead_profit_surprise",       # CNINFO-gated Post-Earnings Announcement Drift (fresh net_profit_yoy)
    "roe_margin_quality_moat",    # CNINFO-gated ROE + Gross Margin - Debt quality moat
    "verified_catalyst_alpha",    # Reliability-gated PIT disclosure event minus volume-hype trap
)


def _cs_rank_zscore(arr: np.ndarray) -> np.ndarray:
    """Rank-based cross-sectional normalization in [-2.0, +2.0], invariant to outliers."""
    n = len(arr)
    if n <= 2 or np.std(arr) < 1e-12:
        return np.zeros(n, dtype=np.float64)
    ranks = rankdata(arr, method="average")
    u = (ranks - 0.5) / n
    return np.clip((u - 0.5) * 3.4641016, -2.5, 2.5)


def _soft_threshold(vec: np.ndarray, tau: float) -> np.ndarray:
    """L1 soft-thresholding operator shrinking noisy low-|ICIR| factors strictly to zero."""
    return np.sign(vec) * np.maximum(0.0, np.abs(vec) - tau)


def extract_cross_sectional_pit_features(
    date_tasks: list[PITTaskSample],
    store: PITSnapshotStore,
) -> tuple[np.ndarray, RegimeType, np.ndarray, list[list[EvidenceCitation]], np.ndarray]:
    """Extracts an (N_stocks, 8) cross-sectionally normalized PIT feature matrix for a single trade_date."""
    n = len(date_tasks)
    raw = np.zeros((n, len(FACTOR_NAMES)), dtype=np.float64)
    vols_20 = np.ones(n, dtype=np.float64) * 0.018
    citations_per_task: list[list[EvidenceCitation]] = []
    sectors: list[str] = []

    raw_ret5 = np.zeros(n, dtype=np.float64)
    raw_ret10 = np.zeros(n, dtype=np.float64)
    mkt_series_ref: np.ndarray | None = None

    for i, task in enumerate(date_tasks):
        cutoff = task.decision_timestamp
        bars = store.get_bars(task.symbol, as_of=cutoff, lookback=30, caller="multi_strategy_pit")
        filings = store.get_filings(task.symbol, as_of=cutoff, lookback=2, caller="multi_strategy_pit")
        events = store.get_events(task.symbol, as_of=cutoff, lookback_days=12, caller="multi_strategy_pit")

        latest_bar = bars[-1]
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


class DataDrivenRSIStrategyRunner:
    """Data-driven RSI skill learner with soft-thresholding sparsity & ValidationGate rollback."""

    def __init__(
        self,
        strategy_mode: str,
        enable_validation_gate: bool = True,
        min_val_improvement: float = 0.002,
    ) -> None:
        self.strategy_mode = strategy_mode
        self.enable_validation_gate = enable_validation_gate
        self.min_val_improvement = min_val_improvement
        self.is_frozen = False

        init_row = np.array([-0.30, 0.15, 0.0, 0.0, 0.10, 0.10, 0.05, 0.20], dtype=np.float64)
        init_row /= np.linalg.norm(init_row)
        self.regime_weights = np.vstack([init_row.copy(), init_row.copy(), init_row.copy()])
        self.use_risk_parity_conf = False
        self.version_id = "v0"
        self.ledger: list[VersionLedgerEntry] = []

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
            x_mat, det_reg, reg_probs, cits_list, vols_20 = extract_cross_sectional_pit_features(
                d_tasks, store
            )
            eff_w = reg_probs @ self.regime_weights
            scores = x_mat @ eff_w
            lat_each = ((time.perf_counter() - t0) * 1000.0) / max(1, len(d_tasks))

            for i, task in enumerate(d_tasks):
                sc = float(scores[i])
                exp_ret = float(np.clip(sc * 0.018, -0.12, 0.12))
                raw_conf = 0.48 + min(0.42, abs(sc) * 0.18)
                if self.use_risk_parity_conf:
                    inv_v = float(np.clip(0.016 / max(0.007, vols_20[i]), 0.55, 1.35))
                    conf = float(np.clip(raw_conf * inv_v, 0.25, 0.92))
                else:
                    conf = float(np.clip(raw_conf, 0.35, 0.92))

                direction = 0 if abs(exp_ret) < 0.0008 else (1 if exp_ret > 0 else -1)
                contrib = x_mat[i] * eff_w
                top_pos_idx = int(np.argmax(contrib))
                top_neg_idx = int(np.argmin(contrib))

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
                        bull_thesis=f"截面主导正贡献技能 {FACTOR_NAMES[top_pos_idx]} (z={x_mat[i, top_pos_idx]:+.2f})，PIT多模态信号共振。",
                        bear_thesis=f"主要风险约束项 {FACTOR_NAMES[top_neg_idx]} (z={x_mat[i, top_neg_idx]:+.2f})，近20日波动率 {vols_20[i]:.2%}。",
                        synthesis_rationale=(
                            f"策略 {self.strategy_mode} ({self.version_id}) 因果工况={det_reg} "
                            f"(p_bull={reg_probs[0]:.2f}, p_bear={reg_probs[1]:.2f})，预测5日超额 {exp_ret:+.2%}。"
                        ),
                        citations=cits_list[i],
                        active_memory_ids=[f"mem_{self.strategy_mode}_{self.version_id}"],
                        active_skill_ids=[FACTOR_NAMES[j] for j in range(len(FACTOR_NAMES)) if abs(eff_w[j]) > 0.04],
                        token_usage=430,
                        latency_ms=round(lat_each, 3),
                    )
                )
        return preds

    @staticmethod
    def _normalize_rows(mat: np.ndarray) -> np.ndarray:
        out = mat.copy()
        for r in range(out.shape[0]):
            nrm = float(np.linalg.norm(out[r]))
            if nrm > 1e-8:
                out[r] /= nrm
        return out

    def _compute_estimators(
        self,
        observed_tasks: list[PITTaskSample],
        store: PITSnapshotStore,
        evo_clock: datetime,
    ) -> dict[str, np.ndarray]:
        """Computes 4 distinct purely data-driven factor weight estimators strictly from realized PIT tasks."""
        by_date: dict[str, list[PITTaskSample]] = defaultdict(list)
        for t in observed_tasks:
            by_date[t.trade_date].append(t)

        xs_all: list[np.ndarray] = []
        ys_all: list[np.ndarray] = []
        reg_idx_all: list[int] = []
        per_date_ic: list[np.ndarray] = []

        for d_str in sorted(by_date.keys()):
            d_tasks = sorted(by_date[d_str], key=lambda x: x.symbol)
            x_mat, det_reg, _, _, _ = extract_cross_sectional_pit_features(d_tasks, store)
            y_vec = np.array(
                [store.get_realized_return_for_attribution(t.task_id, evolution_clock=evo_clock) for t in d_tasks],
                dtype=np.float64,
            )
            xs_all.append(x_mat)
            ys_all.append(_cs_rank_zscore(y_vec))
            r_idx = 0 if det_reg == "bull_growth" else (1 if det_reg == "bear_drawdown" else 2)
            reg_idx_all.append(r_idx)
            per_date_ic.append(
                np.array([_safe_corr(x_mat[:, j], y_vec, method="spearman") for j in range(x_mat.shape[1])])
            )

        ic_mat = np.vstack(per_date_ic)
        n_dates = len(ic_mat)

        # 1. Pooled L1 Soft-Thresholded Sparse ICIR (eliminates noisy near-zero factors!)
        pooled_mean = np.mean(ic_mat, axis=0)
        pooled_std = np.std(ic_mat, axis=0) + 0.10
        w_sparse_pooled = _soft_threshold(pooled_mean / pooled_std, tau=0.08)
        if np.linalg.norm(w_sparse_pooled) < 1e-6:
            w_sparse_pooled = pooled_mean / pooled_std

        mat_sparse = np.vstack([w_sparse_pooled, w_sparse_pooled, w_sparse_pooled])
        # Gentle regime specialization ONLY when regime has >= 6 observed rebalance periods
        for r_i in range(3):
            r_mask = [idx for idx, rv in enumerate(reg_idx_all) if rv == r_i]
            if len(r_mask) >= 6:
                r_icir = _soft_threshold(
                    np.mean(ic_mat[r_mask], axis=0) / (np.std(ic_mat[r_mask], axis=0) + 0.12),
                    tau=0.08,
                )
                if np.linalg.norm(r_icir) > 1e-6:
                    mat_sparse[r_i] = 0.60 * w_sparse_pooled + 0.40 * r_icir

        # 2. Exponential Recency-Weighted Sparse ICIR + Sub-Window Sign Invariance
        decay_t = np.exp(np.linspace(-1.6, 0.0, n_dates))
        decay_t /= np.sum(decay_t)
        rec_mean = decay_t @ ic_mat
        mid = max(2, n_dates // 2)
        early_m = np.mean(ic_mat[:mid], axis=0)
        late_m = np.mean(ic_mat[mid:], axis=0)
        # Penalize factors that flipped sign sharply toward zero in recent half
        sign_agree = np.where(early_m * late_m >= -0.0002, 1.0, 0.35)
        w_recency = _soft_threshold((rec_mean / pooled_std) * sign_agree, tau=0.06)
        if np.linalg.norm(w_recency) < 1e-6:
            w_recency = rec_mean / pooled_std
        mat_recency = np.vstack([w_recency, w_recency, w_recency])

        # 3. High-Regularization Pooled Cross-Sectional Ridge (handles collinearity across 8 factors)
        x_stack = np.vstack(xs_all)
        y_stack = np.concatenate(ys_all)
        lam = 140.0 * max(1.0, n_dates / 8.0)
        w_ridge = np.linalg.solve(
            x_stack.T @ x_stack + lam * np.eye(x_stack.shape[1]),
            x_stack.T @ y_stack,
        )
        mat_ridge = np.vstack([w_ridge, w_ridge, w_ridge])
        for r_i in range(3):
            r_mask = [idx for idx, rv in enumerate(reg_idx_all) if rv == r_i]
            if len(r_mask) >= 6:
                xr = np.vstack([xs_all[idx] for idx in r_mask])
                yr = np.concatenate([ys_all[idx] for idx in r_mask])
                wr = np.linalg.solve(xr.T @ xr + lam * np.eye(xr.shape[1]), xr.T @ yr)
                mat_ridge[r_i] = 0.60 * w_ridge + 0.40 * wr

        # 4. Fundamental + Medium-Term Trend Sparse Core (masks out high-noise short-term reversal cols 0 & 3)
        core_mask = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.5, 1.0], dtype=np.float64)
        w_core = _soft_threshold(rec_mean / pooled_std, tau=0.05) * core_mask
        if np.linalg.norm(w_core) < 1e-6:
            w_core = (pooled_mean / pooled_std) * core_mask
        mat_core = np.vstack([w_core, w_core, w_core])

        # 5. Economically-Constrained Neuro-Symbolic Estimator (EconPrior-Constrained-RSI):
        # Enforces first-principles financial monotonicity priors (Profitability ROE Moat >= 0,
        # CNINFO PEAD >= 0, Verified Catalyst >= 0, Turnover Blow-Off Fade >= 0) and diversification
        # cap (max single-factor share <= 0.45) so temporary thematic bubbles never invert quality signs!
        econ_raw = (pooled_mean / pooled_std).copy()
        # Cols [2:turnover_fade, 5:pead, 6:roe_moat, 7:verified_catalyst] must satisfy w >= 0
        for must_non_neg in (2, 5, 6, 7):
            econ_raw[must_non_neg] = max(0.05, econ_raw[must_non_neg])
        # Cap any single factor before normalization to prevent 85%+ single-factor concentration
        econ_norm_pre = np.linalg.norm(econ_raw)
        if econ_norm_pre > 1e-8:
            econ_raw = np.clip(econ_raw / econ_norm_pre, -0.35, 0.45)
        mat_econ = np.vstack([econ_raw, econ_raw, econ_raw])
        # In bear_drawdown (row 1), boost defensive ROE quality & turnover fade, dampen momentum chasing
        mat_econ[1, 6] = max(mat_econ[1, 6], 0.30)
        mat_econ[1, 2] = max(mat_econ[1, 2], 0.20)
        mat_econ[1, 4] = min(mat_econ[1, 4], 0.15)
        mat_econ[1, 0] = max(mat_econ[1, 0], 0.15)

        return {
            "sparse_ic": self._normalize_rows(mat_sparse),
            "recency_ic": self._normalize_rows(mat_recency),
            "pooled_ridge": self._normalize_rows(mat_ridge),
            "core_subset": self._normalize_rows(mat_core),
            "econ_constrained": self._normalize_rows(mat_econ),
        }

    def run(self, store: PITSnapshotStore) -> dict[str, Any]:
        val_tasks = store.tasks_by_split("validation")
        held_out_tasks = store.tasks_by_split("held_out")

        def _eval_val() -> dict[str, Any]:
            return evaluate_predictions(self._predict_split(val_tasks, store), val_tasks, store)

        val_metrics = _eval_val()
        cumulative_evo_tasks: list[PITTaskSample] = []

        for round_id in (1, 2, 3):
            r_tasks = store.tasks_by_split("evolution", evolution_round=round_id)
            cumulative_evo_tasks.extend(r_tasks)
            evo_clock = max(t.decision_timestamp for t in r_tasks) + timedelta(days=12)

            ests = self._compute_estimators(cumulative_evo_tasks, store, evo_clock)

            prev_w = copy.deepcopy(self.regime_weights)
            prev_rp = self.use_risk_parity_conf
            inc_score = float(val_metrics["composite_val_score"])
            inc_ric = float(val_metrics["rank_ic_mean"])
            inc_sh = float(val_metrics["sharpe_ratio"])

            if self.strategy_mode == "Hypothesis-Tournament-RSI":
                pool = [
                    (f"H_r{round_id}_sparse_ic", ests["sparse_ic"], True),
                    (f"H_r{round_id}_recency_invariant", ests["recency_ic"], True),
                    (f"H_r{round_id}_pooled_ridge", ests["pooled_ridge"], True),
                    (f"H_r{round_id}_fundamental_trend_core", ests["core_subset"], True),
                ]
            elif self.strategy_mode == "CS-SparseIC-RSI":
                pool = [(f"CS-SparseIC_r{round_id}", ests["sparse_ic"], False)]
            elif self.strategy_mode == "Recency-Adaptive-RSI":
                pool = [(f"Recency-Adaptive_r{round_id}", ests["recency_ic"], True)]
            elif self.strategy_mode == "EconPrior-Constrained-RSI":
                pool = [(f"EconPrior-Constrained_r{round_id}", ests["econ_constrained"], True)]
            else:
                pool = [(f"Pooled-Ridge_r{round_id}", ests["pooled_ridge"], True)]

            best_cand: tuple[str, np.ndarray, bool, dict[str, Any]] | None = None
            for p_name, p_mat, rp_flag in pool:
                # In R1 replace un-evolved prior directly; in R2-R3 blend smoothly with incumbent
                cand_mat = p_mat if self.version_id == "v0" else self._normalize_rows(0.25 * prev_w + 0.75 * p_mat)
                self.regime_weights = cand_mat
                self.use_risk_parity_conf = rp_flag
                cm = _eval_val()
                gain = float(cm["composite_val_score"]) - inc_score

                if (not self.enable_validation_gate) or (
                    int(cm["leakage_violations"]) == 0 and gain >= self.min_val_improvement
                ):
                    if best_cand is None or float(cm["composite_val_score"]) > float(best_cand[3]["composite_val_score"]):
                        best_cand = (p_name, copy.deepcopy(cand_mat), rp_flag, cm)
                else:
                    self.ledger.append(
                        VersionLedgerEntry(
                            version_id=self.version_id,
                            round_id=round_id,
                            patch_id=p_name,
                            decision="rolled_back",
                            incumbent_val_score=inc_score,
                            candidate_val_score=float(cm["composite_val_score"]),
                            val_rank_ic_before=inc_ric,
                            val_rank_ic_after=float(cm["rank_ic_mean"]),
                            val_sharpe_before=inc_sh,
                            val_sharpe_after=float(cm["sharpe_ratio"]),
                            reason=f"Rolled back: composite delta {gain:+.4f} < +{self.min_val_improvement:.4f}",
                            active_memory_count=3,
                            enabled_skills=list(FACTOR_NAMES),
                        )
                    )

            if best_cand is not None:
                win_name, win_w, win_rp, win_m = best_cand
                self.regime_weights = win_w
                self.use_risk_parity_conf = win_rp
                self.version_id = f"v{round_id}"
                val_metrics = win_m
                self.ledger.append(
                    VersionLedgerEntry(
                        version_id=self.version_id,
                        round_id=round_id,
                        patch_id=win_name,
                        decision="accepted",
                        incumbent_val_score=inc_score,
                        candidate_val_score=float(win_m["composite_val_score"]),
                        val_rank_ic_before=inc_ric,
                        val_rank_ic_after=float(win_m["rank_ic_mean"]),
                        val_sharpe_before=inc_sh,
                        val_sharpe_after=float(win_m["sharpe_ratio"]),
                        reason=(
                            f"Accepted: composite +{float(win_m['composite_val_score']) - inc_score:.4f} "
                            f"(RankIC {inc_ric:+.4f}->{float(win_m['rank_ic_mean']):+.4f}, Sharpe {inc_sh:+.2f}->{float(win_m['sharpe_ratio']):+.2f})"
                        ),
                        active_memory_count=3,
                        enabled_skills=list(FACTOR_NAMES),
                    )
                )
            else:
                self.regime_weights = prev_w
                self.use_risk_parity_conf = prev_rp

        self.is_frozen = True
        ho_preds = self._predict_split(held_out_tasks, store)
        ho_metrics = evaluate_predictions(ho_preds, held_out_tasks, store)
        pit_audit = store.audit_log.assert_zero_leakage()

        return {
            "variant": self.strategy_mode,
            "final_version": self.version_id,
            "is_frozen_on_held_out": self.is_frozen,
            "learned_regime_weights": {
                reg: {FACTOR_NAMES[j]: round(float(self.regime_weights[r_i, j]), 4) for j in range(len(FACTOR_NAMES))}
                for r_i, reg in enumerate(("bull_growth", "bear_drawdown", "sideways_rotation"))
            },
            "validation_metrics": val_metrics,
            "held_out_metrics": ho_metrics,
            "ledger": [e.model_dump() for e in self.ledger],
            "pit_audit": pit_audit,
        }


def run_multi_strategy_arena(
    store: PITSnapshotStore,
    benchmark_label: str,
    baseline_results: list[dict[str, Any]] | None = None,
    include_quant_ml_zoo: bool = True,
    live_llm_configs: list[tuple[str, str]] | None = None,
    api_key: str | None = None,
    output_json: Path | None = None,
    output_md: Path | None = None,
) -> dict[str, Any]:
    from finrsi.llm_client import OpenAICompatibleLLMClient
    from finrsi.online_evolution import AQuASealedDSLFrozenRunner, FinEvoMarketAdaptiveAgent
    from finrsi.quant_baselines import METHOD_FAMILY_MAP, QuantMLAndAgentBaselineRunner

    results: list[dict[str, Any]] = []
    for base_r in list(baseline_results or []):
        r_copy = dict(base_r)
        r_copy.setdefault("family", METHOD_FAMILY_MAP.get(r_copy["variant"], "1. Agent Ablation"))
        results.append(r_copy)

    if include_quant_ml_zoo:
        for ml_method in (
            "Qlib-LGBM-HistGBDT",
            "Qlib-MLP-AlphaNet",
            "Qlib-DoubleEnsemble",
            "AlphaForge-GP-Symbolic",
            "RDAgent-CoSTEER-Loop",
        ):
            store.audit_log.entries.clear()
            q_runner = QuantMLAndAgentBaselineRunner(method_name=ml_method)
            results.append(q_runner.run(store))

        # Explicit reproduction of AQuA (arXiv:2608.12841v3): Offline sealed-sandbox DSL search, frozen on test
        store.audit_log.entries.clear()
        aqua_runner = AQuASealedDSLFrozenRunner()
        results.append(aqua_runner.run(store))

    for mode in (
        "CS-SparseIC-RSI",
        "Recency-Adaptive-RSI",
        "Pooled-Ridge-RiskParity-RSI",
        "Hypothesis-Tournament-RSI",
        "EconPrior-Constrained-RSI",
    ):
        store.audit_log.entries.clear()
        runner = DataDrivenRSIStrategyRunner(strategy_mode=mode, enable_validation_gate=True)
        res = runner.run(store)
        res["family"] = METHOD_FAMILY_MAP.get(mode, "4. FinRSI Statistical")
        results.append(res)

    if include_quant_ml_zoo:
        for hybrid_method in (
            "FinRSI-Monotonic-GBDT",
            "FinRSI-x-RDAgent-Hybrid",
        ):
            store.audit_log.entries.clear()
            h_runner = QuantMLAndAgentBaselineRunner(method_name=hybrid_method)
            results.append(h_runner.run(store))

        # Continual Online Market-Behavior-Adaptive Self-Evolving Financial AI (Causal Prequential Protocol, 0% leakage)
        store.audit_log.entries.clear()
        finevo_det = FinEvoMarketAdaptiveAgent(
            variant_name="FinEvo-BehaviorAdaptive-Online",
            use_live_llm=False,
        )
        results.append(finevo_det.run(store))

        if live_llm_configs:
            for v_name, model_id in live_llm_configs:
                client = OpenAICompatibleLLMClient(api_key=api_key, model=model_id)
                if client.is_configured:
                    store.audit_log.entries.clear()
                    finevo_llm = FinEvoMarketAdaptiveAgent(
                        variant_name=v_name,
                        llm_client=client,
                        use_live_llm=True,
                        llm_call_interval_held_out=5,
                    )
                    results.append(finevo_llm.run(store))

    lines = [
        f"# FinRSI-Agent Comprehensive Quant ML, RD-Agent/Qlib & RSI Arena ({benchmark_label})",
        "",
        "## 1. Cross-Sectional Factor Alpha, Sector-Neutral IC, & 5-Quantile Stratification (Qlib / Institutional Protocol)",
        "",
        "| Family | Method / Variant | IC | RankIC | RankIC IR | NW t-Stat | Sec-Neutral RankIC | Q-Mono | Q5-Q1 Spread | Qlib Long-Only Excess | Long-Only IR | L/S Sharpe | Sortino | PSR | Max DD | PIT Leakage |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        m = r["held_out_metrics"]
        fam = r.get("family", "-")
        lines.append(
            f"| {fam} | **{r['variant']}** | {m['ic_mean']:+.4f} | "
            f"**{m['rank_ic_mean']:+.4f}** | {m['rank_ic_ir']:+.2f} | {m.get('nw_t_stat_rank_ic', 0.0):+.2f} | "
            f"{m.get('sector_neutral_rank_ic', 0.0):+.4f} | {m.get('quantile_monotonicity', 0.0):+.2f} | "
            f"{m.get('q5_q1_spread_ann', 0.0):+.2%} | **{m.get('long_only_excess_ann_ret', 0.0):+.2%}** | "
            f"{m.get('long_only_ir', 0.0):+.2f} | **{m['sharpe_ratio']:+.2f}** | "
            f"{m.get('sortino_ratio', 0.0):+.2f} | {m.get('probabilistic_sharpe_ratio', 0.5):.1%} | "
            f"{m['max_drawdown']:.2%} | `{m['leakage_violations']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Cross-Regime Generalization & Process Verification Breakdown",
            "",
            "| Method / Variant | Dir Acc | Process Score | `bull_growth` RankIC | `bear_drawdown` RankIC | `sideways_rotation` RankIC | Q1 Ann | Q2 Ann | Q3 Ann | Q4 Ann | Q5 Ann |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in results:
        m = r["held_out_metrics"]
        rb = m["regime_breakdown"]
        qa = m.get("quantile_ann_returns", {})
        b_ric = rb.get("bull_growth", {}).get("rank_ic", 0.0)
        d_ric = rb.get("bear_drawdown", {}).get("rank_ic", 0.0)
        s_ric = rb.get("sideways_rotation", {}).get("rank_ic", 0.0)
        lines.append(
            f"| **{r['variant']}** | {m['directional_accuracy']:.2%} | {m['process_verification_score']:.4f} | "
            f"{b_ric:+.4f} | {d_ric:+.4f} | {s_ric:+.4f} | "
            f"{qa.get('Q1', 0.0):+.1%} | {qa.get('Q2', 0.0):+.1%} | {qa.get('Q3', 0.0):+.1%} | "
            f"{qa.get('Q4', 0.0):+.1%} | **{qa.get('Q5', 0.0):+.1%}** |"
        )

    md = "\n".join(lines) + "\n"
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps({"benchmark": benchmark_label, "results": results}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(md, encoding="utf-8")

    return {"results": results, "markdown": md}
