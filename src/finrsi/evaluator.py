"""Deterministic Quantitative Backtester, Qlib/Institutional Multi-Factor Evaluator, and Process Verifier.

Implements both programmatic Point-in-Time citation verification and institutional multi-factor evaluation:
- Cross-sectional IC, ICIR, RankIC, RankICIR, Positive-IC Hit Rate, and Newey-West HAC t-Statistic
- Sector-Neutral RankIC (intra-industry stock-picking alpha stripped of sector beta)
- 5-Quantile (Q1..Q5) Stratified Portfolio Returns, Cumulative NAV Curves, Q5-Q1 Spread, & Monotonicity Score
- Qlib-style A-Share Long-Only Top-Quintile (Top-20%) Net Excess Return, Information Ratio (IR), & Active MaxDD
- Market-Neutral Long-Short Net Sharpe, Sortino, Calmar, Max Drawdown, Turnover, & Probabilistic Sharpe Ratio (PSR)
- Confidence Calibration (ECE) and Cross-Regime (Bull / Bear / Sideways) Generalization Breakdown
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from scipy.stats import kurtosis, norm, pearsonr, skew, spearmanr

from finrsi.pit_data import LookaheadViolationError, PITSnapshotStore
from finrsi.schemas import ExpertPrediction, PITTaskSample


def _safe_corr(x: np.ndarray, y: np.ndarray, method: str = "spearman") -> float:
    """Float64 correlation with zero-variance & NaN guard (preventing int overflow / NaN propagation)."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x64) & np.isfinite(y64)
    if int(np.sum(mask)) < 4:
        return 0.0
    xv = x64[mask]
    yv = y64[mask]
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return 0.0
    if method == "spearman":
        corr, _ = spearmanr(xv, yv)
    else:
        corr, _ = pearsonr(xv, yv)
    return float(corr) if np.isfinite(corr) else 0.0


def _newey_west_t_stat(series: np.ndarray, max_lag: int = 2) -> float:
    """Autocorrelation- and heteroskedasticity-robust Newey-West HAC t-statistic for IC/RankIC series."""
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 3:
        return 0.0
    mean_v = float(np.mean(arr))
    centered = arr - mean_v
    gamma_0 = float(np.dot(centered, centered) / n)
    if gamma_0 < 1e-15:
        return 0.0
    lag = min(max_lag, n - 1)
    hac_var = gamma_0
    for ell in range(1, lag + 1):
        weight = 1.0 - ell / (lag + 1.0)
        gamma_l = float(np.dot(centered[ell:], centered[:-ell]) / n)
        hac_var += 2.0 * weight * gamma_l
    hac_var = max(hac_var, 1e-12)
    se_mean = np.sqrt(hac_var / n)
    return float(mean_v / se_mean) if se_mean > 1e-12 else 0.0


def _probabilistic_sharpe_ratio(period_returns: np.ndarray, benchmark_sr_per_period: float = 0.0) -> float:
    """Bailey & Lopez de Prado (2012) Probabilistic Sharpe Ratio adjusting for skewness and fat tails."""
    arr = np.asarray(period_returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 4:
        return 0.5
    std_p = float(np.std(arr, ddof=1))
    if std_p < 1e-12:
        return 0.5
    sr_hat = float(np.mean(arr)) / std_p
    g3 = float(skew(arr, bias=False)) if n >= 4 else 0.0
    g4 = float(kurtosis(arr, fisher=False, bias=False)) if n >= 5 else 3.0
    denom_sq = max(0.10, 1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * (sr_hat**2))
    z_val = ((sr_hat - benchmark_sr_per_period) * np.sqrt(n - 1.0)) / np.sqrt(denom_sq)
    return float(norm.cdf(z_val))


def _max_drawdown_from_curve(equity_curve: np.ndarray) -> float:
    if len(equity_curve) == 0:
        return 0.0
    full_curve = np.insert(np.maximum(equity_curve, 1e-8), 0, 1.0)
    running_max = np.maximum.accumulate(full_curve)
    drawdowns = 1.0 - full_curve / np.maximum(running_max, 1e-12)
    return float(np.max(drawdowns))


def _ann_return_from_curve(equity_curve: np.ndarray, periods_per_year: float = 50.0) -> float:
    if len(equity_curve) == 0:
        return 0.0
    end_v = float(equity_curve[-1])
    if end_v <= 0.0:
        return -1.0
    return float(end_v ** (periods_per_year / max(1, len(equity_curve))) - 1.0)


def verify_prediction_process(
    pred: ExpertPrediction,
    task: PITTaskSample,
    store: PITSnapshotStore,
    rel_tol: float = 1e-3,
) -> dict[str, Any]:
    """Programmatically verifies temporal validity, numerical fact accuracy, and reasoning completeness."""
    leakage_count = 0
    checked_citations = 0
    accurate_citations = 0

    for cit in pred.citations:
        checked_citations += 1
        if cit.published_at > task.decision_timestamp:
            leakage_count += 1
            continue
        try:
            rec = store.fetch_record_strict(
                cit.record_id, as_of=task.decision_timestamp, caller="process_verifier"
            )
        except (LookaheadViolationError, KeyError):
            leakage_count += 1
            continue

        gt_val = getattr(rec, cit.metric_name, None)
        if isinstance(gt_val, (int, float)):
            denom = max(1.0, abs(float(gt_val)))
            if abs(float(cit.cited_value) - float(gt_val)) / denom <= rel_tol:
                accurate_citations += 1

    citation_accuracy = (
        accurate_citations / checked_citations if checked_citations > 0 else 0.0
    )
    has_diverse_sources = len({c.source_type for c in pred.citations}) >= 2
    thesis_complete = (
        len(pred.bull_thesis.strip()) >= 12
        and len(pred.bear_thesis.strip()) >= 12
        and len(pred.synthesis_rationale.strip()) >= 12
    )
    direction_consistent = (
        (pred.direction == 1 and pred.expected_excess_return > 0)
        or (pred.direction == -1 and pred.expected_excess_return < 0)
        or (pred.direction == 0 and abs(pred.expected_excess_return) <= 0.005)
    )

    if leakage_count > 0:
        process_score = 0.0
    else:
        process_score = (
            0.45 * citation_accuracy
            + 0.20 * float(has_diverse_sources)
            + 0.20 * float(thesis_complete)
            + 0.15 * float(direction_consistent)
        )

    return {
        "leakage_count": leakage_count,
        "checked_citations": checked_citations,
        "citation_accuracy": round(citation_accuracy, 4),
        "process_score": round(process_score, 4),
    }


def evaluate_predictions(
    predictions: list[ExpertPrediction],
    tasks: list[PITTaskSample],
    store: PITSnapshotStore,
    top_k: int = 4,
    cost_bps: float = 8.0,
    long_only_cost_bps: float = 12.0,
) -> dict[str, Any]:
    """Computes full institutional quant alpha, Qlib 5-quantile & TopK long-only excess, process & regime metrics."""
    task_map = {t.task_id: t for t in tasks}
    by_date: dict[str, list[tuple[ExpertPrediction, PITTaskSample, float]]] = defaultdict(list)

    dir_hits: list[float] = []
    confidences: list[float] = []
    process_scores: list[float] = []
    total_leakage = 0
    total_tokens = 0
    latencies: list[float] = []

    regime_records: dict[str, list[tuple[float, float, bool]]] = defaultdict(list)

    for pred in predictions:
        task = task_map[pred.task_id]
        realized = store.get_ground_truth_for_evaluator(pred.task_id)
        proc = verify_prediction_process(pred, task, store)
        total_leakage += int(proc["leakage_count"])
        process_scores.append(float(proc["process_score"]))
        total_tokens += int(pred.token_usage)
        latencies.append(float(pred.latency_ms))

        if pred.direction == 0:
            hit = abs(realized) < 0.006
        else:
            hit = (pred.direction > 0 and realized > 0) or (pred.direction < 0 and realized < 0)
        dir_hits.append(float(hit))
        confidences.append(float(pred.confidence))

        by_date[task.trade_date].append((pred, task, realized))
        regime_records[task.regime_tag].append((pred.expected_excess_return, realized, hit))

    ic_series: list[float] = []
    rank_ic_series: list[float] = []
    sec_neutral_ric_series: list[float] = []
    period_returns: list[float] = []
    turnovers: list[float] = []
    prev_weights: dict[str, float] = {}

    # 5-Quantile (Q1 lowest .. Q5 highest) and Qlib-style Long-Only Top-20% (Q5) excess tracking
    q_period_rets: dict[str, list[float]] = {f"Q{q}": [] for q in range(1, 6)}
    bench_ew_rets: list[float] = []
    long_only_excess_rets: list[float] = []
    prev_lo_weights: dict[str, float] = {}
    sorted_dates = sorted(by_date.keys())

    for d_str in sorted_dates:
        bucket = by_date[d_str]
        preds_arr = np.array([p.expected_excess_return for p, _, _ in bucket], dtype=np.float64)
        real_arr = np.array([r for _, _, r in bucket], dtype=np.float64)

        ic_series.append(_safe_corr(preds_arr, real_arr, method="pearson"))
        rank_ic_series.append(_safe_corr(preds_arr, real_arr, method="spearman"))

        # Sector-neutral demeaned RankIC (within-sector stock selection alpha)
        sec_groups: dict[str, list[int]] = defaultdict(list)
        for idx_b, (_, t_b, _) in enumerate(bucket):
            sec_groups[t_b.sector].append(idx_b)
        p_sec_adj = preds_arr.copy()
        r_sec_adj = real_arr.copy()
        for idxs in sec_groups.values():
            p_sec_adj[idxs] -= float(np.mean(preds_arr[idxs]))
            r_sec_adj[idxs] -= float(np.mean(real_arr[idxs]))
        sec_neutral_ric_series.append(_safe_corr(p_sec_adj, r_sec_adj, method="spearman"))

        # 1. Confidence-tilted Long-Short Top-K / Bottom-K market-neutral portfolio
        scored = sorted(
            bucket,
            key=lambda item: (item[0].expected_excess_return * (0.5 + 0.5 * item[0].confidence), item[0].symbol),
            reverse=True,
        )
        k = min(top_k, max(1, len(scored) // 4))
        longs = scored[:k]
        shorts = scored[-k:]

        weights: dict[str, float] = {}
        long_conf_sum = sum(max(0.15, p.confidence) for p, _, _ in longs)
        short_conf_sum = sum(max(0.15, p.confidence) for p, _, _ in shorts)
        for p, _, _ in longs:
            weights[p.symbol] = 0.5 * (max(0.15, p.confidence) / long_conf_sum)
        for p, _, _ in shorts:
            weights[p.symbol] = weights.get(p.symbol, 0.0) - 0.5 * (
                max(0.15, p.confidence) / short_conf_sum
            )

        all_syms = set(weights.keys()) | set(prev_weights.keys())
        turnover = sum(abs(weights.get(s, 0.0) - prev_weights.get(s, 0.0)) for s in all_syms)
        turnovers.append(turnover)
        prev_weights = weights

        gross_ret = sum(weights.get(p.symbol, 0.0) * r for p, _, r in bucket)
        net_ret = gross_ret - turnover * (cost_bps * 1e-4)
        period_returns.append(float(net_ret))

        # 2. 5-Quantile Stratification (Q1 = Bottom 20% ... Q5 = Top 20%)
        asc_scored = list(reversed(scored))
        ew_bench = float(np.mean(real_arr)) if len(real_arr) > 0 else 0.0
        bench_ew_rets.append(ew_bench)

        if len(asc_scored) >= 5:
            splits = np.array_split(np.arange(len(asc_scored)), 5)
            for q_idx, idx_arr in enumerate(splits, start=1):
                q_ret = float(np.mean([asc_scored[int(ii)][2] for ii in idx_arr])) if len(idx_arr) > 0 else 0.0
                q_period_rets[f"Q{q_idx}"].append(q_ret)
            top_quintile_items = [asc_scored[int(ii)] for ii in splits[-1]]
        else:
            for q_idx in range(1, 6):
                q_period_rets[f"Q{q_idx}"].append(ew_bench)
            top_quintile_items = longs

        # 3. Qlib-style A-Share Long-Only Top-Quintile (Q5) Net Active Excess Return over EW Universe
        lo_conf_sum = sum(max(0.15, p.confidence) for p, _, _ in top_quintile_items)
        lo_weights = {
            p.symbol: (max(0.15, p.confidence) / lo_conf_sum) for p, _, _ in top_quintile_items
        }
        lo_syms = set(lo_weights.keys()) | set(prev_lo_weights.keys())
        lo_turnover = sum(abs(lo_weights.get(s, 0.0) - prev_lo_weights.get(s, 0.0)) for s in lo_syms)
        prev_lo_weights = lo_weights
        lo_gross = sum(lo_weights.get(p.symbol, 0.0) * r for p, _, r in top_quintile_items)
        lo_net_excess = (lo_gross - lo_turnover * (long_only_cost_bps * 1e-4)) - ew_bench
        long_only_excess_rets.append(float(lo_net_excess))

    # Annualize assuming 5-trading-day non-overlapping periods (~50 periods/year)
    periods_per_year = 50.0
    ret_arr = np.asarray(period_returns, dtype=np.float64)
    if len(ret_arr) >= 2 and np.std(ret_arr, ddof=1) > 1e-12:
        mean_p = float(np.mean(ret_arr))
        std_p = float(np.std(ret_arr, ddof=1))
        sharpe = (mean_p / std_p) * np.sqrt(periods_per_year)
    else:
        sharpe = 0.0

    downside_sq = np.minimum(0.0, ret_arr) ** 2
    downside_dev = float(np.sqrt(np.mean(downside_sq))) if len(ret_arr) > 0 else 0.0
    sortino = (float(np.mean(ret_arr)) / downside_dev) * np.sqrt(periods_per_year) if downside_dev > 1e-12 else (
        float(sharpe) * 1.25 if sharpe > 0 else 0.0
    )

    equity_curve = np.cumprod(1.0 + ret_arr) if len(ret_arr) > 0 else np.array([1.0])
    total_return = float(equity_curve[-1] - 1.0)
    ann_return = _ann_return_from_curve(equity_curve, periods_per_year=periods_per_year)
    max_dd = _max_drawdown_from_curve(equity_curve)
    calmar = ann_return / max(max_dd, 0.005) if len(ret_arr) > 0 else 0.0
    psr = _probabilistic_sharpe_ratio(ret_arr)

    # Quantile stratification summary & monotonicity
    quantile_ann_returns: dict[str, float] = {}
    quantile_nav_curves: dict[str, list[float]] = {}
    for q_idx in range(1, 6):
        qk = f"Q{q_idx}"
        q_arr = np.asarray(q_period_rets[qk], dtype=np.float64)
        q_curve = np.cumprod(1.0 + q_arr) if len(q_arr) > 0 else np.array([1.0])
        quantile_ann_returns[qk] = round(_ann_return_from_curve(q_curve, periods_per_year), 4)
        quantile_nav_curves[qk] = [round(float(x), 4) for x in np.insert(q_curve, 0, 1.0)]

    bench_curve = np.cumprod(1.0 + np.asarray(bench_ew_rets, dtype=np.float64)) if bench_ew_rets else np.array([1.0])
    quantile_nav_curves["Benchmark_EW"] = [round(float(x), 4) for x in np.insert(bench_curve, 0, 1.0)]
    quantile_nav_curves["Long_Short_Net"] = [round(float(x), 4) for x in np.insert(equity_curve, 0, 1.0)]

    q_vals_vec = np.array([quantile_ann_returns[f"Q{q}"] for q in range(1, 6)], dtype=np.float64)
    quantile_monotonicity = _safe_corr(np.arange(1, 6, dtype=np.float64), q_vals_vec, method="spearman")
    q5_q1_spread_ann = float(quantile_ann_returns["Q5"] - quantile_ann_returns["Q1"])

    # Long-only Top-Quintile (Q5) Excess Return & Information Ratio (Qlib standard)
    lo_arr = np.asarray(long_only_excess_rets, dtype=np.float64)
    lo_curve = np.cumprod(1.0 + lo_arr) if len(lo_arr) > 0 else np.array([1.0])
    lo_excess_ann = _ann_return_from_curve(lo_curve, periods_per_year)
    if len(lo_arr) >= 2 and np.std(lo_arr, ddof=1) > 1e-12:
        lo_ir = float(np.mean(lo_arr) / np.std(lo_arr, ddof=1)) * np.sqrt(periods_per_year)
    else:
        lo_ir = 0.0
    lo_max_dd = _max_drawdown_from_curve(lo_curve)
    quantile_nav_curves["Long_Only_Q5_Excess"] = [round(float(x), 4) for x in np.insert(lo_curve, 0, 1.0)]

    # Expected Calibration Error (5 bins)
    conf_arr = np.asarray(confidences, dtype=np.float64)
    hit_arr = np.asarray(dir_hits, dtype=np.float64)
    ece = 0.0
    if len(conf_arr) > 0:
        bins = np.linspace(0.0, 1.0, 6)
        for b_idx in range(5):
            if b_idx < 4:
                m = (conf_arr >= bins[b_idx]) & (conf_arr < bins[b_idx + 1])
            else:
                m = (conf_arr >= bins[b_idx]) & (conf_arr <= bins[b_idx + 1])
            if np.any(m):
                ece += (np.sum(m) / len(conf_arr)) * abs(
                    float(np.mean(conf_arr[m])) - float(np.mean(hit_arr[m]))
                )

    ic_arr = np.asarray(ic_series, dtype=np.float64)
    ic_mean = float(np.mean(ic_arr)) if len(ic_arr) > 0 else 0.0
    ic_std = float(np.std(ic_arr, ddof=1)) if len(ic_arr) >= 2 else 0.0
    ic_ir = (ic_mean / ic_std) if ic_std > 1e-12 else 0.0

    rank_ic_arr = np.asarray(rank_ic_series, dtype=np.float64)
    rank_ic_mean = float(np.mean(rank_ic_arr)) if len(rank_ic_arr) > 0 else 0.0
    rank_ic_std = float(np.std(rank_ic_arr, ddof=1)) if len(rank_ic_arr) >= 2 else 0.0
    rank_ic_ir = (rank_ic_mean / rank_ic_std) if rank_ic_std > 1e-12 else 0.0
    rank_ic_pos_rate = float(np.mean(rank_ic_arr > 0.0)) if len(rank_ic_arr) > 0 else 0.0
    nw_t_rank_ic = _newey_west_t_stat(rank_ic_arr, max_lag=2)
    sec_neutral_ric_mean = float(np.mean(sec_neutral_ric_series)) if sec_neutral_ric_series else 0.0

    dir_acc = float(np.mean(hit_arr)) if len(hit_arr) > 0 else 0.0
    proc_mean = float(np.mean(process_scores)) if process_scores else 0.0

    # Regime-specific generalization metrics
    regime_summary: dict[str, dict[str, float]] = {}
    for reg_name, rows in sorted(regime_records.items()):
        p_vec = np.array([x[0] for x in rows], dtype=np.float64)
        r_vec = np.array([x[1] for x in rows], dtype=np.float64)
        h_vec = np.array([float(x[2]) for x in rows], dtype=np.float64)
        regime_summary[reg_name] = {
            "sample_count": len(rows),
            "directional_accuracy": round(float(np.mean(h_vec)), 4),
            "rank_ic": round(_safe_corr(p_vec, r_vec, method="spearman"), 4),
        }

    # Composite validation score for RSI acceptance / rollback gating
    worst_regime_ric = (
        min(v["rank_ic"] for v in regime_summary.values()) if regime_summary else 0.0
    )
    composite_score = (
        0.40 * rank_ic_mean
        + 0.25 * np.tanh(sharpe / 3.0)
        + 0.15 * (dir_acc - 0.5)
        + 0.10 * proc_mean
        + 0.10 * worst_regime_ric
        - 0.25 * max_dd
        - (10.0 if total_leakage > 0 else 0.0)
    )

    return {
        "sample_count": len(predictions),
        "rebalance_periods": len(period_returns),
        "directional_accuracy": round(dir_acc, 4),
        "ic_mean": round(ic_mean, 4),
        "ic_ir": round(ic_ir, 4),
        "rank_ic_mean": round(rank_ic_mean, 4),
        "rank_ic_ir": round(rank_ic_ir, 4),
        "rank_ic_pos_rate": round(rank_ic_pos_rate, 4),
        "nw_t_stat_rank_ic": round(nw_t_rank_ic, 3),
        "sector_neutral_rank_ic": round(sec_neutral_ric_mean, 4),
        "quantile_monotonicity": round(quantile_monotonicity, 4),
        "q5_q1_spread_ann": round(q5_q1_spread_ann, 4),
        "quantile_ann_returns": quantile_ann_returns,
        "long_only_excess_ann_ret": round(lo_excess_ann, 4),
        "long_only_ir": round(float(lo_ir), 4),
        "long_only_max_dd": round(lo_max_dd, 4),
        "sharpe_ratio": round(float(sharpe), 4),
        "sortino_ratio": round(float(sortino), 4),
        "calmar_ratio": round(float(calmar), 4),
        "probabilistic_sharpe_ratio": round(psr, 4),
        "annualized_return": round(ann_return, 4),
        "total_return": round(total_return, 4),
        "max_drawdown": round(max_dd, 4),
        "avg_turnover": round(float(np.mean(turnovers)) if turnovers else 0.0, 4),
        "calibration_ece": round(float(ece), 4),
        "process_verification_score": round(proc_mean, 4),
        "leakage_violations": total_leakage,
        "total_tokens": total_tokens,
        "avg_tokens_per_task": round(total_tokens / max(1, len(predictions)), 1),
        "avg_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 3),
        "worst_regime_rank_ic": round(float(worst_regime_ric), 4),
        "composite_val_score": round(float(composite_score), 5),
        "regime_breakdown": regime_summary,
        "rebalance_dates": ["START", *sorted_dates],
        "quantile_nav_curves": quantile_nav_curves,
    }
