"""Deterministic Quantitative Backtester and Programmatic Process Fact-Verifier."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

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
) -> dict[str, Any]:
    """Computes full quantitative alpha, portfolio risk-adjusted performance, process score, & regime metrics."""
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

    # Cross-sectional IC, RankIC, and Long-Short Top-K / Bottom-K portfolio simulation (5-day periods)
    ic_series: list[float] = []
    rank_ic_series: list[float] = []
    period_returns: list[float] = []
    turnovers: list[float] = []
    prev_weights: dict[str, float] = {}

    for d_str in sorted(by_date.keys()):
        bucket = by_date[d_str]
        preds_arr = np.array([p.expected_excess_return for p, _, _ in bucket], dtype=np.float64)
        real_arr = np.array([r for _, _, r in bucket], dtype=np.float64)

        ic_series.append(_safe_corr(preds_arr, real_arr, method="pearson"))
        rank_ic_series.append(_safe_corr(preds_arr, real_arr, method="spearman"))

        # Confidence-tilted Long-Short Top-K / Bottom-K market-neutral portfolio
        scored = sorted(
            bucket,
            key=lambda item: item[0].expected_excess_return * (0.5 + 0.5 * item[0].confidence),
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

    # Annualize assuming 5-trading-day non-overlapping periods (~50 periods/year)
    periods_per_year = 50.0
    ret_arr = np.asarray(period_returns, dtype=np.float64)
    if len(ret_arr) >= 2 and np.std(ret_arr, ddof=1) > 1e-12:
        mean_p = float(np.mean(ret_arr))
        std_p = float(np.std(ret_arr, ddof=1))
        sharpe = (mean_p / std_p) * np.sqrt(periods_per_year)
    else:
        sharpe = 0.0

    equity_curve = np.cumprod(1.0 + ret_arr) if len(ret_arr) > 0 else np.array([1.0])
    total_return = float(equity_curve[-1] - 1.0)
    ann_return = (
        float(equity_curve[-1] ** (periods_per_year / max(1, len(ret_arr))) - 1.0)
        if equity_curve[-1] > 0
        else -1.0
    )
    running_max = np.maximum.accumulate(np.insert(equity_curve, 0, 1.0))
    drawdowns = 1.0 - np.insert(equity_curve, 0, 1.0) / np.maximum(running_max, 1e-12)
    max_dd = float(np.max(drawdowns))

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

    rank_ic_arr = np.asarray(rank_ic_series, dtype=np.float64)
    rank_ic_mean = float(np.mean(rank_ic_arr)) if len(rank_ic_arr) > 0 else 0.0
    rank_ic_std = float(np.std(rank_ic_arr, ddof=1)) if len(rank_ic_arr) >= 2 else 0.0
    rank_ic_ir = (rank_ic_mean / rank_ic_std) if rank_ic_std > 1e-12 else 0.0
    ic_mean = float(np.mean(ic_series)) if ic_series else 0.0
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
        "rank_ic_mean": round(rank_ic_mean, 4),
        "rank_ic_ir": round(rank_ic_ir, 4),
        "sharpe_ratio": round(float(sharpe), 4),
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
    }
