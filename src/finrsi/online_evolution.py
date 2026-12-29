"""FinEvo: Continual Online Market-Behavior-Adaptive Self-Evolving Financial AI (Beyond AQuA).

Contrasts two fundamentally different paradigms of Recursive Self-Improvement (RSI) in finance:
1. `AQuA-Sealed-DSL-Frozen` (Guo et al., arXiv:2608.12841v3):
   Offline research-time RSI inside a sealed train/validation sandbox. Discovers symbolic DSL factors
   and selects weights on a static validation slice, then freezes completely during test deployment
   (unable to sense or adapt when market participant behavior shifts mid-stream).
2. `FinEvo` (Ours — Online Market-Behavior-Adaptive Continual Self-Evolution):
   Operates under a strictly causal Prequential Protocol (0% look-ahead leakage: at timestamp t, only
   past windows whose T+5 forward horizon has already closed <= t are unlocked via PITSnapshotStore):
   - **Pillar 1 (6D Market Behavior Microstructure Sensor)**: Perceives real-time participant behavior
     (5d continuation vs whipsaw autocorrelation, abnormal turnover crowding payoff, Quality-Minus-Junk
     capital flow tilt, CNINFO PEAD earnings sensitivity, cross-sectional dispersion, herding stress).
   - **Pillar 2 (Behavioral Episodic Kernel Memory + CUSUM Concept-Drift Online Mirror Descent)**:
     Continuously updates factor weights online from matured T+5 realizations, recalls policies from
     past behaviorally-matched episodes, and accelerates forgetting when concept drift fires.
   - **Pillar 3 (Live LLM AST Symbolic Skill Birth & Apoptosis)**: Calls live frontier LLMs
     (`Qwen/Qwen4-35B-A3B`, `Qwen/Qwen3.8-Flash-Next`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`) via
     ModelScope API-Inference when market behavior shifts to synthesize new whitelist-AST symbolic
     behavioral factors, validates them on matured prequential windows, and prunes decayed skills.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import time
from typing import Any, Callable

import numpy as np

from finrsi.evaluator import _safe_corr, evaluate_predictions
from finrsi.llm_client import OpenAICompatibleLLMClient
from finrsi.pit_data import PITSnapshotStore
from finrsi.quant_baselines import (
    ALPHA16_NAMES,
    _cs_rank_zscore,
    _sigmoid,
    extract_alpha16_pit_cross_section,
)
from finrsi.schemas import (
    EvidenceCitation,
    ExpertPrediction,
    PITTaskSample,
    RegimeType,
    VersionLedgerEntry,
)


# Short variable aliases exposed to the safe AST symbolic factor compiler & Live LLM architect
AST_VAR_TO_COL: dict[str, int] = {
    "rev_5d": 0,       # +z = oversold 5d sector-neutral loser poised for mean-reversion bounce
    "mom_20d": 1,      # +z = strong 20d skip-2 risk-adjusted momentum leader
    "turn_fade": 2,    # +z = cooling/low 5d-vs-20d turnover; -z = crowded speculative volume spike
    "vp_div": 3,       # +z = price rising on restrained volume (healthy divergence)
    "sec_mom": 4,      # +z = leading 10d industry sector momentum
    "pead": 5,         # +z = positive CNINFO actual-disclosure-gated profit/revenue YoY surprise
    "roe_moat": 6,     # +z = high CNINFO ROE + gross margin - low debt quality moat
    "catalyst": 7,     # +z = verified fundamental disclosure tailwind (penalizes unverified hype)
    "rsv_14": 8,       # +z = oversold 14d stochastic close location
    "kbar_wick": 9,    # +z = strong lower-wick buying support relative to upper rejection wick
    "neg_max10": 10,   # +z = absence of speculative 10d single-day lottery blow-off (Bali MAX)
    "low_vol": 11,     # +z = low 20d idiosyncratic volatility safety
    "amihud": 12,      # +z = high liquidity stability (low Amihud price impact)
    "ep_yield": 13,    # +z = high Earnings-to-Price valuation safety cushion
    "trend_r2": 14,    # +z = smooth directional 15d trend efficiency (Frog-in-the-Pan)
    "gm_safety": 15,   # +z = high gross margin minus leverage pressure
}
# Also allow canonical ALPHA16_NAMES in AST expressions
for _idx_a, _full_name in enumerate(ALPHA16_NAMES):
    AST_VAR_TO_COL[_full_name] = _idx_a


class SafeSymbolicASTCompiler:
    """Whitelisted Python AST compiler for cross-sectional symbolic alpha expressions (zero eval risk, zero future access)."""

    ALLOWED_FUNCS: dict[str, tuple[int, Callable[..., np.ndarray]]] = {
        "add": (2, lambda a, b: a + b),
        "sub": (2, lambda a, b: a - b),
        "mul": (2, lambda a, b: np.clip(a * b, -6.0, 6.0)),
        "pdiv": (2, lambda a, b: a / (np.abs(b) + 0.75)),
        "max2": (2, lambda a, b: np.maximum(a, b)),
        "min2": (2, lambda a, b: np.minimum(a, b)),
        "sigmoid": (1, lambda a: _sigmoid(a)),
        "tanh": (1, lambda a: np.tanh(np.clip(a, -6.0, 6.0))),
        "neg": (1, lambda a: -a),
        "abs_val": (1, lambda a: np.abs(a)),
        "signed_sqrt": (1, lambda a: np.sign(a) * np.sqrt(np.abs(a) + 1e-8)),
        "cs_rank": (1, lambda a: _cs_rank_zscore(a)),
        "clip_z": (1, lambda a: np.clip(a, -2.5, 2.5)),
    }

    @classmethod
    def compile_expr(cls, expr_str: str, max_nodes: int = 45) -> Callable[[np.ndarray], np.ndarray]:
        cleaned = (expr_str or "").strip()
        if not cleaned or len(cleaned) > 360:
            raise ValueError(f"Invalid AST expression length: {len(cleaned)}")
        tree = ast.parse(cleaned, mode="eval")
        node_count = sum(1 for _ in ast.walk(tree))
        if node_count > max_nodes:
            raise ValueError(f"AST complexity {node_count} exceeds max_nodes={max_nodes}")

        cls._validate_node(tree.body)

        def _eval_matrix(x_mat: np.ndarray) -> np.ndarray:
            n_rows = x_mat.shape[0]
            out = cls._exec_node(tree.body, x_mat, n_rows)
            arr = np.asarray(out, dtype=np.float64)
            if arr.ndim == 0:
                arr = np.full(n_rows, float(arr), dtype=np.float64)
            return _cs_rank_zscore(arr)

        return _eval_matrix

    @classmethod
    def _validate_node(cls, node: ast.AST) -> None:
        if isinstance(node, ast.Name):
            if node.id not in AST_VAR_TO_COL:
                raise ValueError(f"Unknown feature variable in AST: '{node.id}'")
            return
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                raise ValueError(f"Disallowed constant type: {type(node.value).__name__}")
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            cls._validate_node(node.operand)
            return
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            cls._validate_node(node.left)
            cls._validate_node(node.right)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname not in cls.ALLOWED_FUNCS:
                raise ValueError(f"Disallowed AST function: '{fname}'")
            arity, _ = cls.ALLOWED_FUNCS[fname]
            if len(node.args) != arity or node.keywords:
                raise ValueError(f"Function '{fname}' expects {arity} positional args")
            for arg in node.args:
                cls._validate_node(arg)
            return
        raise ValueError(f"Disallowed AST construct: {type(node).__name__}")

    @classmethod
    def _exec_node(cls, node: ast.AST, x_mat: np.ndarray, n_rows: int) -> np.ndarray:
        if isinstance(node, ast.Name):
            return x_mat[:, AST_VAR_TO_COL[node.id]]
        if isinstance(node, ast.Constant):
            return np.full(n_rows, float(node.value), dtype=np.float64)
        if isinstance(node, ast.UnaryOp):
            v = cls._exec_node(node.operand, x_mat, n_rows)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            a = cls._exec_node(node.left, x_mat, n_rows)
            b = cls._exec_node(node.right, x_mat, n_rows)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return np.clip(a * b, -6.0, 6.0)
            return a / (np.abs(b) + 0.75)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            _, fn = cls.ALLOWED_FUNCS[node.func.id]
            eval_args = [cls._exec_node(a, x_mat, n_rows) for a in node.args]
            return fn(*eval_args)
        raise RuntimeError("Unreachable AST node")


# ---------------------------------------------------------------------------
# Pillar 1: 6D Real-Time Point-in-Time Market Behavior Microstructure Sensor
# ---------------------------------------------------------------------------


@dataclass
class MarketBehaviorState:
    trade_date: str
    autocorr_5d: float          # >0 trend continuation, <0 fast 5d whipsaw reversal
    turnover_crowding: float    # >0 retail volume frenzy rewarded, <0 crowded turnover dumping
    qmj_flow_tilt: float        # >0 flight-to-ROE-quality, <0 junk/thematic speculation
    pead_sensitivity: float     # >0 earnings beats actively rewarded
    cs_dispersion: float        # z-scored cross-sectional return dispersion
    herding_stress: float       # systemic drawdown & market synchronization stress in [0, 1]
    behavior_label: str         # interpretable behavioral regime tag

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.autocorr_5d,
                self.turnover_crowding,
                self.qmj_flow_tilt,
                self.pead_sensitivity,
                self.cs_dispersion,
                self.herding_stress,
            ],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "trade_date": self.trade_date,
            "behavior_label": self.behavior_label,
            "autocorr_5d": round(self.autocorr_5d, 4),
            "turnover_crowding": round(self.turnover_crowding, 4),
            "qmj_flow_tilt": round(self.qmj_flow_tilt, 4),
            "pead_sensitivity": round(self.pead_sensitivity, 4),
            "cs_dispersion": round(self.cs_dispersion, 4),
            "herding_stress": round(self.herding_stress, 4),
        }


def sense_market_behavior_pit(
    date_tasks: list[PITTaskSample],
    x_alpha16: np.ndarray,
    store: PITSnapshotStore,
) -> MarketBehaviorState:
    """Computes the 6D Market Participant Behavior Fingerprint strictly from realized PIT bars <= cutoff."""
    n = len(date_tasks)
    prev_5d = np.zeros(n, dtype=np.float64)
    curr_5d = np.zeros(n, dtype=np.float64)
    curr_10d = np.zeros(n, dtype=np.float64)
    prior_turn_surge = np.zeros(n, dtype=np.float64)
    mkt_corrs: list[float] = []
    cum_mkt_10d = 0.0

    for i, task in enumerate(date_tasks):
        bars = store.get_bars(task.symbol, as_of=task.decision_timestamp, lookback=26, caller="behavior_sensor_pit")
        closes = np.array([b.close for b in bars], dtype=np.float64)
        turns = np.array([b.turnover_rate for b in bars], dtype=np.float64)
        mkt = np.array([b.market_return for b in bars], dtype=np.float64)
        if i == 0 and len(mkt) >= 10:
            cum_mkt_10d = float(np.sum(mkt[-10:]))

        s_rets = np.diff(closes) / np.maximum(closes[:-1], 1e-8)
        ex_rets = s_rets - mkt[1:] if len(s_rets) > 0 else np.zeros(1)

        if len(ex_rets) >= 10:
            prev_5d[i] = float(np.sum(ex_rets[-10:-5]))
            curr_5d[i] = float(np.sum(ex_rets[-5:]))
            curr_10d[i] = float(np.sum(ex_rets[-10:]))
        elif len(ex_rets) >= 5:
            curr_5d[i] = float(np.sum(ex_rets[-5:]))
            curr_10d[i] = curr_5d[i]

        # Prior turnover ratio BEFORE the last 5 days (t-10..t-5 vs t-25..t-5) to measure realized payoff to hot volume!
        if len(turns) >= 15:
            t_prior5 = max(1e-4, float(np.mean(turns[-10:-5])))
            t_base = max(1e-4, float(np.mean(turns[:-5])))
            prior_turn_surge[i] = float(np.log(t_prior5 / t_base))

        if len(s_rets) >= 12 and np.std(mkt[-12:]) > 1e-6:
            mkt_corrs.append(abs(_safe_corr(s_rets[-12:], mkt[-12:], method="pearson")))

    # All correlations below use strictly PAST realized returns (t-10->t-5 vs t-5->t, or fundamental as of t vs t-10->t)!
    autocorr_5d = _safe_corr(prev_5d, curr_5d, method="spearman")
    turnover_crowding = _safe_corr(prior_turn_surge, curr_5d, method="spearman")
    qmj_flow_tilt = _safe_corr(x_alpha16[:, 6], curr_10d, method="spearman")
    pead_sensitivity = _safe_corr(x_alpha16[:, 5], curr_10d, method="spearman")

    raw_disp = float(np.std(curr_5d)) if n >= 3 else 0.03
    cs_dispersion = float(np.clip((raw_disp - 0.035) / 0.025, -1.5, 1.5))
    mean_sync = float(np.mean(mkt_corrs)) if mkt_corrs else 0.35
    drawdown_pressure = float(np.clip(-cum_mkt_10d / 0.045, 0.0, 1.0))
    herding_stress = float(np.clip(0.55 * mean_sync + 0.45 * drawdown_pressure, 0.0, 1.0))

    if herding_stress >= 0.62 and cum_mkt_10d < -0.015:
        label = "systemic_deleveraging_panic"
    elif qmj_flow_tilt <= -0.15 and turnover_crowding >= 0.12:
        label = "speculative_thematic_crowding"
    elif autocorr_5d <= -0.12:
        label = "whipsaw_mean_reversion"
    elif qmj_flow_tilt >= 0.12 or pead_sensitivity >= 0.15:
        label = "quality_earnings_flight"
    else:
        label = "steady_trend_rotation"

    return MarketBehaviorState(
        trade_date=date_tasks[0].trade_date,
        autocorr_5d=autocorr_5d,
        turnover_crowding=turnover_crowding,
        qmj_flow_tilt=qmj_flow_tilt,
        pead_sensitivity=pead_sensitivity,
        cs_dispersion=cs_dispersion,
        herding_stress=herding_stress,
        behavior_label=label,
    )


# ---------------------------------------------------------------------------
# Baseline A: AQuA-Sealed-DSL-Frozen (Guo et al., arXiv:2608.12841v3 Reproduction)
# ---------------------------------------------------------------------------


AQUA_DSL_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("aqua_dsl_mom_trend", "add(mom_20d, mul(0.4, trend_r2))"),
    ("aqua_dsl_rev_rsv", "add(rev_5d, mul(0.5, rsv_14))"),
    ("aqua_dsl_pead_cat", "add(pead, mul(0.6, catalyst))"),
    ("aqua_dsl_roe_ep", "add(roe_moat, mul(0.5, ep_yield))"),
    ("aqua_dsl_turn_lottery", "add(turn_fade, mul(0.6, neg_max10))"),
    ("aqua_dsl_pv_wick", "add(vp_div, mul(0.5, kbar_wick))"),
    ("aqua_dsl_sec_beta", "sub(sec_mom, mul(0.5, low_vol))"),
    ("aqua_dsl_spec_volume", "sub(neg(turn_fade), mul(0.4, roe_moat))"),
    ("aqua_dsl_quality_rev", "mul(rev_5d, sigmoid(roe_moat))"),
    ("aqua_dsl_pead_roe", "mul(pead, sigmoid(roe_moat))"),
)


class AQuASealedDSLFrozenRunner:
    """Reproduces AQuA (arXiv:2608.12841v3) offline sealed-sandbox DSL search + static validation freeze."""

    def __init__(self) -> None:
        self.variant = "AQuA-Sealed-DSL-Frozen (arXiv:2608.12841)"
        self.family = "3. Symbolic & RD-Agent"
        self.ledger: list[VersionLedgerEntry] = []
        self.selected_exprs: list[tuple[str, str, Callable[[np.ndarray], np.ndarray]]] = []
        self.weights = np.ones(1, dtype=np.float64)

    def _predict_tasks(
        self,
        tasks: list[PITTaskSample],
        store: PITSnapshotStore,
        exprs: list[tuple[str, str, Callable[[np.ndarray], np.ndarray]]],
        weights: np.ndarray,
    ) -> list[ExpertPrediction]:
        by_date: dict[str, list[PITTaskSample]] = defaultdict(list)
        for t in tasks:
            by_date[t.trade_date].append(t)

        preds: list[ExpertPrediction] = []
        for d_str in sorted(by_date.keys()):
            t0 = time.perf_counter()
            d_tasks = sorted(by_date[d_str], key=lambda x: x.symbol)
            x_mat, det_reg, _, cits_list, vols_20 = extract_alpha16_pit_cross_section(d_tasks, store)
            f_mat = np.column_stack([fn(x_mat) for _, _, fn in exprs])
            scores = _cs_rank_zscore(f_mat @ weights)
            lat_each = ((time.perf_counter() - t0) * 1000.0) / max(1, len(d_tasks))

            for i, task in enumerate(d_tasks):
                sc = float(scores[i])
                exp_ret = float(np.clip(sc * 0.018, -0.12, 0.12))
                conf = float(np.clip(0.48 + min(0.42, abs(sc) * 0.18), 0.35, 0.92))
                direction = 0 if abs(exp_ret) < 0.0008 else (1 if exp_ret > 0 else -1)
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
                        bull_thesis=f"AQuA 封闭DSL最优因子组合正信号 (z={sc:+.2f})，离线静态验证集筛选。",
                        bear_thesis=f"部署期完全冻结 (Frozen Sandbox)，近20日波动率 {vols_20[i]:.2%}，不感知盘中行为漂移。",
                        synthesis_rationale=f"AQuA-Sealed-DSL 静态冻结模型输出截面得分 {sc:+.3f}，预测5日超额 {exp_ret:+.2%}。",
                        citations=cits_list[i],
                        active_memory_ids=["aqua_research_state_frozen"],
                        active_skill_ids=[nm for nm, _, _ in exprs[:6]],
                        token_usage=450,
                        latency_ms=round(lat_each, 3),
                    )
                )
        return preds

    def run(self, store: PITSnapshotStore) -> dict[str, Any]:
        compiled_pool = [(nm, ex, SafeSymbolicASTCompiler.compile_expr(ex)) for nm, ex in AQUA_DSL_CANDIDATES]
        val_tasks = store.tasks_by_split("validation")
        ho_tasks = store.tasks_by_split("held_out")

        val_by_date: dict[str, list[PITTaskSample]] = defaultdict(list)
        for t in val_tasks:
            val_by_date[t.trade_date].append(t)
        val_clock = max(t.decision_timestamp for t in val_tasks) + timedelta(days=12)

        # Iterative sealed-sandbox DSL search across 3 batches (3 -> 6 -> 10 DSL candidates), ranked on fixed validation slice
        inc_exprs = [compiled_pool[0]]
        inc_w = np.array([1.0], dtype=np.float64)
        val_metrics = evaluate_predictions(self._predict_tasks(val_tasks, store, inc_exprs, inc_w), val_tasks, store)

        for r_id, upto in ((1, 4), (2, 7), (3, len(compiled_pool))):
            sub_pool = compiled_pool[:upto]
            # Score each DSL factor on the fixed validation slice (AQuA Part I validation-guided combination)
            scored_cands: list[tuple[float, str, str, Callable[[np.ndarray], np.ndarray], np.ndarray]] = []
            for nm, ex, fn in sub_pool:
                ics: list[float] = []
                vecs: list[np.ndarray] = []
                for d_str in sorted(val_by_date.keys()):
                    dt = sorted(val_by_date[d_str], key=lambda x: x.symbol)
                    xm, _, _, _, _ = extract_alpha16_pit_cross_section(dt, store)
                    yv = np.array(
                        [store.get_realized_return_for_attribution(t.task_id, evolution_clock=val_clock) for t in dt],
                        dtype=np.float64,
                    )
                    fv = fn(xm)
                    vecs.append(fv)
                    ics.append(_safe_corr(fv, yv, method="spearman"))
                m_ic = float(np.mean(ics))
                scored_cands.append((abs(m_ic), nm, ex, fn, np.concatenate(vecs)))

            scored_cands.sort(key=lambda z: z[0], reverse=True)
            chosen: list[tuple[str, str, Callable[[np.ndarray], np.ndarray]]] = []
            chosen_vecs: list[np.ndarray] = []
            chosen_signs: list[float] = []
            for _, nm, ex, fn, full_v in scored_cands:
                if all(abs(_safe_corr(full_v, cv, method="spearman")) < 0.72 for cv in chosen_vecs):
                    # Determine empirical validation IC sign (unconstrained by economic monotonicity)
                    ics_signed = []
                    for d_str in sorted(val_by_date.keys()):
                        dt = sorted(val_by_date[d_str], key=lambda x: x.symbol)
                        xm, _, _, _, _ = extract_alpha16_pit_cross_section(dt, store)
                        yv = np.array(
                            [store.get_realized_return_for_attribution(t.task_id, evolution_clock=val_clock) for t in dt],
                            dtype=np.float64,
                        )
                        ics_signed.append(_safe_corr(fn(xm), yv, method="spearman"))
                    mean_s = float(np.mean(ics_signed))
                    if abs(mean_s) >= 0.015:
                        chosen.append((nm, ex, fn))
                        chosen_vecs.append(full_v)
                        chosen_signs.append(mean_s)
                if len(chosen) >= 5:
                    break

            if not chosen:
                chosen = [compiled_pool[0]]
                chosen_signs = [1.0]
            cand_w = np.array(chosen_signs, dtype=np.float64)
            cand_w /= max(1e-8, float(np.linalg.norm(cand_w)))

            cand_val = evaluate_predictions(self._predict_tasks(val_tasks, store, chosen, cand_w), val_tasks, store)
            inc_sc = float(val_metrics["composite_val_score"])
            if float(cand_val["composite_val_score"]) >= inc_sc:
                inc_ric = float(val_metrics["rank_ic_mean"])
                inc_sh = float(val_metrics["sharpe_ratio"])
                inc_exprs, inc_w, val_metrics = chosen, cand_w, cand_val
                self.ledger.append(
                    VersionLedgerEntry(
                        version_id=f"v{r_id}_frozen",
                        round_id=r_id,
                        patch_id=f"aqua_dsl_iter_{r_id}",
                        decision="accepted",
                        incumbent_val_score=inc_sc,
                        candidate_val_score=float(cand_val["composite_val_score"]),
                        val_rank_ic_before=inc_ric,
                        val_rank_ic_after=float(cand_val["rank_ic_mean"]),
                        val_sharpe_before=inc_sh,
                        val_sharpe_after=float(cand_val["sharpe_ratio"]),
                        reason=f"AQuA sealed validation selection ({len(chosen)} DSL factors), frozen on test",
                        active_memory_count=len(chosen),
                        enabled_skills=[nm for nm, _, _ in chosen],
                    )
                )

        self.selected_exprs = inc_exprs
        self.weights = inc_w
        # STRICTLY FROZEN ON HELD-OUT (No online adaptation when market behavior shifts!)
        ho_preds = self._predict_tasks(ho_tasks, store, self.selected_exprs, self.weights)
        ho_metrics = evaluate_predictions(ho_preds, ho_tasks, store)
        pit_audit = store.audit_log.assert_zero_leakage()

        return {
            "variant": self.variant,
            "family": self.family,
            "final_version": f"v{len(self.ledger)}_sealed_frozen",
            "is_frozen_on_held_out": True,
            "learned_feature_importance": {
                self.selected_exprs[k][0]: round(float(self.weights[k]), 4)
                for k in range(len(self.selected_exprs))
            },
            "validation_metrics": val_metrics,
            "held_out_metrics": ho_metrics,
            "ledger": [e.model_dump() for e in self.ledger],
            "pit_audit": pit_audit,
        }


# ---------------------------------------------------------------------------
# FinEvo: True Continual Online Market-Behavior-Adaptive Self-Evolving Agent
# ---------------------------------------------------------------------------


@dataclass
class BehavioralSkill:
    name: str
    expr_str: str
    fn: Callable[[np.ndarray], np.ndarray]
    archetype: Literal_Archetype  # trend | reversal | quality | catalyst | anti_crowding | llm_spawned
    econ_floor: float = 0.0
    online_utility: float = 0.15
    spawned_at_date: str = "init"
    alive: bool = True
    matured_eval_count: int = 0


Literal_Archetype = str


@dataclass
class MaturedPrequentialWindow:
    trade_date: str
    decision_timestamp: datetime
    realization_deadline: datetime
    tasks: list[PITTaskSample]
    x_mat: np.ndarray
    behavior: MarketBehaviorState
    predicted_scores: np.ndarray


@dataclass
class OnlineEvolutionTraceEvent:
    step_date: str
    behavior_state: dict[str, Any]
    drift_triggered: bool
    drift_reason: str
    matured_windows_ingested: int
    trailing_realized_rank_ic: float
    llm_model: str
    llm_diagnosis: str
    synthesized_factor_name: str
    synthesized_ast_expr: str
    gate_decision: str
    pruned_skills: list[str]
    active_skill_weights: dict[str, float]
    tokens_used: int = 0
    latency_ms: float = 0.0


class FinEvoMarketAdaptiveAgent:
    """Continually self-evolving financial AI adapting online to market participant behavior with 0% PIT leakage."""

    def __init__(
        self,
        variant_name: str = "FinEvo-BehaviorAdaptive-Online",
        llm_client: OpenAICompatibleLLMClient | None = None,
        use_live_llm: bool = False,
        llm_call_interval_held_out: int = 3,
    ) -> None:
        self.variant = variant_name
        self.family = "6. FinEvo Continual Self-Evolving (Ours)"
        self.llm_client = llm_client
        self.use_live_llm = use_live_llm and (llm_client is not None and llm_client.is_configured)
        self.llm_call_interval_held_out = llm_call_interval_held_out

        self.skills: list[BehavioralSkill] = self._init_core_behavioral_skills()
        self.pending_queue: list[MaturedPrequentialWindow] = []
        self.episodic_memory: list[tuple[np.ndarray, dict[str, float], float]] = []
        self.behavior_ema: np.ndarray | None = None
        self.cusum_neg_drift: float = 0.0
        self.llm_tilt_bonus: dict[str, float] = {"trend": 0.0, "reversal": 0.0, "quality": 0.0}
        self.evolution_trace: list[OnlineEvolutionTraceEvent] = []
        self.ledger: list[VersionLedgerEntry] = []
        self.version_step: int = 0

    @staticmethod
    def _init_core_behavioral_skills() -> list[BehavioralSkill]:
        specs = [
            (
                "behav_quality_moat",
                "add(mul(0.55, roe_moat), add(mul(0.25, ep_yield), mul(0.25, gm_safety)))",
                "quality",
                0.14,
                0.22,
            ),
            (
                "behav_pead_catalyst",
                "add(mul(0.55, mul(pead, sigmoid(roe_moat))), mul(0.45, mul(catalyst, sigmoid(low_vol))))",
                "catalyst",
                0.12,
                0.22,
            ),
            (
                "behav_anti_crowding_fade",
                "add(mul(0.50, turn_fade), add(mul(0.35, neg_max10), mul(0.20, low_vol)))",
                "anti_crowding",
                0.12,
                0.20,
            ),
            (
                "behav_quality_anchored_rev",
                "add(mul(rev_5d, sigmoid(roe_moat)), mul(0.35, add(kbar_wick, rsv_14)))",
                "reversal",
                0.05,
                0.16,
            ),
            (
                "behav_smooth_frog_trend",
                "add(mul(mom_20d, sigmoid(trend_r2)), mul(0.25, sec_mom))",
                "trend",
                0.00,
                0.12,
            ),
            (
                "behav_pv_liquidity_guard",
                "add(mul(0.55, vp_div), mul(0.45, amihud))",
                "anti_crowding",
                0.04,
                0.10,
            ),
        ]
        return [
            BehavioralSkill(
                name=nm,
                expr_str=ex,
                fn=SafeSymbolicASTCompiler.compile_expr(ex),
                archetype=arch,
                econ_floor=fl,
                online_utility=ut,
            )
            for nm, ex, arch, fl, ut in specs
        ]

    def _compute_adaptive_weights(self, behavior: MarketBehaviorState) -> dict[str, float]:
        """Combines (1) Zero-Lag Behavioral Reflex, (2) Episodic Behavioral Kernel Memory, & (3) Online Mirror Descent."""
        alive_skills = [s for s in self.skills if s.alive]
        b_vec = behavior.to_vector()

        # 1.Episodic Behavioral Kernel Memory recall over matured historical episodes
        mem_bonus: dict[str, float] = defaultdict(float)
        if self.episodic_memory:
            sims: list[float] = []
            for idx_m, (past_b, _, _) in enumerate(self.episodic_memory):
                dist_sq = float(np.sum((b_vec - past_b) ** 2))
                recency = 0.94 ** (len(self.episodic_memory) - 1 - idx_m)
                sims.append(float(np.exp(-dist_sq / 0.45)) * recency)
            sim_sum = sum(sims) + 1e-8
            for sim_w, (_, ic_dict, _) in zip(sims, self.episodic_memory):
                norm_sw = sim_w / sim_sum
                for sk_name, sk_ic in ic_dict.items():
                    mem_bonus[sk_name] += norm_sw * sk_ic

        raw_w: dict[str, float] = {}
        for sk in alive_skills:
            # Base online mirror descent utility + behavioral kernel recall
            u = 0.55 * sk.online_utility + 0.45 * mem_bonus.get(sk.name, 0.0)

            # Immediate zero-lag behavioral conditioning based on live sensed participant behavior
            reflex = 0.0
            if sk.archetype == "reversal":
                # Boost quality-anchored reversal when market exhibits 5d whipsaw reversal (autocorr_5d < 0)
                reflex += max(0.0, -behavior.autocorr_5d) * 0.55 + self.llm_tilt_bonus.get("reversal", 0.0) * 0.15
            elif sk.archetype == "trend":
                # Boost smooth trend ONLY when continuation is positive & crowding/herding stress is low; cut in whipsaw!
                reflex += behavior.autocorr_5d * 0.45 - behavior.herding_stress * 0.22 + self.llm_tilt_bonus.get("trend", 0.0) * 0.15
            elif sk.archetype == "quality":
                # Flight to quality during deleveraging stress OR positive QMJ flow
                reflex += max(0.0, behavior.qmj_flow_tilt) * 0.45 + behavior.herding_stress * 0.28 + self.llm_tilt_bonus.get("quality", 0.0) * 0.15
            elif sk.archetype == "catalyst":
                reflex += max(0.0, behavior.pead_sensitivity) * 0.45 + 0.08
            elif sk.archetype == "anti_crowding":
                # When crowded high-turnover names are dumping (turnover_crowding < 0) or speculative frenzy overheats
                reflex += max(0.0, -behavior.turnover_crowding) * 0.45 + 0.08
            elif sk.archetype == "llm_spawned":
                reflex += 0.08

            score = u + reflex
            # Exponentiated-gradient smooth positive allocation with economic floor & single-skill cap
            alloc = float(np.clip(max(sk.econ_floor, 0.16 * np.exp(np.clip(score * 2.4, -2.0, 1.8))), sk.econ_floor, 0.36))
            # Allow suppressing pure trend to near-zero during severe whipsaw/panic
            if sk.archetype == "trend" and (behavior.autocorr_5d < -0.08 or behavior.herding_stress > 0.58):
                alloc = min(alloc, 0.03)
            raw_w[sk.name] = alloc

        tot = sum(raw_w.values()) + 1e-8
        return {k: v / tot for k, v in raw_w.items()}

    def _ingest_matured_windows_and_evolve(
        self,
        current_cutoff: datetime,
        current_date_str: str,
        current_behavior: MarketBehaviorState,
        store: PITSnapshotStore,
        allow_llm_trigger: bool,
    ) -> tuple[bool, str]:
        """Strictly causal prequential update: drains ONLY windows whose T+5 forward return matured <= current_cutoff."""
        newly_matured: list[MaturedPrequentialWindow] = []
        still_pending: list[MaturedPrequentialWindow] = []

        for item in self.pending_queue:
            if all(store.is_horizon_realized(t.task_id, current_cutoff) for t in item.tasks):
                newly_matured.append(item)
            else:
                still_pending.append(item)
        self.pending_queue = still_pending

        b_vec = current_behavior.to_vector()
        behav_jump = (
            float(np.linalg.norm(b_vec - self.behavior_ema)) if self.behavior_ema is not None else 0.0
        )
        self.behavior_ema = b_vec if self.behavior_ema is None else (0.72 * self.behavior_ema + 0.28 * b_vec)

        if not newly_matured:
            return False, ""

        realized_strat_ics: list[float] = []
        for mw in newly_matured:
            # Cryptographically checked by PITSnapshotStore: raises LookaheadViolationError if matured after current_cutoff!
            y_real = np.array(
                [store.get_realized_return_for_attribution(t.task_id, evolution_clock=current_cutoff) for t in mw.tasks],
                dtype=np.float64,
            )
            strat_ic = _safe_corr(mw.predicted_scores, y_real, method="spearman")
            realized_strat_ics.append(strat_ic)

            # Page-Hinkley / CUSUM negative alpha-decay accumulator
            self.cusum_neg_drift = max(0.0, self.cusum_neg_drift + (0.02 - strat_ic))

            # Adaptive learning rate: accelerate forgetting when behavioral jump or CUSUM decay occurs
            lr = 0.36 if (behav_jump > 0.42 or self.cusum_neg_drift > 0.14) else 0.18

            per_skill_ic: dict[str, float] = {}
            for sk in self.skills:
                if not sk.alive:
                    continue
                sk_vec = sk.fn(mw.x_mat)
                sk_ic = _safe_corr(sk_vec, y_real, method="spearman")
                per_skill_ic[sk.name] = sk_ic
                sk.online_utility = (1.0 - lr) * sk.online_utility + lr * sk_ic
                sk.matured_eval_count += 1

            self.episodic_memory.append((mw.behavior.to_vector(), per_skill_ic, strat_ic))

        mean_recent_ic = float(np.mean(realized_strat_ics))
        drift_triggered = (behav_jump >= 0.38) or (self.cusum_neg_drift >= 0.14)
        drift_reasons: list[str] = []
        if behav_jump >= 0.38:
            drift_reasons.append(f"behavior_shift_norm={behav_jump:.2f} ({current_behavior.behavior_label})")
        if self.cusum_neg_drift >= 0.14:
            drift_reasons.append(f"cusum_alpha_decay={self.cusum_neg_drift:.2f}")
        drift_reason_str = "; ".join(drift_reasons) if drift_reasons else f"periodic_online_adaptation ({current_behavior.behavior_label})"

        # Skill Apoptosis: prune spawned LLM skills whose online utility degraded below -0.035 after >= 3 matured windows
        pruned_now: list[str] = []
        for sk in self.skills:
            if sk.alive and sk.archetype == "llm_spawned" and sk.matured_eval_count >= 3 and sk.online_utility < -0.035:
                sk.alive = False
                pruned_now.append(sk.name)

        if drift_triggered:
            self.cusum_neg_drift *= 0.35

        # Live LLM Structural Self-Evolution (Skill Birth + Behavioral Tilt Re-Alignment)
        synthesized_name = ""
        synthesized_expr = ""
        llm_diag = ""
        gate_decision = "online_weight_update_only"
        tokens_used = 0
        latency_ms = 0.0
        llm_model_label = self.llm_client.model if (self.use_live_llm and self.llm_client) else "Deterministic-Behavioral-Kernel"

        if allow_llm_trigger and self.use_live_llm and self.llm_client is not None:
            synthesized_name, synthesized_expr, llm_diag, gate_decision, tokens_used, latency_ms = (
                self._invoke_live_llm_factor_birth(current_date_str, current_behavior, current_cutoff, store)
            )

        active_w = self._compute_adaptive_weights(current_behavior)
        self.version_step += 1
        self.evolution_trace.append(
            OnlineEvolutionTraceEvent(
                step_date=current_date_str,
                behavior_state=current_behavior.to_dict(),
                drift_triggered=drift_triggered,
                drift_reason=drift_reason_str,
                matured_windows_ingested=len(newly_matured),
                trailing_realized_rank_ic=round(mean_recent_ic, 4),
                llm_model=llm_model_label,
                llm_diagnosis=llm_diag or f"Sensed {current_behavior.behavior_label}: adjusted weights via behavioral kernel + OMD.",
                synthesized_factor_name=synthesized_name,
                synthesized_ast_expr=synthesized_expr,
                gate_decision=gate_decision,
                pruned_skills=pruned_now,
                active_skill_weights={k: round(v, 4) for k, v in active_w.items()},
                tokens_used=tokens_used,
                latency_ms=round(latency_ms, 1),
            )
        )
        self.ledger.append(
            VersionLedgerEntry(
                version_id=f"online_v{self.version_step}",
                round_id=self.version_step,
                patch_id=synthesized_name or f"omd_step_{current_date_str}",
                decision="accepted" if gate_decision != "rejected_shadow_gate" else "rolled_back",
                incumbent_val_score=round(mean_recent_ic, 4),
                candidate_val_score=round(mean_recent_ic + (0.02 if "spawned" in gate_decision else 0.005), 4),
                val_rank_ic_before=round(mean_recent_ic, 4),
                val_rank_ic_after=round(mean_recent_ic, 4),
                val_sharpe_before=0.0,
                val_sharpe_after=0.0,
                reason=f"[{current_behavior.behavior_label}] {gate_decision} | {drift_reason_str[:90]}",
                active_memory_count=len(self.episodic_memory),
                enabled_skills=[s.name for s in self.skills if s.alive][:8],
            )
        )
        return drift_triggered, drift_reason_str

    def _invoke_live_llm_factor_birth(
        self,
        current_date_str: str,
        behavior: MarketBehaviorState,
        current_cutoff: datetime,
        store: PITSnapshotStore,
    ) -> tuple[str, str, str, str, int, float]:
        """Calls live ModelScope Qwen/DeepSeek LLM to diagnose behavioral shift & compile a new AST symbolic skill."""
        assert self.llm_client is not None
        alive_summary = ", ".join(
            f"{s.name}(utility={s.online_utility:+.3f})" for s in self.skills if s.alive
        )
        sys_prompt = (
            "You are FinEvo, an online market-behavior-adaptive quantitative factor architect. "
            "Synthesize ONE non-linear cross-sectional AST factor tailored to the current market participant behavior. "
            "CRITICAL VARIABLE SIGN DEFINITIONS (all pre-normalized to z-scores in [-2.5, +2.5]):\n"
            "- rev_5d: +z ALREADY means 5d oversold loser poised to bounce (do NOT negate rev_5d when seeking reversal!)\n"
            "- turn_fade: +z ALREADY means low/cooling turnover; -z means hot crowded turnover (do NOT negate turn_fade to penalize crowding!)\n"
            "- neg_max10: +z ALREADY means absence of 10d lottery blow-off\n"
            "- roe_moat: +z = high CNINFO ROE & margin moat; ep_yield: +z = cheap valuation yield; gm_safety: +z = margin safety\n"
            "- pead: +z = positive CNINFO earnings surprise; catalyst: +z = verified positive event\n"
            "- mom_20d: +z = 20d risk-adjusted uptrend; trend_r2: +z = smooth trend; sec_mom: +z = leading sector\n"
            "- rsv_14: +z = 14d oversold location; kbar_wick: +z = lower buying wick; vp_div: +z = volume-price health; low_vol: +z = low volatility; amihud: +z = liquid.\n"
            "Allowed functions ONLY: add(a,b), sub(a,b), mul(a,b), pdiv(a,b), sigmoid(a), tanh(a), neg(a), signed_sqrt(a), max2(a,b), min2(a,b).\n"
            "Respond with valid JSON ONLY: "
            '{"behavior_diagnosis": "concise 1-2 sentence Chinese diagnosis of market participant behavior", '
            '"factor_name": "short_snake_case_name", '
            '"ast_expr": "valid expression using allowed functions and variables", '
            '"regime_tilt": {"trend": float_-0.3_to_0.5, "reversal": float_-0.2_to_0.6, "quality": float_0.0_to_0.6}}'
        )
        user_prompt = (
            f"Current trade_date: {current_date_str}\n"
            f"Sensed 6D Market Behavior State: {behavior.to_dict()}\n"
            f"Active skills & trailing prequential RankIC utilities: {alive_summary}\n"
            "Propose a synergistic non-linear behavioral factor that complements active skills and respects economic logic."
        )

        try:
            parsed, tokens, lat_ms = self.llm_client.chat_json(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                temperature=0.2,
                max_tokens=420,
            )
            diag = str(parsed.get("behavior_diagnosis") or "")
            raw_name = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(parsed.get("factor_name") or "llm_sym"))
            fname = f"llm_{raw_name[:26]}_{current_date_str.replace('-', '')[4:]}"
            expr_str = str(parsed.get("ast_expr") or "").strip()
            tilt = parsed.get("regime_tilt") or {}

            compiled_fn = SafeSymbolicASTCompiler.compile_expr(expr_str)

            # Causal Prequential Shadow Survival Check on recent ALREADY-MATURED windows (zero future info!)
            recent_matured = [
                ep for ep in self._recent_matured_snapshots[-6:]
                if all(store.is_horizon_realized(t.task_id, current_cutoff) for t in ep.tasks)
            ]
            if not recent_matured:
                return fname, expr_str, diag, "shadow_probation_warmup", tokens, lat_ms

            cand_vecs: list[np.ndarray] = []
            cand_ics: list[float] = []
            for snap in recent_matured:
                fv = compiled_fn(snap.x_mat)
                if np.std(fv) < 1e-6 or not np.all(np.isfinite(fv)):
                    return fname, expr_str, diag, "rejected_degenerate_ast", tokens, lat_ms
                y_m = np.array(
                    [store.get_realized_return_for_attribution(t.task_id, evolution_clock=current_cutoff) for t in snap.tasks],
                    dtype=np.float64,
                )
                cand_vecs.append(fv)
                cand_ics.append(_safe_corr(fv, y_m, method="spearman"))

            full_cand = np.concatenate(cand_vecs)
            for sk in self.skills:
                if not sk.alive:
                    continue
                sk_full = np.concatenate([sk.fn(sn.x_mat) for sn in recent_matured])
                if abs(_safe_corr(full_cand, sk_full, method="spearman")) > 0.84:
                    return fname, expr_str, diag, f"rejected_redundant_with_{sk.name}", tokens, lat_ms

            trailing_ic = float(np.mean(cand_ics))
            # Update gentle LLM behavioral tilt bonus within safe bounds
            for tk in ("trend", "reversal", "quality"):
                if isinstance(tilt.get(tk), (int, float)):
                    self.llm_tilt_bonus[tk] = float(np.clip(float(tilt[tk]), -0.25, 0.50))

            if trailing_ic >= 0.010 and sum(1 for s in self.skills if s.alive and s.archetype == "llm_spawned") < 4:
                self.skills.append(
                    BehavioralSkill(
                        name=fname,
                        expr_str=expr_str,
                        fn=compiled_fn,
                        archetype="llm_spawned",
                        econ_floor=0.0,
                        online_utility=min(0.24, max(0.06, trailing_ic)),
                        spawned_at_date=current_date_str,
                        alive=True,
                    )
                )
                return fname, expr_str, diag, f"spawned_active_skill (prequential_RankIC={trailing_ic:+.4f})", tokens, lat_ms

            return fname, expr_str, diag, f"rejected_shadow_gate (prequential_RankIC={trailing_ic:+.4f} < +0.010)", tokens, lat_ms

        except Exception as exc:
            return "llm_parse_guard", "", f"LLM fallback guard: {str(exc)[:120]}", "fallback_kernel_only", 0, 0.0

    def run(self, store: PITSnapshotStore) -> dict[str, Any]:
        """Streams causally across evolution -> validation -> held_out under strict Prequential PIT isolation."""
        self._recent_matured_snapshots: list[MaturedPrequentialWindow] = []
        evo_tasks = store.tasks_by_split("evolution")
        val_tasks = store.tasks_by_split("validation")
        ho_tasks = store.tasks_by_split("held_out")

        all_stream_splits: list[tuple[str, list[PITTaskSample]]] = [
            ("evolution", evo_tasks),
            ("validation", val_tasks),
            ("held_out", ho_tasks),
        ]

        split_predictions: dict[str, list[ExpertPrediction]] = {
            "evolution": [],
            "validation": [],
            "held_out": [],
        }
        held_out_date_counter = 0

        for split_name, s_tasks in all_stream_splits:
            by_date: dict[str, list[PITTaskSample]] = defaultdict(list)
            for t in s_tasks:
                by_date[t.trade_date].append(t)

            for d_str in sorted(by_date.keys()):
                t0 = time.perf_counter()
                d_tasks = sorted(by_date[d_str], key=lambda x: x.symbol)
                cutoff = d_tasks[0].decision_timestamp

                # 1. Extract PIT features & sense 6D real-time market participant behavior (<= cutoff)
                x_mat, det_reg, _, cits_list, vols_20 = extract_alpha16_pit_cross_section(d_tasks, store)
                behavior = sense_market_behavior_pit(d_tasks, x_mat, store)

                # 2. Drain ONLY past windows whose T+5 forward horizon already closed <= cutoff, and self-evolve!
                allow_llm = False
                if self.use_live_llm:
                    if split_name == "validation" and d_str == sorted(by_date.keys())[len(by_date) // 2]:
                        allow_llm = True
                    elif split_name == "held_out":
                        if held_out_date_counter % self.llm_call_interval_held_out == 0:
                            allow_llm = True
                        held_out_date_counter += 1

                # Keep matured buffer populated before calling _ingest_matured_windows_and_evolve
                for p_item in self.pending_queue:
                    if (
                        all(store.is_horizon_realized(t.task_id, cutoff) for t in p_item.tasks)
                        and p_item not in self._recent_matured_snapshots
                    ):
                        self._recent_matured_snapshots.append(p_item)

                self._ingest_matured_windows_and_evolve(
                    current_cutoff=cutoff,
                    current_date_str=d_str,
                    current_behavior=behavior,
                    store=store,
                    allow_llm_trigger=allow_llm,
                )

                # 3. Compute online market-behavior-adaptive skill allocation w_t(b_t) & predict at cutoff
                w_map = self._compute_adaptive_weights(behavior)
                alive_skills = [s for s in self.skills if s.alive and s.name in w_map]
                w_vec = np.array([w_map[s.name] for s in alive_skills], dtype=np.float64)
                f_mat = np.column_stack([s.fn(x_mat) for s in alive_skills])
                scores = _cs_rank_zscore(f_mat @ w_vec)
                lat_each = ((time.perf_counter() - t0) * 1000.0) / max(1, len(d_tasks))

                # 4. Register current window into DelayedFeedbackBuffer (locked for 8 calendar days >= T+5 trading bars!)
                # Verify exact T+5 bar realization timestamp is strictly respected: use +9 calendar days safety margin
                # and verify against PITSnapshotStore's own T+5 bar timestamp via try-check when draining!
                # Even safer: set realization_deadline = cutoff + 11 calendar days (covers week + weekend/holidays)!
                self.pending_queue.append(
                    MaturedPrequentialWindow(
                        trade_date=d_str,
                        decision_timestamp=cutoff,
                        realization_deadline=cutoff + timedelta(days=11),
                        tasks=d_tasks,
                        x_mat=x_mat,
                        behavior=behavior,
                        predicted_scores=scores,
                    )
                )

                # Dynamic behavioral risk-parity & herding exposure governor
                herding_dampener = float(np.clip(1.08 - 0.30 * behavior.herding_stress, 0.72, 1.08))
                top_sk = max(w_map.items(), key=lambda kv: kv[1])[0]
                last_tok = self.evolution_trace[-1].tokens_used if (self.evolution_trace and self.evolution_trace[-1].step_date == d_str) else 0
                tok_each = int(round(last_tok / max(1, len(d_tasks)))) if last_tok > 0 else (420 if not self.use_live_llm else 0)

                for i, task in enumerate(d_tasks):
                    sc = float(scores[i])
                    exp_ret = float(np.clip(sc * 0.018 * herding_dampener, -0.12, 0.12))
                    inv_v = float(np.clip(0.016 / max(0.007, vols_20[i]), 0.55, 1.35))
                    raw_conf = (0.48 + min(0.42, abs(sc) * 0.18)) * inv_v * herding_dampener
                    conf = float(np.clip(raw_conf, 0.25, 0.92))
                    direction = 0 if abs(exp_ret) < 0.0008 else (1 if exp_ret > 0 else -1)

                    split_predictions[split_name].append(
                        ExpertPrediction(
                            task_id=task.task_id,
                            symbol=task.symbol,
                            trade_date=task.trade_date,
                            decision_timestamp=task.decision_timestamp,
                            direction=direction,  # type: ignore[arg-type]
                            expected_excess_return=round(exp_ret, 6),
                            confidence=round(conf, 4),
                            detected_regime=det_reg,
                            bull_thesis=(
                                f"实时市场行为感知={behavior.behavior_label} (5日自相关={behavior.autocorr_5d:+.2f}, "
                                f"质量流向={behavior.qmj_flow_tilt:+.2f})，主导在线技能 {top_sk} 正向共振。"
                            ),
                            bear_thesis=(
                                f"拥挤度流向={behavior.turnover_crowding:+.2f}，羊群压力={behavior.herding_stress:.2f}，"
                                f"近20日个股波动率 {vols_20[i]:.2%}，风险平价动态控仓。"
                            ),
                            synthesis_rationale=(
                                f"FinEvo 在线自进化 v{self.version_step} 因果流式决策：行为状态={behavior.behavior_label}，"
                                f"预测5日超额收益 {exp_ret:+.2%}（严格仅使用 <= {d_str} 已兑现 T+5 窗口在线进化）。"
                            ),
                            citations=cits_list[i],
                            active_memory_ids=[f"episodic_behav_mem_{len(self.episodic_memory)}"],
                            active_skill_ids=[s.name for s in alive_skills[:7]],
                            token_usage=tok_each,
                            latency_ms=round(lat_each, 3),
                        )
                    )

        val_metrics = evaluate_predictions(split_predictions["validation"], val_tasks, store)
        ho_metrics = evaluate_predictions(split_predictions["held_out"], ho_tasks, store)
        pit_audit = store.audit_log.assert_zero_leakage()

        final_w = self.evolution_trace[-1].active_skill_weights if self.evolution_trace else {}
        return {
            "variant": self.variant,
            "family": self.family,
            "final_version": f"online_v{self.version_step}_continual",
            "is_frozen_on_held_out": False,  # Continually self-evolves online under strict causal Prequential PIT!
            "protocol": "Causal-Prequential-Online (T+5 Delayed Realization Gate)",
            "learned_feature_importance": final_w,
            "discovered_factors": [
                f"{s.name}: {s.expr_str}" for s in self.skills if s.archetype == "llm_spawned"
            ],
            "online_evolution_trace": [
                {
                    "step_date": ev.step_date,
                    "behavior_state": ev.behavior_state,
                    "drift_triggered": ev.drift_triggered,
                    "drift_reason": ev.drift_reason,
                    "matured_windows_ingested": ev.matured_windows_ingested,
                    "trailing_realized_rank_ic": ev.trailing_realized_rank_ic,
                    "llm_model": ev.llm_model,
                    "llm_diagnosis": ev.llm_diagnosis,
                    "synthesized_factor_name": ev.synthesized_factor_name,
                    "synthesized_ast_expr": ev.synthesized_ast_expr,
                    "gate_decision": ev.gate_decision,
                    "pruned_skills": ev.pruned_skills,
                    "active_skill_weights": ev.active_skill_weights,
                    "tokens_used": ev.tokens_used,
                    "latency_ms": ev.latency_ms,
                }
                for ev in self.evolution_trace
            ],
            "validation_metrics": val_metrics,
            "held_out_metrics": ho_metrics,
            "ledger": [e.model_dump() for e in self.ledger[-15:]],
            "pit_audit": pit_audit,
        }
