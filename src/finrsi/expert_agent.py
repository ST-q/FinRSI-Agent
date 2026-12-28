"""Open-World Stock Expert Digital-Twin Agent with Strictly Causal PIT Inference & Attribution."""

from __future__ import annotations

from datetime import datetime
import time

import numpy as np

from finrsi.llm_client import OpenAICompatibleLLMClient
from finrsi.pit_data import PITSnapshotStore
from finrsi.rsi_harness import ControlledRSIHarness
from finrsi.schemas import (
    AttributionRecord,
    EvidenceCitation,
    ExpertPrediction,
    PITTaskSample,
    RegimeType,
)


class StockExpertAgent:
    """Executes structured PIT multi-source retrieval, causal regime inference, forecast, & attribution."""

    def __init__(
        self,
        harness: ControlledRSIHarness,
        llm_client: OpenAICompatibleLLMClient | None = None,
        use_live_llm: bool = False,
    ) -> None:
        self.harness = harness
        self.llm_client = llm_client or OpenAICompatibleLLMClient()
        self.use_live_llm = use_live_llm and self.llm_client.is_configured

    @staticmethod
    def infer_regime_causally(bars_market_rets: np.ndarray) -> RegimeType:
        """Infers market regime strictly from trailing PIT market returns & volatility (NO label peek!)."""
        if len(bars_market_rets) < 8:
            return "sideways_rotation"
        recent = bars_market_rets[-10:]
        cum_mkt = float(np.sum(recent))
        mkt_vol = float(np.std(recent))
        if cum_mkt <= -0.010 or mkt_vol >= 0.0142:
            return "bear_drawdown"
        if cum_mkt >= 0.009 and mkt_vol < 0.0135:
            return "bull_growth"
        return "sideways_rotation"

    def predict(self, task: PITTaskSample, store: PITSnapshotStore) -> ExpertPrediction:
        t0 = time.perf_counter()
        cutoff = task.decision_timestamp

        # 1. Strict PIT retrieval across 3 modalities: price/volume bars, filings, and pre-cutoff news
        bars = store.get_bars(task.symbol, as_of=cutoff, lookback=25, caller="expert_agent")
        filings = store.get_filings(task.symbol, as_of=cutoff, lookback=2, caller="expert_agent")
        events = store.get_events(task.symbol, as_of=cutoff, lookback_days=7, caller="expert_agent")

        latest_bar = bars[-1]
        closes = np.array([b.close for b in bars], dtype=np.float64)
        mkt_rets = np.array([b.market_return for b in bars], dtype=np.float64)
        stock_rets = np.diff(closes) / np.maximum(closes[:-1], 1e-8)
        excess_rets = stock_rets - mkt_rets[1:] if len(stock_rets) > 0 else np.zeros(1)

        trail_5d_excess = float(np.sum(excess_rets[-5:])) if len(excess_rets) >= 5 else 0.0
        trail_15d_vol = float(np.std(excess_rets[-15:])) if len(excess_rets) >= 6 else 0.012

        detected_regime = self.infer_regime_causally(mkt_rets)
        memories = self.harness.retrieve_for_regime(detected_regime, top_k=4)
        mem_adjust: dict[str, float] = {}
        conf_mult = 1.0
        for m in memories:
            conf_mult *= m.confidence_multiplier
            for k, v in m.weight_adjustments.items():
                mem_adjust[k] = mem_adjust.get(k, 0.0) + v

        citations: list[EvidenceCitation] = [
            EvidenceCitation(
                source_type="market_bar",
                record_id=latest_bar.record_id,
                published_at=latest_bar.published_at,
                metric_name="close",
                cited_value=latest_bar.close,
            )
        ]

        latest_filing = filings[-1] if filings else None
        if latest_filing is not None:
            citations.append(
                EvidenceCitation(
                    source_type="financial_filing",
                    record_id=latest_filing.record_id,
                    published_at=latest_filing.published_at,
                    metric_name="net_profit_yoy",
                    cited_value=latest_filing.net_profit_yoy,
                )
            )
            citations.append(
                EvidenceCitation(
                    source_type="financial_filing",
                    record_id=latest_filing.record_id,
                    published_at=latest_filing.published_at,
                    metric_name="roe",
                    cited_value=latest_filing.roe,
                )
            )

        recent_event = events[-1] if events else None
        if recent_event is not None:
            citations.append(
                EvidenceCitation(
                    source_type="news_event",
                    record_id=recent_event.record_id,
                    published_at=recent_event.published_at,
                    metric_name="sentiment_score",
                    cited_value=recent_event.sentiment_score,
                )
            )

        skills = self.harness.skills
        active_skill_ids: list[str] = []
        expected_ret = 0.0
        bull_points: list[str] = []
        bear_points: list[str] = []

        # Skill A: Momentum Trend + Memory-Level Regime Shift Directives
        mom_skill = skills["momentum_trend"]
        if mom_skill.enabled:
            active_skill_ids.append(mom_skill.skill_id)
            if detected_regime == "bull_growth":
                mom_w = mom_skill.params.get("bull_weight", 0.34)
            elif detected_regime == "bear_drawdown":
                mom_w = mom_skill.params.get("bear_weight", 0.28)
                if not skills["bear_mean_reversion_guard"].enabled:
                    # Memory-only heuristic dampens momentum chasing coarsely without synthesized reversal operator
                    mom_w = max(0.04, mom_w + 0.55 * mem_adjust.get("bear_mom_shift", 0.0))
            else:
                mom_w = mom_skill.params.get("sideways_weight", 0.24)
                if not skills["bear_mean_reversion_guard"].enabled:
                    mom_w = max(0.05, mom_w + 0.55 * mem_adjust.get("sideways_mom_shift", 0.0))
            mom_contrib = mom_w * trail_5d_excess
            expected_ret += mom_contrib
            if trail_5d_excess >= 0:
                bull_points.append(f"近5日超额动量为 {trail_5d_excess:+.2%}，动量项贡献 {mom_contrib:+.2%}")
            else:
                bear_points.append(f"近5日超额动量走弱 ({trail_5d_excess:+.2%})")

        # Skill B: Dedicated Regime-Adaptive Mean Reversion & Valuation Guard
        rev_skill = skills["bear_mean_reversion_guard"]
        if rev_skill.enabled:
            active_skill_ids.append(rev_skill.skill_id)
            if detected_regime == "bear_drawdown":
                rev_c = -rev_skill.params.get("bear_reversal_weight", 0.36) * trail_5d_excess
                if (
                    latest_filing is not None
                    and latest_filing.pe_ttm > rev_skill.params.get("pe_cap", 42.0)
                    and trail_5d_excess > 0
                ):
                    rev_c -= 0.0080 * ((latest_filing.pe_ttm - 42.0) / 30.0)
                    bear_points.append(f"回撤期高估值(PE={latest_filing.pe_ttm:.1f})追涨反转风险显著")
                expected_ret += rev_c
            elif detected_regime == "sideways_rotation":
                rev_c = -rev_skill.params.get("sideways_reversal_weight", 0.24) * trail_5d_excess
                expected_ret += rev_c

        # Skill C: Fundamental PEAD & Quality Moat (supports both memory-level boost & dedicated skill)
        pead_skill = skills["fundamental_pead"]
        if latest_filing is not None:
            days_since = (cutoff - latest_filing.published_at).days
            quality_raw = (latest_filing.roe - 0.15) * 0.055 - (latest_filing.debt_to_asset - 0.45) * 0.02
            if pead_skill.enabled:
                active_skill_ids.append(pead_skill.skill_id)
                q_w = pead_skill.params.get("quality_weight", 0.32) + 0.25 * mem_adjust.get("quality_boost", 0.0)
                p_w = pead_skill.params.get("pead_weight", 0.45) + 0.25 * mem_adjust.get("pead_boost", 0.0)
                fresh_lim = int(pead_skill.params.get("freshness_days", 22.0))
            else:
                # Memory-only heuristic gives coarse fundamental preference without nonlinear freshness-window skill
                q_w = 0.08 + 0.30 * mem_adjust.get("quality_boost", 0.0)
                p_w = max(-0.40, 0.32 * mem_adjust.get("pead_boost", 0.0))
                fresh_lim = 35

            expected_ret += q_w * quality_raw
            if 0 <= days_since <= fresh_lim and abs(p_w) > 1e-6:
                pead_c = p_w * 0.026 * float(np.tanh((latest_filing.net_profit_yoy - 0.12) * 2.5))
                expected_ret += pead_c
                if pead_c >= 0:
                    bull_points.append(
                        f"最新财报({latest_filing.report_period})净利同比 {latest_filing.net_profit_yoy:+.1%}、ROE {latest_filing.roe:.1%}，处于PEAD盈余漂移窗口"
                    )
                else:
                    bear_points.append(
                        f"最新财报({latest_filing.report_period})净利同比 {latest_filing.net_profit_yoy:+.1%} 低于基准"
                    )

        # Skill D: Event Catalyst & Unverified Hype Filter
        ev_skill = skills["raw_event_sentiment"]
        if ev_skill.enabled and recent_event is not None:
            active_skill_ids.append(ev_skill.skill_id)
            has_hype_mem = mem_adjust.get("hype_fade", 0.0) > 0.05
            min_rel = max(ev_skill.params.get("min_reliability", 0.0), 0.50 if has_hype_mem else 0.0)
            ev_w = ev_skill.params.get("weight", 0.34)
            hype_pen = ev_skill.params.get("hype_contrarian_penalty", 0.0)
            if hype_pen <= 1e-6 and has_hype_mem:
                # Memory-only filters hype headlines (0 weight) without calibrated contrarian fade operator
                hype_pen = 0.0

            if recent_event.source_reliability >= min_rel and recent_event.event_type != "unverified_hype":
                boost = ev_w + 0.35 * mem_adjust.get("verified_catalyst_boost", 0.0)
                ev_c = boost * 0.032 * recent_event.sentiment_score
                expected_ret += ev_c
                if ev_c >= 0:
                    bull_points.append(f"高可信事件催化：{recent_event.headline}")
                else:
                    bear_points.append(f"基本面风险事件：{recent_event.headline}")
            elif min_rel <= 0.05:
                ev_c = ev_w * 0.034 * recent_event.sentiment_score
                expected_ret += ev_c
                bull_points.append(f"舆情热度高企：{recent_event.headline}")
            else:
                fade_c = -hype_pen * 0.028 * recent_event.sentiment_score
                expected_ret += fade_c
                bear_points.append(
                    f"识别低可信度概念炒作噪音(reliability={recent_event.source_reliability:.2f})，执行反向降权防追高"
                )

        # Single-turn reflection baseline: dampens single-task extremes slightly without cross-cycle memory
        if self.harness.single_turn_reflection_only:
            if recent_event is not None and recent_event.source_reliability < 0.30:
                expected_ret *= 0.78
            if trail_15d_vol > 0.017:
                conf_mult *= 0.90

        # Skill E: Volatility-Aware Risk-Adjusted Signal & Confidence Calibrator
        vol_skill = skills["volatility_confidence_calibrator"]
        raw_conf = 0.50 + min(0.42, abs(expected_ret) * 14.5)
        if vol_skill.enabled:
            active_skill_ids.append(vol_skill.skill_id)
            ir_scale = vol_skill.params.get("ir_scaling", 0.0)
            if ir_scale > 0.0:
                vol_norm = 0.012 / max(0.008, trail_15d_vol)
                expected_ret = (1.0 - ir_scale) * expected_ret + ir_scale * (expected_ret * vol_norm)
            if trail_15d_vol > vol_skill.params.get("high_vol_threshold", 0.015):
                raw_conf *= vol_skill.params.get("dampening_factor", 0.78)

        confidence = float(np.clip(raw_conf * conf_mult, 0.35, 0.92))
        expected_ret = float(np.clip(expected_ret, -0.12, 0.12))
        direction = 0 if abs(expected_ret) < 0.0010 else (1 if expected_ret > 0 else -1)

        if not bull_points:
            bull_points.append(
                f"{task.symbol} 当前换手率({latest_bar.turnover_rate:.2f}%)与流动性平稳，下行空间受基本面约束。"
            )
        if not bear_points:
            bear_points.append(
                f"市场处于 {detected_regime} 工况，近15日波动率为 {trail_15d_vol:.2%}，需严格控制单标的仓位。"
            )

        token_usage = self.harness.estimate_context_tokens(memories)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        rationale = (
            f"基于 {cutoff.strftime('%Y-%m-%d %H:%M')} 前公开快照（因果工况识别={detected_regime}，"
            f"激活技能={len(active_skill_ids)}项，命中持久记忆={len(memories)}条），"
            f"预测未来5日超额收益 {expected_ret:+.2%}（置信度 {confidence:.2f}）。"
        )

        return ExpertPrediction(
            task_id=task.task_id,
            symbol=task.symbol,
            trade_date=task.trade_date,
            decision_timestamp=cutoff,
            direction=direction,  # type: ignore[arg-type]
            expected_excess_return=round(expected_ret, 6),
            confidence=round(confidence, 4),
            detected_regime=detected_regime,
            bull_thesis="；".join(bull_points),
            bear_thesis="；".join(bear_points),
            synthesis_rationale=rationale,
            citations=citations,
            active_memory_ids=[m.memory_id for m in memories],
            active_skill_ids=active_skill_ids,
            token_usage=token_usage,
            latency_ms=round(latency_ms, 3),
        )

    def attribute_outcome(
        self,
        pred: ExpertPrediction,
        task: PITTaskSample,
        store: PITSnapshotStore,
        evolution_clock: datetime,
    ) -> AttributionRecord:
        """Performs post-horizon error attribution strictly AFTER `evolution_clock >= realized_at`."""
        realized = store.get_realized_return_for_attribution(
            task.task_id, evolution_clock=evolution_clock
        )
        hit = (
            abs(realized) < 0.006
            if pred.direction == 0
            else ((pred.direction > 0 and realized > 0) or (pred.direction < 0 and realized < 0))
        )

        events = store.get_events(
            task.symbol, as_of=task.decision_timestamp, lookback_days=7, caller="attributor"
        )
        filings = store.get_filings(
            task.symbol, as_of=task.decision_timestamp, lookback=1, caller="attributor"
        )
        bars = store.get_bars(
            task.symbol, as_of=task.decision_timestamp, lookback=16, caller="attributor"
        )
        closes = np.array([b.close for b in bars], dtype=np.float64)
        mkt = np.array([b.market_return for b in bars], dtype=np.float64)
        ex = (np.diff(closes) / np.maximum(closes[:-1], 1e-8)) - mkt[1:] if len(closes) > 2 else np.zeros(1)
        trail_5 = float(np.sum(ex[-5:])) if len(ex) >= 5 else 0.0
        vol_15 = float(np.std(ex[-15:])) if len(ex) >= 6 else 0.012

        if hit:
            cause = "calibrated_hit"
            lesson = "预测方向与实现超额收益一致，保持当前工况技能权重。"
        elif any(e.event_type == "unverified_hype" for e in events) and pred.direction > 0 and realized < 0:
            cause = "unverified_hype_trap"
            lesson = "被低可信度概念炒作舆情误导追高，需开启信源可靠度过滤与反向降权。"
        elif (
            task.regime_tag in ("bear_drawdown", "sideways_rotation")
            and np.sign(trail_5) == pred.direction
            and np.sign(realized) == -pred.direction
        ):
            cause = "regime_momentum_reversal"
            lesson = f"在 {task.regime_tag} 工况下线性外推短期动量导致均值回归亏损，需切换反转保护技能。"
        elif (
            filings
            and (task.decision_timestamp - filings[-1].published_at).days <= 22
            and abs(filings[-1].net_profit_yoy - 0.12) > 0.10
        ):
            cause = "pead_underweight"
            lesson = "低估财报披露后22日内的盈余公告漂移(PEAD)与ROE质量护城河主导效应。"
        elif vol_15 > 0.015 and pred.confidence > 0.72:
            cause = "high_vol_overconfidence"
            lesson = "高波动窗口置信度过高放大组合回撤，需启用波动率感知置信度校准。"
        else:
            cause = "supply_risk_underreaction"
            lesson = "非平稳风格切换噪声冲击，需结合基本面质量与风险事件控制敞口。"

        return AttributionRecord(
            task_id=task.task_id,
            symbol=task.symbol,
            trade_date=task.trade_date,
            regime_tag=task.regime_tag,
            predicted_direction=pred.direction,
            predicted_return=pred.expected_excess_return,
            confidence=pred.confidence,
            realized_excess_return=realized,
            directional_hit=hit,
            root_cause=cause,  # type: ignore[arg-type]
            lesson_summary=lesson,
        )
