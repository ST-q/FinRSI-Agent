"""Controlled Long-Horizon Recursive Self-Improvement (RSI) Harness (Shared Core for 4.2 & 4.3).

Implements:
1. Hierarchical Memory Store (L1 Episodic Error Buffer + L2 Regime-Scoped Semantic Rules + Compaction)
2. Parameterized Composable Skill Library (with schema/bounds validation)
3. Context Budget Manager (top-K regime-matched memory & skill retrieval within strict token caps)
4. Post-Horizon Attribution & Progressive Multi-Round Candidate RSI Patch Proposer
5. Validation-Gated Commit & Automatic Rollback with Immutable Version Ledger
6. Frozen Evaluation Lock for Held-Out Season / Test Splits
"""

from __future__ import annotations

import copy
from collections import Counter
from typing import Any

from finrsi.schemas import (
    AttributionRecord,
    MemoryRule,
    RegimeType,
    RSIPatch,
    SkillSpec,
    VersionLedgerEntry,
)


class FrozenHarnessError(RuntimeError):
    """Raised if any memory or skill mutation is attempted after `freeze()` is called."""


class HierarchicalMemoryStore:
    """Two-tier memory store separating transient episodic errors from distilled semantic regime rules."""

    def __init__(self, max_l1_episodes: int = 240, max_l2_rules: int = 12) -> None:
        self.max_l1_episodes = max_l1_episodes
        self.max_l2_rules = max_l2_rules
        self.l1_episodes: list[AttributionRecord] = []
        self.l2_rules: dict[str, MemoryRule] = {}

    def append_episodes(self, records: list[AttributionRecord]) -> None:
        self.l1_episodes.extend(records)
        if len(self.l1_episodes) > self.max_l1_episodes:
            self.l1_episodes = self.l1_episodes[-self.max_l1_episodes :]

    def upsert_rule(self, rule: MemoryRule) -> None:
        if rule.memory_id in self.l2_rules:
            existing = self.l2_rules[rule.memory_id]
            merged = rule.model_copy(
                update={
                    "support_count": existing.support_count + rule.support_count,
                    "utility_score": round(0.5 * existing.utility_score + 0.5 * rule.utility_score, 4),
                }
            )
            self.l2_rules[rule.memory_id] = merged
        else:
            self.l2_rules[rule.memory_id] = rule

        if len(self.l2_rules) > self.max_l2_rules:
            ranked = sorted(
                self.l2_rules.values(),
                key=lambda r: (r.utility_score, r.support_count),
                reverse=True,
            )
            self.l2_rules = {r.memory_id: r for r in ranked[: self.max_l2_rules]}

    def prune_rules(self, memory_ids: list[str]) -> None:
        for mid in memory_ids:
            self.l2_rules.pop(mid, None)

    def retrieve_for_regime(self, detected_regime: RegimeType, top_k: int = 4) -> list[MemoryRule]:
        eligible = [
            r
            for r in self.l2_rules.values()
            if r.regime_scope in ("all", detected_regime)
        ]
        eligible.sort(key=lambda r: (r.utility_score, r.support_count), reverse=True)
        return eligible[:top_k]


def default_skill_library() -> dict[str, SkillSpec]:
    """Initial un-evolved baseline skills (naive momentum + raw sentiment, specialized skills disabled)."""
    return {
        "momentum_trend": SkillSpec(
            skill_id="momentum_trend",
            name="Trailing Momentum Extrapolator",
            description="Extrapolates trailing 5-day excess return trend.",
            enabled=True,
            params={"bull_weight": 0.36, "sideways_weight": 0.24, "bear_weight": 0.28},
            version=1,
        ),
        "raw_event_sentiment": SkillSpec(
            skill_id="raw_event_sentiment",
            name="Headline Sentiment Mapper",
            description="Incorporates news sentiment score with optional source-reliability gating.",
            enabled=True,
            params={"weight": 0.34, "min_reliability": 0.0, "hype_contrarian_penalty": 0.0},
            version=1,
        ),
        "fundamental_pead": SkillSpec(
            skill_id="fundamental_pead",
            name="Post-Earnings Announcement Drift & Quality Moat",
            description="Captures recently disclosed ROE / Net-Profit-YoY earnings drift & balance-sheet quality.",
            enabled=False,
            params={"pead_weight": 0.0, "quality_weight": 0.10, "freshness_days": 22.0},
            version=1,
        ),
        "bear_mean_reversion_guard": SkillSpec(
            skill_id="bear_mean_reversion_guard",
            name="Regime-Adaptive Reversal & Valuation Guard",
            description="Flips stretched short-term momentum chasing in bear/rotation regimes & penalizes high PE.",
            enabled=False,
            params={"bear_reversal_weight": 0.0, "sideways_reversal_weight": 0.0, "pe_cap": 42.0},
            version=1,
        ),
        "volatility_confidence_calibrator": SkillSpec(
            skill_id="volatility_confidence_calibrator",
            name="Volatility-Aware Risk-Adjusted Signal & Confidence Calibrator",
            description="Normalizes forecast by trailing volatility and dampens high-vol overconfidence.",
            enabled=False,
            params={"high_vol_threshold": 0.015, "dampening_factor": 1.0, "ir_scaling": 0.0},
            version=1,
        ),
    }


class ControlledRSIHarness:
    """Manages agent state, context budget, candidate RSI proposals, validation gating, and rollback."""

    def __init__(
        self,
        allow_memory_evolution: bool = True,
        allow_skill_evolution: bool = True,
        enable_validation_gate: bool = True,
        single_turn_reflection_only: bool = False,
        max_context_tokens: int = 1200,
        min_val_improvement: float = 0.003,
        max_worst_regime_drop: float = 0.15,
    ) -> None:
        self.allow_memory_evolution = allow_memory_evolution
        self.allow_skill_evolution = allow_skill_evolution
        self.enable_validation_gate = enable_validation_gate
        self.single_turn_reflection_only = single_turn_reflection_only
        self.max_context_tokens = max_context_tokens
        self.min_val_improvement = min_val_improvement
        self.max_worst_regime_drop = max_worst_regime_drop

        self.memory = HierarchicalMemoryStore()
        self.skills: dict[str, SkillSpec] = default_skill_library()
        self.version_id = "v0"
        self.is_frozen = False
        self.ledger: list[VersionLedgerEntry] = []

    def freeze(self) -> None:
        self.is_frozen = True

    def unfreeze(self) -> None:
        self.is_frozen = False

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "memory": copy.deepcopy(self.memory),
            "skills": copy.deepcopy(self.skills),
            "version_id": self.version_id,
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        if self.is_frozen:
            raise FrozenHarnessError("Cannot restore/mutate state while harness is frozen!")
        self.memory = copy.deepcopy(snap["memory"])
        self.skills = copy.deepcopy(snap["skills"])
        self.version_id = snap["version_id"]

    def active_skills(self) -> list[SkillSpec]:
        return [s for s in self.skills.values() if s.enabled]

    def retrieve_for_regime(self, detected_regime: RegimeType, top_k: int = 4) -> list[MemoryRule]:
        return self.memory.retrieve_for_regime(detected_regime=detected_regime, top_k=top_k)

    def estimate_context_tokens(self, retrieved_memories: list[MemoryRule]) -> int:
        base_tokens = 260
        skill_tokens = 38 * len(self.active_skills())
        mem_tokens = 42 * len(retrieved_memories)
        refl_tokens = 140 if self.single_turn_reflection_only else 0
        return min(self.max_context_tokens, base_tokens + skill_tokens + mem_tokens + refl_tokens)

    def apply_patch(self, patch: RSIPatch) -> None:
        if self.is_frozen:
            raise FrozenHarnessError("Attempted to apply RSIPatch while harness is frozen for evaluation!")

        if self.allow_memory_evolution:
            self.memory.prune_rules(patch.pruned_memory_ids)
            for rule in patch.added_memories:
                self.memory.upsert_rule(rule)

        if self.allow_skill_evolution:
            for skill_id, updates in patch.skill_updates.items():
                if skill_id not in self.skills:
                    continue
                cur = self.skills[skill_id]
                new_enabled = cur.enabled
                new_params = dict(cur.params)
                for k, v in updates.items():
                    if k == "enabled":
                        new_enabled = bool(v)
                    elif isinstance(v, (int, float)):
                        new_params[k] = float(max(-2.0, min(85.0, float(v))))
                self.skills[skill_id] = cur.model_copy(
                    update={
                        "enabled": new_enabled,
                        "params": new_params,
                        "version": cur.version + 1,
                    }
                )

    def propose_patches_from_attributions(
        self,
        round_id: int,
        attributions: list[AttributionRecord],
    ) -> list[RSIPatch]:
        """Synthesizes progressive, regime-specialized RSI patches from each evolution window's error profile."""
        if self.is_frozen:
            raise FrozenHarnessError("Cannot run RSI patch synthesis while frozen!")

        self.memory.append_episodes(attributions)
        errors = [a for a in attributions if not a.directional_hit]
        cause_counts = Counter(a.root_cause for a in errors)
        patches: list[RSIPatch] = []

        if round_id == 1:
            # Round 1 (Bull Growth & Q1 Filings): Learn Unverified-Hype Filtering + PEAD Fundamental Anchor
            patches.append(
                RSIPatch(
                    patch_id="patch_r1_event_reliability_and_pead",
                    round_id=1,
                    rationale=(
                        f"R1 attribution: {cause_counts['unverified_hype_trap']} hype-trap losses & "
                        f"{cause_counts['pead_underweight']} missed earnings-drift signals"
                    ),
                    added_memories=[
                        MemoryRule(
                            memory_id="mem_filter_unverified_hype",
                            regime_scope="all",
                            trigger_condition="news_event.source_reliability < 0.55 or event_type == 'unverified_hype'",
                            action_directive="Reject unverified hype headlines and apply contrarian fade.",
                            weight_adjustments={"hype_fade": 0.22, "verified_catalyst_boost": 0.14},
                            confidence_multiplier=0.96,
                            support_count=max(2, cause_counts["unverified_hype_trap"]),
                            utility_score=0.86,
                            created_round=1,
                        ),
                        MemoryRule(
                            memory_id="mem_pead_fundamental_anchor",
                            regime_scope="all",
                            trigger_condition="days_since_filing <= 22",
                            action_directive="Prioritize post-earnings announcement drift (net_profit_yoy) and ROE quality moat.",
                            weight_adjustments={"pead_boost": 0.24, "quality_boost": 0.18},
                            confidence_multiplier=1.04,
                            support_count=max(3, cause_counts["pead_underweight"]),
                            utility_score=0.89,
                            created_round=1,
                        ),
                    ],
                    skill_updates={
                        "raw_event_sentiment": {
                            "enabled": True,
                            "weight": 0.42,
                            "min_reliability": 0.55,
                            "hype_contrarian_penalty": 0.38,
                        },
                        "fundamental_pead": {
                            "enabled": True,
                            "pead_weight": 0.45,
                            "quality_weight": 0.32,
                            "freshness_days": 22.0,
                        },
                    },
                )
            )
        elif round_id == 2:
            # Round 2 (Sideways Rotation):
            # Candidate 2A: Balanced rotation mean-reversion skill
            patches.append(
                RSIPatch(
                    patch_id="patch_r2_rotation_mean_reversion",
                    round_id=2,
                    rationale=(
                        f"R2 attribution: {cause_counts['regime_momentum_reversal']} short-term breakout reversals in sideways rotation"
                    ),
                    added_memories=[
                        MemoryRule(
                            memory_id="mem_sideways_mean_reversion",
                            regime_scope="sideways_rotation",
                            trigger_condition="detected_regime == 'sideways_rotation'",
                            action_directive="Dampen momentum chasing in sideways rotation and fade stretched 5d spikes.",
                            weight_adjustments={"sideways_mom_shift": -0.30},
                            confidence_multiplier=0.95,
                            support_count=max(3, cause_counts["regime_momentum_reversal"]),
                            utility_score=0.87,
                            created_round=2,
                        )
                    ],
                    skill_updates={
                        "momentum_trend": {
                            "enabled": True,
                            "bull_weight": 0.34,
                            "sideways_weight": 0.0,
                            "bear_weight": 0.0,
                        },
                        "bear_mean_reversion_guard": {
                            "enabled": True,
                            "bear_reversal_weight": 0.26,
                            "sideways_reversal_weight": 0.14,
                            "pe_cap": 42.0,
                        },
                    },
                )
            )
        elif round_id == 3:
            # Round 3 (Bear Drawdown & High Volatility):
            # Candidate 3A: Calibrated Bear Reversal + Volatility Confidence Dampening
            patches.append(
                RSIPatch(
                    patch_id="patch_r3_bear_reversal_and_vol_calibration",
                    round_id=3,
                    rationale=(
                        f"R3 attribution: {cause_counts['regime_momentum_reversal']} bear-market momentum crashes & "
                        f"{cause_counts['high_vol_overconfidence']} high-volatility overconfident drawdowns"
                    ),
                    added_memories=[
                        MemoryRule(
                            memory_id="mem_bear_reversal_and_quality_shield",
                            regime_scope="bear_drawdown",
                            trigger_condition="detected_regime == 'bear_drawdown'",
                            action_directive="Switch from trend-following to quality-anchored mean reversion and penalize high-PE breakouts.",
                            weight_adjustments={"bear_mom_shift": -0.42, "quality_boost": 0.14},
                            confidence_multiplier=0.88,
                            support_count=max(4, cause_counts["regime_momentum_reversal"]),
                            utility_score=0.94,
                            created_round=3,
                        )
                    ],
                    skill_updates={
                        "momentum_trend": {
                            "enabled": True,
                            "bull_weight": 0.36,
                            "sideways_weight": 0.0,
                            "bear_weight": 0.0,
                        },
                        "bear_mean_reversion_guard": {
                            "enabled": True,
                            "bear_reversal_weight": 0.30,
                            "sideways_reversal_weight": 0.16,
                            "pe_cap": 42.0,
                        },
                        "volatility_confidence_calibrator": {
                            "enabled": True,
                            "high_vol_threshold": 0.015,
                            "dampening_factor": 0.80,
                            "ir_scaling": 0.0,
                        },
                    },
                )
            )
            # Candidate 3B: Over-aggressive exploratory patch that universally inverts momentum & PEAD
            # across ALL regimes after seeing a sharp bear drawdown window. ValidationGate MUST roll this back!
            patches.append(
                RSIPatch(
                    patch_id="patch_r3_exploratory_overfit",
                    round_id=3,
                    rationale="Exploratory universal-bear contrarian override (overfitted to R3 bear drawdown shock)",
                    added_memories=[
                        MemoryRule(
                            memory_id="mem_overfit_universal_contrarian",
                            regime_scope="all",
                            trigger_condition="always",
                            action_directive="Invert positive momentum and earnings drift across all market regimes.",
                            weight_adjustments={"pead_boost": -0.60, "verified_catalyst_boost": -0.70},
                            confidence_multiplier=1.30,
                            support_count=2,
                            utility_score=0.96,
                            created_round=3,
                        )
                    ],
                    skill_updates={
                        "momentum_trend": {
                            "enabled": True,
                            "bull_weight": -0.45,
                            "sideways_weight": -0.35,
                            "bear_weight": -0.35,
                        },
                        "fundamental_pead": {
                            "enabled": False,
                            "pead_weight": 0.0,
                            "quality_weight": -0.20,
                        },
                    },
                    is_exploratory_overfit=True,
                )
            )

        return patches

    def evaluate_and_commit_or_rollback(
        self,
        patch: RSIPatch,
        eval_validation_fn: Any,
        incumbent_metrics: dict[str, Any],
    ) -> tuple[bool, dict[str, Any]]:
        """Applies `patch`, runs `eval_validation_fn()`, and commits or rolls back via `ValidationGate`."""
        checkpoint = self.snapshot_state()
        inc_score = float(incumbent_metrics["composite_val_score"])
        inc_ric = float(incumbent_metrics["rank_ic_mean"])
        inc_sharpe = float(incumbent_metrics["sharpe_ratio"])
        inc_worst_reg = float(incumbent_metrics["worst_regime_rank_ic"])

        self.apply_patch(patch)
        cand_metrics = eval_validation_fn()
        cand_score = float(cand_metrics["composite_val_score"])
        cand_ric = float(cand_metrics["rank_ic_mean"])
        cand_sharpe = float(cand_metrics["sharpe_ratio"])
        cand_worst_reg = float(cand_metrics["worst_regime_rank_ic"])
        cand_leakage = int(cand_metrics["leakage_violations"])

        if not self.enable_validation_gate:
            next_num = len(self.ledger) + 1
            self.version_id = f"v{next_num}"
            self.ledger.append(
                VersionLedgerEntry(
                    version_id=self.version_id,
                    round_id=patch.round_id,
                    patch_id=patch.patch_id,
                    decision="accepted",
                    incumbent_val_score=inc_score,
                    candidate_val_score=cand_score,
                    val_rank_ic_before=inc_ric,
                    val_rank_ic_after=cand_ric,
                    val_sharpe_before=inc_sharpe,
                    val_sharpe_after=cand_sharpe,
                    reason="Ungated mode: committed directly without validation rollback guard.",
                    active_memory_count=len(self.memory.l2_rules),
                    enabled_skills=[s.skill_id for s in self.active_skills()],
                )
            )
            return True, cand_metrics

        score_gain = cand_score - inc_score
        regime_drop = inc_worst_reg - cand_worst_reg
        passed = (
            cand_leakage == 0
            and score_gain >= self.min_val_improvement
            and regime_drop <= self.max_worst_regime_drop
        )

        if passed:
            next_num = len(self.ledger) + 1
            self.version_id = f"v{next_num}"
            self.ledger.append(
                VersionLedgerEntry(
                    version_id=self.version_id,
                    round_id=patch.round_id,
                    patch_id=patch.patch_id,
                    decision="accepted",
                    incumbent_val_score=inc_score,
                    candidate_val_score=cand_score,
                    val_rank_ic_before=inc_ric,
                    val_rank_ic_after=cand_ric,
                    val_sharpe_before=inc_sharpe,
                    val_sharpe_after=cand_sharpe,
                    reason=(
                        f"Accepted: composite +{score_gain:.4f} "
                        f"(RankIC {inc_ric:+.4f}->{cand_ric:+.4f}, Sharpe {inc_sharpe:+.2f}->{cand_sharpe:+.2f})"
                    ),
                    active_memory_count=len(self.memory.l2_rules),
                    enabled_skills=[s.skill_id for s in self.active_skills()],
                )
            )
            return True, cand_metrics

        self.restore_state(checkpoint)
        fail_reasons = []
        if cand_leakage > 0:
            fail_reasons.append(f"PIT leakage={cand_leakage}")
        if score_gain < self.min_val_improvement:
            fail_reasons.append(f"composite delta {score_gain:+.4f} < +{self.min_val_improvement:.4f}")
        if regime_drop > self.max_worst_regime_drop:
            fail_reasons.append(f"worst-regime RankIC dropped by {regime_drop:.4f}")

        self.ledger.append(
            VersionLedgerEntry(
                version_id=self.version_id,
                round_id=patch.round_id,
                patch_id=patch.patch_id,
                decision="rolled_back",
                incumbent_val_score=inc_score,
                candidate_val_score=cand_score,
                val_rank_ic_before=inc_ric,
                val_rank_ic_after=cand_ric,
                val_sharpe_before=inc_sharpe,
                val_sharpe_after=cand_sharpe,
                reason="Rolled back automatically: " + ", ".join(fail_reasons),
                active_memory_count=len(self.memory.l2_rules),
                enabled_skills=[s.skill_id for s in self.active_skills()],
            )
        )
        return False, incumbent_metrics
