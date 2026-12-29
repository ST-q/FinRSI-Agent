"""Strict Pydantic v2 data schemas for Point-in-Time (PIT) financial evaluation and RSI."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


RegimeType = Literal["bull_growth", "bear_drawdown", "sideways_rotation"]
SectorType = Literal[
    "tech_semiconductor",
    "new_energy",
    "biopharma",
    "consumer_staples",
    "ai_compute_manufacturing",
]


class MarketBar(BaseModel):
    record_id: str
    symbol: str
    sector: SectorType
    trade_date: str
    published_at: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    turnover_rate: float
    market_return: float
    forward_5d_excess_return: float | None = Field(
        default=None,
        description="Ground-truth target stored separately in label table; stripped from PIT snapshots.",
    )


class FinancialFiling(BaseModel):
    record_id: str
    symbol: str
    report_period: str = Field(description="Accounting period end, e.g. 2026Q1 (NOT disclosure time).")
    published_at: datetime = Field(description="Exact public disclosure timestamp used for PIT gating.")
    roe: float
    revenue_yoy: float
    net_profit_yoy: float
    gross_margin: float
    debt_to_asset: float
    pe_ttm: float


class NewsEvent(BaseModel):
    record_id: str
    symbol: str
    sector: SectorType
    published_at: datetime
    headline: str
    event_type: Literal[
        "earnings_catalyst",
        "policy_tailwind",
        "supply_chain_risk",
        "unverified_hype",
        "post_market_recap",
    ]
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    source_reliability: float = Field(ge=0.0, le=1.0)
    is_post_market_recap: bool = False


class PITTaskSample(BaseModel):
    task_id: str
    symbol: str
    sector: SectorType
    trade_date: str
    decision_timestamp: datetime
    horizon_days: int = 5
    split: Literal["evolution", "validation", "held_out"]
    evolution_round: int = 0
    regime_tag: RegimeType


class EvidenceCitation(BaseModel):
    source_type: Literal["market_bar", "financial_filing", "news_event"]
    record_id: str
    published_at: datetime
    metric_name: str
    cited_value: float


class ExpertPrediction(BaseModel):
    task_id: str
    symbol: str
    trade_date: str
    decision_timestamp: datetime
    direction: Literal[-1, 0, 1]
    expected_excess_return: float
    confidence: float = Field(ge=0.0, le=1.0)
    detected_regime: RegimeType
    bull_thesis: str
    bear_thesis: str
    synthesis_rationale: str
    citations: list[EvidenceCitation] = Field(default_factory=list)
    active_memory_ids: list[str] = Field(default_factory=list)
    active_skill_ids: list[str] = Field(default_factory=list)
    token_usage: int = 0
    latency_ms: float = 0.0


class AttributionRecord(BaseModel):
    task_id: str
    symbol: str
    trade_date: str
    regime_tag: RegimeType
    predicted_direction: Literal[-1, 0, 1]
    predicted_return: float
    confidence: float
    realized_excess_return: float
    directional_hit: bool
    root_cause: Literal[
        "calibrated_hit",
        "regime_momentum_reversal",
        "unverified_hype_trap",
        "pead_underweight",
        "high_vol_overconfidence",
        "supply_risk_underreaction",
    ]
    lesson_summary: str


class MemoryRule(BaseModel):
    memory_id: str
    regime_scope: RegimeType | Literal["all"]
    trigger_condition: str
    action_directive: str
    weight_adjustments: dict[str, float] = Field(default_factory=dict)
    confidence_multiplier: float = 1.0
    support_count: int = 1
    utility_score: float = 0.5
    created_round: int = 0


class SkillSpec(BaseModel):
    skill_id: str
    name: str
    description: str
    enabled: bool = True
    params: dict[str, float] = Field(default_factory=dict)
    version: int = 1


class RSIPatch(BaseModel):
    patch_id: str
    round_id: int
    rationale: str
    added_memories: list[MemoryRule] = Field(default_factory=list)
    pruned_memory_ids: list[str] = Field(default_factory=list)
    skill_updates: dict[str, dict[str, float | bool]] = Field(default_factory=dict)
    is_exploratory_overfit: bool = False


class VersionLedgerEntry(BaseModel):
    version_id: str
    round_id: int
    patch_id: str
    decision: Literal["init", "accepted", "rolled_back"]
    incumbent_val_score: float
    candidate_val_score: float
    val_rank_ic_before: float
    val_rank_ic_after: float
    val_sharpe_before: float
    val_sharpe_after: float
    reason: str
    active_memory_count: int
    enabled_skills: list[str]
