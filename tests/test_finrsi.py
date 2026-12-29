"""Unit and integration test suite for FinRSI-Agent PIT anti-lookahead, process scoring, and RSI rollback."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from finrsi.ablation import run_ablation_suite
from finrsi.evaluator import _safe_corr, verify_prediction_process
from finrsi.expert_agent import StockExpertAgent
from finrsi.pit_data import LookaheadViolationError, build_canonical_openworld_dataset
from finrsi.rsi_harness import ControlledRSIHarness, FrozenHarnessError
from finrsi.schemas import EvidenceCitation, RSIPatch


def test_pit_blocks_future_records_and_post_market_recaps() -> None:
    store = build_canonical_openworld_dataset(seed=42)
    task = store.tasks_by_split("evolution", evolution_round=1)[0]

    # 1. All returned bars, filings, and events must have published_at <= decision_timestamp
    bars = store.get_bars(task.symbol, as_of=task.decision_timestamp)
    filings = store.get_filings(task.symbol, as_of=task.decision_timestamp)
    events = store.get_events(task.symbol, as_of=task.decision_timestamp)

    assert bars and all(b.published_at <= task.decision_timestamp for b in bars)
    assert all(b.forward_5d_excess_return is None for b in bars)
    assert all(f.published_at <= task.decision_timestamp for f in filings)
    assert all(
        e.published_at <= task.decision_timestamp and not e.is_post_market_recap
        for e in events
    )

    # 2. Accessing realized forward return BEFORE horizon realization must raise LookaheadViolationError
    with pytest.raises(LookaheadViolationError):
        store.get_realized_return_for_attribution(
            task.task_id,
            evolution_clock=task.decision_timestamp + timedelta(days=1),
        )

    # 3. Fetching a future bar via fetch_record_strict must raise LookaheadViolationError
    future_task = store.tasks_by_split("held_out")[-1]
    future_bar_id = f"bar_{future_task.symbol}_{future_task.trade_date}"
    with pytest.raises(LookaheadViolationError):
        store.fetch_record_strict(future_bar_id, as_of=task.decision_timestamp)


def test_process_verifier_catches_tampered_citation_and_future_leakage() -> None:
    store = build_canonical_openworld_dataset(seed=42)
    harness = ControlledRSIHarness()
    agent = StockExpertAgent(harness=harness)
    task = store.tasks_by_split("validation")[0]

    pred = agent.predict(task, store)
    clean_check = verify_prediction_process(pred, task, store)
    assert clean_check["leakage_count"] == 0
    assert clean_check["citation_accuracy"] == 1.0
    assert clean_check["process_score"] >= 0.85

    # Tamper citation timestamp into the future -> process_score drops immediately to 0.0
    leaked_cit = EvidenceCitation(
        source_type="market_bar",
        record_id=pred.citations[0].record_id,
        published_at=task.decision_timestamp + timedelta(hours=3),
        metric_name="close",
        cited_value=pred.citations[0].cited_value,
    )
    leaked_pred = pred.model_copy(update={"citations": [leaked_cit]})
    leaked_check = verify_prediction_process(leaked_pred, task, store)
    assert leaked_check["leakage_count"] == 1
    assert leaked_check["process_score"] == 0.0


def test_safe_corr_handles_constant_and_large_arrays() -> None:
    # Guards against constant-array NaN and large integer overflow issues
    const_x = np.ones(16, dtype=np.int64) * (2**31 - 1)
    y = np.arange(16, dtype=np.float64)
    assert _safe_corr(const_x, y, method="spearman") == 0.0
    assert _safe_corr(const_x, y, method="pearson") == 0.0


def test_frozen_harness_rejects_mutations() -> None:
    harness = ControlledRSIHarness()
    harness.freeze()
    with pytest.raises(FrozenHarnessError):
        harness.apply_patch(RSIPatch(patch_id="illegal", round_id=99, rationale="illegal mutation"))


def test_three_round_ablation_and_validation_rollback() -> None:
    suite = run_ablation_suite(seed=42)
    by_name = {r["variant"]: r for r in suite["payload"]["results"]}

    static_m = by_name["Static-Baseline"]["held_out_metrics"]
    refl_m = by_name["Single-Turn-Reflection"]["held_out_metrics"]
    mem_m = by_name["RSI-Memory-Only"]["held_out_metrics"]
    ungated_m = by_name["RSI-Ungated-NoRollback"]["held_out_metrics"]
    gated = by_name["FinRSI-Full-Gated"]
    gated_m = gated["held_out_metrics"]

    # Zero PIT leakage across every variant
    for r in suite["payload"]["results"]:
        assert r["held_out_metrics"]["leakage_violations"] == 0
        assert r["pit_audit"]["verified_leakage_count"] == 0

    # Validation Gate must have rolled back the Round-3 exploratory overfit patch!
    decisions = {e["patch_id"]: e["decision"] for e in gated["ledger"]}
    assert decisions.get("patch_r3_exploratory_overfit") == "rolled_back"
    assert any(d == "accepted" for d in decisions.values())

    # Full validation-gated RSI must outperform static baseline, single-turn reflection, memory-only, and ungated RSI
    assert mem_m["rank_ic_mean"] > static_m["rank_ic_mean"] + 0.05
    assert gated_m["rank_ic_mean"] > static_m["rank_ic_mean"] + 0.15
    assert gated_m["rank_ic_mean"] > refl_m["rank_ic_mean"] + 0.15
    assert gated_m["rank_ic_mean"] > mem_m["rank_ic_mean"]
    assert gated_m["rank_ic_mean"] > ungated_m["rank_ic_mean"] + 0.03
    assert gated_m["sharpe_ratio"] > static_m["sharpe_ratio"]
    assert gated_m["sharpe_ratio"] > ungated_m["sharpe_ratio"]


def test_data_driven_multi_strategy_arena_zero_leakage() -> None:
    from finrsi.multi_strategy import DataDrivenRSIStrategyRunner

    store = build_canonical_openworld_dataset(seed=42)
    runner = DataDrivenRSIStrategyRunner(strategy_mode="Pooled-Ridge-RiskParity-RSI", enable_validation_gate=True)
    res = runner.run(store)

    assert res["is_frozen_on_held_out"] is True
    assert res["held_out_metrics"]["leakage_violations"] == 0
    assert res["pit_audit"]["verified_leakage_count"] == 0
    assert res["held_out_metrics"]["rank_ic_mean"] > 0.22
    assert res["held_out_metrics"]["sharpe_ratio"] > 4.0
    # Verify new Qlib / institutional multi-factor evaluation dimensions
    hm = res["held_out_metrics"]
    assert hm["quantile_monotonicity"] >= 0.80
    assert hm["q5_q1_spread_ann"] > 0.50
    assert hm["long_only_excess_ann_ret"] > 0.20
    assert hm["long_only_ir"] > 2.0
    assert hm["nw_t_stat_rank_ic"] > 3.0
    assert abs(hm["sector_neutral_rank_ic"]) > 0.15
    assert 0.5 < hm["probabilistic_sharpe_ratio"] <= 1.0


def test_qlib_rdagent_and_finrsi_hybrid_baselines_zero_leakage() -> None:
    from finrsi.quant_baselines import QuantMLAndAgentBaselineRunner

    store = build_canonical_openworld_dataset(seed=42)
    for method in (
        "Qlib-DoubleEnsemble",
        "RDAgent-CoSTEER-Loop",
        "FinRSI-Monotonic-GBDT",
        "FinRSI-x-RDAgent-Hybrid",
    ):
        store.audit_log.entries.clear()
        runner = QuantMLAndAgentBaselineRunner(method_name=method, seed=42)
        res = runner.run(store)
        hm = res["held_out_metrics"]
        assert res["is_frozen_on_held_out"] is True
        assert hm["leakage_violations"] == 0
        assert res["pit_audit"]["verified_leakage_count"] == 0
        assert hm["process_verification_score"] == 1.0
        assert hm["rank_ic_mean"] > 0.12
        assert hm["nw_t_stat_rank_ic"] > 2.5
        assert hm["quantile_monotonicity"] >= 0.80


def test_safe_symbolic_ast_compiler_blocks_unsafe_code_and_compiles_valid_exprs() -> None:
    from finrsi.online_evolution import SafeSymbolicASTCompiler

    fn = SafeSymbolicASTCompiler.compile_expr("add(mul(0.6, roe_moat), mul(rev_5d, sigmoid(turn_fade)))")
    dummy_x = np.random.default_rng(7).normal(size=(12, 16))
    out = fn(dummy_x)
    assert out.shape == (12,)
    assert np.all(np.isfinite(out))
    assert np.std(out) > 0.5

    for malicious in (
        "__import__('os').system('echo pwn')",
        "roe_moat.__class__",
        "unknown_future_var + 1.0",
        "eval('roe_moat')",
    ):
        with pytest.raises(ValueError):
            SafeSymbolicASTCompiler.compile_expr(malicious)


def test_finevo_continual_online_market_adaptive_vs_aqua_frozen_zero_leakage() -> None:
    from finrsi.online_evolution import AQuASealedDSLFrozenRunner, FinEvoMarketAdaptiveAgent

    store = build_canonical_openworld_dataset(seed=42)
    aqua_res = AQuASealedDSLFrozenRunner().run(store)
    assert aqua_res["is_frozen_on_held_out"] is True
    assert aqua_res["held_out_metrics"]["leakage_violations"] == 0
    assert aqua_res["pit_audit"]["verified_leakage_count"] == 0

    store.audit_log.entries.clear()
    finevo_res = FinEvoMarketAdaptiveAgent(variant_name="FinEvo-BehaviorAdaptive-Online", use_live_llm=False).run(store)
    assert finevo_res["is_frozen_on_held_out"] is False
    assert finevo_res["held_out_metrics"]["leakage_violations"] == 0
    assert finevo_res["pit_audit"]["verified_leakage_count"] == 0
    assert finevo_res["pit_audit"]["blocked_attempts"] == 0
    assert finevo_res["held_out_metrics"]["process_verification_score"] == 1.0
    assert len(finevo_res["online_evolution_trace"]) >= 10
    assert finevo_res["held_out_metrics"]["rank_ic_mean"] > 0.15


def test_multiscale_18_factor_tensor_and_online_multigame_zero_leakage() -> None:
    import pandas as pd
    from finrsi.multiscale_evolution import (
        SafeMultiScaleASTCompiler,
        prepare_universe_tensor,
        run_pool_horizon_experiment,
    )

    # Build a synthetic 15-year (2012-2026) HFQ panel for 24 stocks and verify causal multi-horizon execution
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2011-09-01", "2026-12-25")]
    t_len, n_s = len(dates), 24
    rng = np.random.default_rng(123)
    mkt_r = rng.normal(0.0002, 0.011, size=t_len)
    bench_c = 3000.0 * np.cumprod(1.0 + mkt_r)

    rets = mkt_r[:, None] + rng.normal(0.0, 0.018, size=(t_len, n_s))
    closes = 20.0 * np.cumprod(1.0 + rets, axis=0)
    opens = closes * (1.0 + rng.normal(0.0, 0.004, size=(t_len, n_s)))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.0, 0.006, size=(t_len, n_s))))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.0, 0.006, size=(t_len, n_s))))
    vols = rng.uniform(1e4, 2e5, size=(t_len, n_s))
    turns = rng.uniform(0.4, 6.0, size=(t_len, n_s))

    mock_npz = {
        "calendar": np.array(dates),
        "TESTPOOL_open": opens,
        "TESTPOOL_high": highs,
        "TESTPOOL_low": lows,
        "TESTPOOL_close": closes,
        "TESTPOOL_vol": vols,
        "TESTPOOL_turn": turns,
        "TESTPOOL_bench_close": bench_c,
    }
    ut = prepare_universe_tensor(mock_npz, "TESTPOOL")
    assert ut.features_18.shape == (t_len, n_s, 18)

    ast_fn = SafeMultiScaleASTCompiler.compile_expr("add(mul(0.5, t1_game), mul(rev_5d, sigmoid(turn_cool)))")
    assert ast_fn(ut.features_18[200]).shape == (n_s,)

    cell = run_pool_horizon_experiment(ut, horizon_days=5, horizon_tag="MF_5D", cost_bps=10.0, llm_client=None)
    assert len(cell["results"]) == 7
    for r in cell["results"]:
        assert r["oos_metrics"]["leakage_violations"] == 0
        assert set(r["oos_metrics"]["yearly_2022_2026"].keys()) == {"2022", "2023", "2024", "2025", "2026"}

