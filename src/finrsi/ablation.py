"""3-Round Controlled RSI Evolution Runner and 5-Way Ablation Benchmark Suite."""

from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
from typing import Any

from finrsi.evaluator import evaluate_predictions
from finrsi.expert_agent import StockExpertAgent
from finrsi.pit_data import PITSnapshotStore, build_canonical_openworld_dataset
from finrsi.rsi_harness import ControlledRSIHarness


ABLATION_CONFIGS: list[tuple[str, dict[str, Any]]] = [
    (
        "Static-Baseline",
        {
            "run_rsi_rounds": False,
            "allow_memory_evolution": False,
            "allow_skill_evolution": False,
            "enable_validation_gate": True,
            "single_turn_reflection_only": False,
        },
    ),
    (
        "Single-Turn-Reflection",
        {
            "run_rsi_rounds": False,
            "allow_memory_evolution": False,
            "allow_skill_evolution": False,
            "enable_validation_gate": True,
            "single_turn_reflection_only": True,
        },
    ),
    (
        "RSI-Memory-Only",
        {
            "run_rsi_rounds": True,
            "allow_memory_evolution": True,
            "allow_skill_evolution": False,
            "enable_validation_gate": True,
            "single_turn_reflection_only": False,
        },
    ),
    (
        "RSI-Ungated-NoRollback",
        {
            "run_rsi_rounds": True,
            "allow_memory_evolution": True,
            "allow_skill_evolution": True,
            "enable_validation_gate": False,
            "single_turn_reflection_only": False,
        },
    ),
    (
        "FinRSI-Full-Gated",
        {
            "run_rsi_rounds": True,
            "allow_memory_evolution": True,
            "allow_skill_evolution": True,
            "enable_validation_gate": True,
            "single_turn_reflection_only": False,
        },
    ),
]


def run_single_variant(
    name: str,
    cfg: dict[str, Any],
    store: PITSnapshotStore,
) -> dict[str, Any]:
    harness = ControlledRSIHarness(
        allow_memory_evolution=bool(cfg["allow_memory_evolution"]),
        allow_skill_evolution=bool(cfg["allow_skill_evolution"]),
        enable_validation_gate=bool(cfg["enable_validation_gate"]),
        single_turn_reflection_only=bool(cfg["single_turn_reflection_only"]),
    )
    agent = StockExpertAgent(harness=harness)

    val_tasks = store.tasks_by_split("validation")
    held_out_tasks = store.tasks_by_split("held_out")

    def _eval_validation() -> dict[str, Any]:
        preds = [agent.predict(t, store) for t in val_tasks]
        return evaluate_predictions(preds, val_tasks, store)

    val_metrics = _eval_validation()
    round_history: list[dict[str, Any]] = []

    if cfg["run_rsi_rounds"]:
        # Validation tasks realize before Held-Out starts; evolution clock advances causally per round
        for round_id in (1, 2, 3):
            evo_tasks = store.tasks_by_split("evolution", evolution_round=round_id)
            evo_preds = [agent.predict(t, store) for t in evo_tasks]

            # Evolution clock set to 8 calendar days after last task in round (>= 5 trading days)
            max_decision_ts = max(t.decision_timestamp for t in evo_tasks)
            evo_clock = max_decision_ts + timedelta(days=10)

            attributions = [
                agent.attribute_outcome(p, t, store, evolution_clock=evo_clock)
                for p, t in zip(evo_preds, evo_tasks)
            ]
            candidate_patches = harness.propose_patches_from_attributions(
                round_id=round_id, attributions=attributions
            )

            for patch in candidate_patches:
                accepted, val_metrics = harness.evaluate_and_commit_or_rollback(
                    patch=patch,
                    eval_validation_fn=_eval_validation,
                    incumbent_metrics=val_metrics,
                )
                round_history.append(
                    {
                        "round_id": round_id,
                        "patch_id": patch.patch_id,
                        "accepted": accepted,
                        "val_rank_ic": val_metrics["rank_ic_mean"],
                        "val_sharpe": val_metrics["sharpe_ratio"],
                        "val_composite": val_metrics["composite_val_score"],
                    }
                )

    # Strictly freeze harness BEFORE evaluating on Held-Out Test Window!
    harness.freeze()
    held_out_preds = [agent.predict(t, store) for t in held_out_tasks]
    held_out_metrics = evaluate_predictions(held_out_preds, held_out_tasks, store)
    pit_audit = store.audit_log.assert_zero_leakage()

    return {
        "variant": name,
        "final_version": harness.version_id,
        "is_frozen_on_held_out": harness.is_frozen,
        "active_memories": [m.model_dump() for m in harness.memory.l2_rules.values()],
        "enabled_skills": [s.skill_id for s in harness.active_skills()],
        "validation_metrics": val_metrics,
        "held_out_metrics": held_out_metrics,
        "round_history": round_history,
        "ledger": [e.model_dump() for e in harness.ledger],
        "pit_audit": pit_audit,
    }


def format_markdown_report(results: list[dict[str, Any]], seed: int) -> str:
    lines = [
        f"# FinRSI-Agent 3-Round Controlled RSI Ablation Report (Seed={seed})",
        "",
        "## 1. Held-Out Test Window Comparison (Frozen Harness, Zero Lookahead)",
        "",
        "| Variant | Dir Acc | IC | RankIC | RankIC IR | Sharpe | Ann. Ret | Max DD | Process Score | Avg Tokens | PIT Leakage |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        m = r["held_out_metrics"]
        lines.append(
            f"| **{r['variant']}** | {m['directional_accuracy']:.2%} | {m['ic_mean']:+.4f} | "
            f"**{m['rank_ic_mean']:+.4f}** | {m['rank_ic_ir']:+.2f} | **{m['sharpe_ratio']:+.2f}** | "
            f"{m['annualized_return']:+.2%} | {m['max_drawdown']:.2%} | {m['process_verification_score']:.4f} | "
            f"{m['avg_tokens_per_task']:.0f} | `{m['leakage_violations']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Cross-Regime Generalization Breakdown (Held-Out RankIC / Dir Acc)",
            "",
            "| Variant | `bull_growth` | `bear_drawdown` | `sideways_rotation` |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for r in results:
        rb = r["held_out_metrics"]["regime_breakdown"]
        b = rb.get("bull_growth", {"rank_ic": 0.0, "directional_accuracy": 0.0})
        d = rb.get("bear_drawdown", {"rank_ic": 0.0, "directional_accuracy": 0.0})
        s = rb.get("sideways_rotation", {"rank_ic": 0.0, "directional_accuracy": 0.0})
        lines.append(
            f"| **{r['variant']}** | {b['rank_ic']:+.4f} ({b['directional_accuracy']:.1%}) | "
            f"{d['rank_ic']:+.4f} ({d['directional_accuracy']:.1%}) | "
            f"{s['rank_ic']:+.4f} ({s['directional_accuracy']:.1%}) |"
        )

    full_gated = next((r for r in results if r["variant"] == "FinRSI-Full-Gated"), None)
    if full_gated:
        lines.extend(
            [
                "",
                "## 3. Validation-Gated RSI Version Ledger (`FinRSI-Full-Gated`)",
                "",
                "| Round | Patch ID | Gate Decision | Val RankIC (Before -> After) | Val Sharpe (Before -> After) | Audit Reason |",
                "| :---: | :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for entry in full_gated["ledger"]:
            lines.append(
                f"| R{entry['round_id']} | `{entry['patch_id']}` | **{entry['decision'].upper()}** | "
                f"{entry['val_rank_ic_before']:+.4f} -> {entry['val_rank_ic_after']:+.4f} | "
                f"{entry['val_sharpe_before']:+.2f} -> {entry['val_sharpe_after']:+.2f} | {entry['reason']} |"
            )

    return "\n".join(lines) + "\n"


def run_ablation_suite(seed: int = 42, output_dir: str | Path | None = None) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for name, cfg in ABLATION_CONFIGS:
        # Fresh PITSnapshotStore per variant so audit counters are cleanly isolated
        store = build_canonical_openworld_dataset(seed=seed)
        res = run_single_variant(name=name, cfg=cfg, store=store)
        results.append(res)

    md_report = format_markdown_report(results, seed=seed)
    payload = {
        "seed": seed,
        "sector_count": 4,
        "symbol_count": 24,
        "results": results,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "ablation_results.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_path / "ablation_report.md").write_text(md_report, encoding="utf-8")

    return {"payload": payload, "markdown": md_report}
