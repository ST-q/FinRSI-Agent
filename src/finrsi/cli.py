"""CLI Entrypoint for FinRSI-Agent reproducible ablation benchmark, real A-share AkShare run, and PIT audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finrsi.ablation import ABLATION_CONFIGS, run_ablation_suite, run_single_variant
from finrsi.multi_strategy import run_multi_strategy_arena
from finrsi.pit_data import build_canonical_openworld_dataset
from finrsi.real_market import build_real_ashare_pit_store, run_real_ashare_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="finrsi",
        description="FinRSI-Agent: Point-in-Time Stock Research Agent & Validation-Gated RSI Harness",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run-ablation", help="Run 3-round RSI evolution and 5-way ablation benchmark")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--output-dir", type=str, default="artifacts")

    p_real = sub.add_parser("run-akshare", help="Run PIT RSI benchmark on live A-share history via AkShare")
    p_real.add_argument("--start-date", type=str, default="20240101")
    p_real.add_argument("--end-date", type=str, default="20261225")
    p_real.add_argument("--output-dir", type=str, default="artifacts")

    p_arena = sub.add_parser("run-arena", help="Run 10-strategy concurrent RSI optimization arena")
    p_arena.add_argument("--mode", choices=["canonical", "akshare"], default="canonical")
    p_arena.add_argument("--seed", type=int, default=42)
    p_arena.add_argument("--output-dir", type=str, default="artifacts")

    p_qwen = sub.add_parser("run-qwen-eval", help="Benchmark multiple live Qwen models via ModelScope API-Inference")
    p_qwen.add_argument(
        "--models",
        type=str,
        default="Qwen/Qwen3.8-Flash-Next,Qwen/Qwen3.5-27B,Qwen/Qwen4-35B-A3B",
    )
    p_qwen.add_argument("--max-tasks", type=int, default=48)
    p_qwen.add_argument("--output-dir", type=str, default="artifacts")

    p_audit = sub.add_parser("audit-pit", help="Verify strict Point-in-Time zero-leakage guarantees")
    p_audit.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "run-ablation":
        out = run_ablation_suite(seed=args.seed, output_dir=Path(args.output_dir))
        print(out["markdown"])
        print(f"[FinRSI] Saved reproducible artifacts to: {Path(args.output_dir).resolve()}")
    elif args.command == "run-akshare":
        out = run_real_ashare_experiment(
            start_date=args.start_date,
            end_date=args.end_date,
            output_dir=Path(args.output_dir),
        )
        print(out["markdown"])
    elif args.command == "run-arena":
        out_dir = Path(args.output_dir)
        if args.mode == "akshare":
            store = build_real_ashare_pit_store()
            label = "Real A-Share 5-Sector 28-Stock Multi-Modal PIT (2024-2026)"
            prefix = "real_ashare_28_arena"
        else:
            store = build_canonical_openworld_dataset(seed=args.seed)
            label = f"Canonical 4-Sector 24-Stock Multi-Regime PIT (Seed={args.seed})"
            prefix = "canonical_24_arena"
        bases = []
        for name, cfg in ABLATION_CONFIGS:
            store.audit_log.entries.clear()
            bases.append(run_single_variant(name=name, cfg=cfg, store=store))
        arena = run_multi_strategy_arena(
            store=store,
            benchmark_label=label,
            baseline_results=bases,
            output_json=out_dir / f"{prefix}.json",
            output_md=out_dir / f"{prefix}.md",
        )
        print(arena["markdown"])
    elif args.command == "run-qwen-eval":
        from finrsi.evaluator import evaluate_predictions
        from finrsi.expert_agent import StockExpertAgent
        from finrsi.llm_client import OpenAICompatibleLLMClient
        from finrsi.rsi_harness import ControlledRSIHarness

        store = build_canonical_openworld_dataset(seed=42)
        ho_tasks = store.tasks_by_split("held_out")[: args.max_tasks]
        rows = []
        for m_id in [m.strip() for m in args.models.split(",") if m.strip()]:
            client = OpenAICompatibleLLMClient(model=m_id)
            if not client.is_configured:
                raise RuntimeError("Set MODELSCOPE_API_KEY (after binding Aliyun on ModelScope) before running run-qwen-eval.")
            harness = ControlledRSIHarness()
            harness.freeze()
            agent = StockExpertAgent(harness=harness, llm_client=client, use_live_llm=True)
            preds = [agent.predict(t, store) for t in ho_tasks]
            metrics = evaluate_predictions(preds, ho_tasks, store)
            rows.append({"variant": f"Live-{m_id}", "final_version": "v_live", "is_frozen_on_held_out": True, "held_out_metrics": metrics})
        out_p = Path(args.output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "qwen_multi_model_rsi.json").write_text(json.dumps({"results": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    elif args.command == "audit-pit":
        store = build_canonical_openworld_dataset(seed=args.seed)
        sample_tasks = store.tasks_by_split("held_out")[:10]
        for t in sample_tasks:
            store.get_bars(t.symbol, as_of=t.decision_timestamp)
            store.get_filings(t.symbol, as_of=t.decision_timestamp)
            store.get_events(t.symbol, as_of=t.decision_timestamp)
        summary = store.audit_log.assert_zero_leakage()
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
