"""Runs the Full Offline-Frozen (AQuA / Qlib / RD-Agent) vs Continual Online Market-Behavior-Adaptive (FinEvo + Live Qwen) Arena.

Fast incremental mode: reuses existing frozen baselines if already computed, or recomputes all methods cleanly,
and executes live ModelScope API-Inference online self-evolution (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finrsi.ablation import ABLATION_CONFIGS, run_single_variant  # noqa: E402
from finrsi.llm_client import OpenAICompatibleLLMClient  # noqa: E402
from finrsi.multi_strategy import run_multi_strategy_arena  # noqa: E402
from finrsi.online_evolution import AQuASealedDSLFrozenRunner, FinEvoMarketAdaptiveAgent  # noqa: E402
from finrsi.pit_data import build_canonical_openworld_dataset  # noqa: E402
from finrsi.quant_baselines import METHOD_FAMILY_MAP  # noqa: E402
from finrsi.real_market import build_real_ashare_pit_store  # noqa: E402


def _load_api_key(token_file: str | None) -> str:
    if token_file and Path(token_file).exists():
        obj = json.loads(Path(token_file).read_text(encoding="utf-8"))
        return str(obj.get("token") or obj.get("access_token") or obj.get("sdk_token") or "")
    return os.getenv("MODELSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY") or ""


def _format_arena_markdown(benchmark_label: str, results: list[dict]) -> str:
    lines = [
        f"# FinRSI & FinEvo Comprehensive Quant ML, RD-Agent/Qlib, AQuA & Continual Self-Evolving Arena ({benchmark_label})",
        "",
        "## 1. Cross-Sectional Factor Alpha, Sector-Neutral IC, & 5-Quantile Stratification (Offline-Frozen vs Online-Self-Evolving)",
        "",
        "| Family | Method / Variant | Deploy Mode | IC | RankIC | RankIC IR | NW t-Stat | Sec-Neutral RankIC | Q-Mono | Q5-Q1 Spread | Qlib Long-Only Excess | Long-Only IR | L/S Sharpe | Sortino | PSR | Max DD | PIT Leakage |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        m = r["held_out_metrics"]
        fam = METHOD_FAMILY_MAP.get(r["variant"], r.get("family", "-"))
        r["family"] = fam
        mode_tag = "Frozen (Offline)" if r.get("is_frozen_on_held_out", True) else "**Online-Adaptive (T+5 Causal)**"
        lines.append(
            f"| {fam} | **{r['variant']}** | {mode_tag} | {m['ic_mean']:+.4f} | "
            f"**{m['rank_ic_mean']:+.4f}** | {m['rank_ic_ir']:+.2f} | {m.get('nw_t_stat_rank_ic', 0.0):+.2f} | "
            f"{m.get('sector_neutral_rank_ic', 0.0):+.4f} | {m.get('quantile_monotonicity', 0.0):+.2f} | "
            f"{m.get('q5_q1_spread_ann', 0.0):+.2%} | **{m.get('long_only_excess_ann_ret', 0.0):+.2%}** | "
            f"{m.get('long_only_ir', 0.0):+.2f} | **{m['sharpe_ratio']:+.2f}** | "
            f"{m.get('sortino_ratio', 0.0):+.2f} | {m.get('probabilistic_sharpe_ratio', 0.5):.1%} | "
            f"{m['max_drawdown']:.2%} | `{m['leakage_violations']}` |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-file", type=str, default=None)
    parser.add_argument("--full-recompute", action="store_true")
    args = parser.parse_args()

    api_key = _load_api_key(args.token_file)
    artifacts = ROOT / "artifacts"

    live_models = [
        ("FinEvo-LiveQwen4-35B-Online", "Qwen/Qwen4-35B-A3B"),
        ("FinEvo-LiveQwen3.8-Flash-Online", "Qwen/Qwen3.8-Flash-Next"),
        ("FinEvo-LiveDeepSeekV4.1-Online", "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
    ]

    # 1. Real A-Share 5-Sector 28-Stock Multi-Modal PIT (2024-2026)
    real_store = build_real_ashare_pit_store(start_date="20240101", end_date="20261225")
    real_json_path = artifacts / "real_ashare_28_arena.json"

    if real_json_path.exists() and not args.full_recompute:
        existing_real = json.loads(real_json_path.read_text(encoding="utf-8"))["results"]
        # Keep the 17 previously evaluated baselines, insert AQuA after RDAgent-CoSTEER-Loop, and append FinEvo suite
        filtered_real = [
            r for r in existing_real
            if not r["variant"].startswith("AQuA-") and not r["variant"].startswith("FinEvo-")
        ]
        real_store.audit_log.entries.clear()
        aqua_res = AQuASealedDSLFrozenRunner().run(real_store)

        # Insert AQuA right after RDAgent-CoSTEER-Loop
        merged_real: list[dict] = []
        for r in filtered_real:
            merged_real.append(r)
            if r["variant"] == "RDAgent-CoSTEER-Loop":
                merged_real.append(aqua_res)

        real_store.audit_log.entries.clear()
        merged_real.append(
            FinEvoMarketAdaptiveAgent(variant_name="FinEvo-BehaviorAdaptive-Online", use_live_llm=False).run(real_store)
        )

        live_traces: dict[str, list[dict]] = {}
        if api_key:
            for v_name, m_id in live_models:
                print(f"[FinEvo-Live] Running online market-behavior-adaptive self-evolution with {m_id} on Real A-Share 28-Stock...")
                real_store.audit_log.entries.clear()
                client = OpenAICompatibleLLMClient(api_key=api_key, model=m_id)
                res_llm = FinEvoMarketAdaptiveAgent(
                    variant_name=v_name,
                    llm_client=client,
                    use_live_llm=True,
                    llm_call_interval_held_out=5,
                ).run(real_store)
                merged_real.append(res_llm)
                live_traces[v_name] = {
                    "model_id": m_id,
                    "discovered_factors": res_llm.get("discovered_factors", []),
                    "held_out_metrics": {
                        k: v for k, v in res_llm["held_out_metrics"].items() if k != "quantile_nav_curves"
                    },
                    "online_evolution_trace": res_llm.get("online_evolution_trace", []),
                }

        real_label = "Real A-Share 5-Sector 28-Stock Multi-Modal PIT (2024-2026)"
        real_md = _format_arena_markdown(real_label, merged_real)
        real_json_path.write_text(
            json.dumps({"benchmark": real_label, "results": merged_real}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (artifacts / "real_ashare_28_arena.md").write_text(real_md, encoding="utf-8")
        if live_traces:
            (artifacts / "live_qwen_online_evolution.json").write_text(
                json.dumps({"benchmark": real_label, "models": live_traces}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        print(real_md)
    else:
        real_bases = []
        for name, cfg in ABLATION_CONFIGS:
            real_store.audit_log.entries.clear()
            real_bases.append(run_single_variant(name=name, cfg=cfg, store=real_store))
        out_r = run_multi_strategy_arena(
            store=real_store,
            benchmark_label="Real A-Share 5-Sector 28-Stock Multi-Modal PIT (2024-2026)",
            baseline_results=real_bases,
            live_llm_configs=live_models if api_key else None,
            api_key=api_key,
            output_json=real_json_path,
            output_md=artifacts / "real_ashare_28_arena.md",
        )
        print(out_r["markdown"])

    # 2. Canonical 4-Sector 24-Stock Multi-Regime PIT (Seed=42)
    syn_store = build_canonical_openworld_dataset(seed=42)
    can_json_path = artifacts / "canonical_24_arena.json"
    if can_json_path.exists() and not args.full_recompute:
        existing_can = json.loads(can_json_path.read_text(encoding="utf-8"))["results"]
        filtered_can = [
            r for r in existing_can
            if not r["variant"].startswith("AQuA-") and not r["variant"].startswith("FinEvo-")
        ]
        syn_store.audit_log.entries.clear()
        aqua_can = AQuASealedDSLFrozenRunner().run(syn_store)
        merged_can: list[dict] = []
        for r in filtered_can:
            merged_can.append(r)
            if r["variant"] == "RDAgent-CoSTEER-Loop":
                merged_can.append(aqua_can)

        syn_store.audit_log.entries.clear()
        merged_can.append(
            FinEvoMarketAdaptiveAgent(variant_name="FinEvo-BehaviorAdaptive-Online", use_live_llm=False).run(syn_store)
        )
        if api_key:
            # Run flagship Qwen4-35B-A3B online self-evolution on Canonical 24-Stock as well
            syn_store.audit_log.entries.clear()
            client_q4 = OpenAICompatibleLLMClient(api_key=api_key, model="Qwen/Qwen4-35B-A3B")
            merged_can.append(
                FinEvoMarketAdaptiveAgent(
                    variant_name="FinEvo-LiveQwen4-35B-Online",
                    llm_client=client_q4,
                    use_live_llm=True,
                    llm_call_interval_held_out=4,
                ).run(syn_store)
            )
        can_label = "Canonical 4-Sector 24-Stock Multi-Regime PIT (Seed=42)"
        can_md = _format_arena_markdown(can_label, merged_can)
        can_json_path.write_text(
            json.dumps({"benchmark": can_label, "results": merged_can}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (artifacts / "canonical_24_arena.md").write_text(can_md, encoding="utf-8")
        print(can_md)


if __name__ == "__main__":
    main()
