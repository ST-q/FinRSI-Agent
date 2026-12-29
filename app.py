"""Interactive Streamlit Dashboard for FinRSI-Agent (Local & ModelScope Studio Ready)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from finrsi.ablation import run_ablation_suite  # noqa: E402
from finrsi.multi_strategy import FACTOR_NAMES, run_multi_strategy_arena  # noqa: E402
from finrsi.pit_data import build_canonical_openworld_dataset  # noqa: E402

st.set_page_config(
    page_title="FinRSI-Agent · 开放世界股票投研与受控 RSI 评测台",
    page_icon="📈",
    layout="wide",
)

st.title("📈 FinRSI-Agent：开放世界防前视泄露股票投研与受控 RSI 评测台")
st.caption(
    "魔搭 AI 公开赛 2027（方向四 · 课题 4.2 / 4.3） | 作者：张明旺（浙江大学，GitHub @ST-q / 魔搭 AAAlife） | "
    "仅限学术科研与开源 Agent 评测，不构成任何证券投资建议"
)


@st.cache_data(show_spinner="正在加载或计算受控 RSI 跨周期评测结果...")
def load_arena_payloads() -> dict[str, dict]:
    artifacts = ROOT / "artifacts"
    payloads: dict[str, dict] = {}

    real_file = artifacts / "real_ashare_28_arena.json"
    if real_file.exists():
        payloads["真实 A 股 5 大板块 28 龙头多模态 PIT (2024–2026)"] = json.loads(
            real_file.read_text(encoding="utf-8")
        )

    can_file = artifacts / "canonical_24_arena.json"
    if can_file.exists():
        payloads["标准多模态跨工况 24 标的 PIT 基准 (Seed=42)"] = json.loads(
            can_file.read_text(encoding="utf-8")
        )
    else:
        store = build_canonical_openworld_dataset(seed=42)
        base = run_ablation_suite(seed=42)["payload"]["results"]
        arena = run_multi_strategy_arena(
            store=store,
            benchmark_label="Canonical 4-Sector 24-Stock Multi-Regime PIT (Seed=42)",
            baseline_results=base,
        )
        payloads["标准多模态跨工况 24 标的 PIT 基准 (Seed=42)"] = {
            "benchmark": "Canonical 4-Sector 24-Stock Multi-Regime PIT (Seed=42)",
            "results": arena["results"],
        }

    qwen_file = artifacts / "qwen_multi_model_rsi.json"
    if qwen_file.exists():
        payloads["多尺寸开源 Qwen 模型在线 API-Inference RSI 对照"] = json.loads(
            qwen_file.read_text(encoding="utf-8")
        )

    return payloads


payloads = load_arena_payloads()
bench_names = list(payloads.keys())
selected_bench = st.sidebar.selectbox("选择评测基准数据集", bench_names, index=0)
active_data = payloads[selected_bench]
results = active_data["results"]

st.sidebar.markdown("---")
st.sidebar.markdown(
    "### 🔗 双端开源链接\n"
    "- [GitHub: ST-q/FinRSI-Agent](https://github.com/ST-q/FinRSI-Agent)\n"
    "- [ModelScope 数据集: FinRSI-OpenWorld-Bench](https://modelscope.cn/datasets/AAAlife/FinRSI-OpenWorld-Bench)\n"
    "- [ModelScope 个人主页: AAAlife](https://modelscope.cn/profile/AAAlife)"
)

tab1, tab2, tab3 = st.tabs(
    [
        "🏆 多策略受控 RSI 留出集对比",
        "🛡️ 验证门控与自动回滚账本 (VersionLedger)",
        "🧬 演化习得的跨工况因子技能权重",
    ]
)

with tab1:
    rows = []
    for r in results:
        m = r["held_out_metrics"]
        rb = m.get("regime_breakdown", {})
        rows.append(
            {
                "策略 / 变体": r["variant"],
                "终态版本": r.get("final_version", "v0"),
                "留出集冻结": "✅" if r.get("is_frozen_on_held_out", True) else "❌",
                "方向准确率": f"{m['directional_accuracy']:.2%}",
                "截面 IC": round(m["ic_mean"], 4),
                "留出集 RankIC": round(m["rank_ic_mean"], 4),
                "RankIC IR": round(m["rank_ic_ir"], 2),
                "扣费后 Sharpe": round(m["sharpe_ratio"], 2),
                "年化超额收益": f"{m['annualized_return']:+.2%}",
                "最大回撤": f"{m['max_drawdown']:.2%}",
                "过程核验分": round(m["process_verification_score"], 4),
                "牛市成长 RankIC": rb.get("bull_growth", {}).get("rank_ic", 0.0),
                "高波回撤 RankIC": rb.get("bear_drawdown", {}).get("rank_ic", 0.0),
                "震荡轮动 RankIC": rb.get("sideways_rotation", {}).get("rank_ic", 0.0),
                "PIT 泄露数": m["leakage_violations"],
            }
        )
    df_summary = pd.DataFrame(rows)
    best_row = max(results, key=lambda x: x["held_out_metrics"]["rank_ic_mean"])
    bm = best_row["held_out_metrics"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("最优策略留出集 RankIC", f"{bm['rank_ic_mean']:+.4f}", best_row["variant"])
    c2.metric("扣费后多空 Sharpe", f"{bm['sharpe_ratio']:+.2f}", f"年化 {bm['annualized_return']:+.1%}")
    c3.metric("程序化过程核验得分", f"{bm['process_verification_score']:.4f}", "零主观 LLM 自评")
    c4.metric("Point-in-Time 前视泄露数", f"{bm['leakage_violations']}", "100% 时间戳隔离核验")

    st.dataframe(df_summary, use_container_width=True, hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        fig_ric = go.Figure(
            data=[
                go.Bar(
                    x=[r["variant"] for r in results],
                    y=[r["held_out_metrics"]["rank_ic_mean"] for r in results],
                    marker_color=[
                        "#1677ff" if "RSI" in r["variant"] and "Ungated" not in r["variant"] else "#8c8c8c"
                        for r in results
                    ],
                )
            ]
        )
        fig_ric.update_layout(title="留出测试集（Held-Out）截面 RankIC 对比", yaxis_title="Spearman RankIC", height=380)
        st.plotly_chart(fig_ric, use_container_width=True)

    with col_right:
        fig_reg = go.Figure()
        for reg_key, reg_label, color in [
            ("bull_growth", "牛市成长 (bull_growth)", "#52c41a"),
            ("bear_drawdown", "高波回撤 (bear_drawdown)", "#ff4d4f"),
            ("sideways_rotation", "震荡轮动 (sideways_rotation)", "#faad14"),
        ]:
            fig_reg.add_trace(
                go.Bar(
                    name=reg_label,
                    x=[r["variant"] for r in results],
                    y=[
                        r["held_out_metrics"].get("regime_breakdown", {}).get(reg_key, {}).get("rank_ic", 0.0)
                        for r in results
                    ],
                    marker_color=color,
                )
            )
        fig_reg.update_layout(
            barmode="group",
            title="跨市场风格切换工况（Cross-Regime）留出集 RankIC 泛化对比",
            yaxis_title="Regime RankIC",
            height=380,
        )
        st.plotly_chart(fig_reg, use_container_width=True)

with tab2:
    rsi_variants = [r for r in results if r.get("ledger")]
    if rsi_variants:
        chosen_v = st.selectbox(
            "查看对应 RSI 策略的验证门控与回滚审计记录",
            [r["variant"] for r in rsi_variants],
            index=len(rsi_variants) - 1,
        )
        target_r = next(r for r in rsi_variants if r["variant"] == chosen_v)
        st.dataframe(pd.DataFrame(target_r["ledger"]), use_container_width=True, hide_index=True)
    else:
        st.info("当前列表中无包含多轮演化账本的变体。")

with tab3:
    weight_variants = [r for r in results if r.get("learned_regime_weights")]
    if weight_variants:
        chosen_wv = st.selectbox(
            "选择数据驱动 RSI 策略查看习得的 3×8 跨工况因子技能权重矩阵",
            [r["variant"] for r in weight_variants],
            index=len(weight_variants) - 1,
        )
        target_w = next(r for r in weight_variants if r["variant"] == chosen_wv)["learned_regime_weights"]
        w_df = pd.DataFrame(target_w, index=list(FACTOR_NAMES)).round(4)
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=w_df.values,
                x=list(w_df.columns),
                y=list(w_df.index),
                colorscale="RdYlGn",
                zmid=0.0,
                text=w_df.values,
                texttemplate="%{text:+.3f}",
                colorbar={"title": "Weight"},
            )
        )
        fig_hm.update_layout(
            title=f"{chosen_wv} · 习得跨市场工况因子技能权重热力图 (3 Regimes × 8 Factors)",
            height=420,
        )
        st.plotly_chart(fig_hm, use_container_width=True)
        st.dataframe(w_df, use_container_width=True)
    else:
        st.info("该基准未包含显式 3×8 因子权重矩阵。")
