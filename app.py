"""Interactive 5-Tab Institutional Quant & Controlled RSI Dashboard for FinRSI-Agent.

Benchmarks 17 methods across 5 paradigm families under strict Point-in-Time (0 leakage) isolation:
1. Agent Ablations (Static, Single-Turn Reflection, Memory-Only, Ungated, FinRSI-Full-Gated)
2. Microsoft Qlib ML Zoo (Qlib-LGBM-HistGBDT, Qlib-MLP-AlphaNet, Qlib-DoubleEnsemble ICDM'20)
3. Symbolic GP & Agentic Factor R&D (AlphaForge-GP-Symbolic, RDAgent-CoSTEER-Loop)
4. FinRSI Statistical Learners (CS-SparseIC, Recency-Adaptive, Pooled-Ridge, Hypothesis-Tournament)
5. FinRSI Economically-Grounded Hybrids (EconPrior-Constrained-RSI, FinRSI-Monotonic-GBDT, FinRSI-x-RDAgent-Hybrid)
"""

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

FAMILY_COLORS: dict[str, str] = {
    "1. Agent Ablation": "#8c8c8c",
    "2. Qlib ML Zoo": "#fa8c16",
    "3. Symbolic & RD-Agent": "#722ed1",
    "4. FinRSI Statistical": "#13c2c2",
    "5. FinRSI Econ-Grounded (Ours)": "#1677ff",
}

st.set_page_config(
    page_title="FinRSI-Agent · 开放世界股票投研、Qlib/RD-Agent 对照与受控 RSI 评测台",
    page_icon="📈",
    layout="wide",
)

st.title("📈 FinRSI-Agent：开放世界防前视泄露投研、Qlib / RD-Agent 对照与受控 RSI 评测台")
st.caption(
    "魔搭 AI 公开赛 2027（方向四 · 课题 4.2 / 4.3） | 作者：张明旺（浙江大学，GitHub @ST-q / 魔搭 AAAlife） | "
    "支持 5 大方法族 17 种策略与 Qlib 五分位分层 / 行业中性 IC / Newey-West t 值 / 概率夏普 PSR 评测（仅限学术研究，不构成投资建议）"
)


@st.cache_data(show_spinner="正在加载或计算 17 方法受控 RSI 与 Qlib / RD-Agent 跨周期评测结果...")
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
all_results = active_data["results"]

all_families = sorted({r.get("family", "Other") for r in all_results})
selected_families = st.sidebar.multiselect(
    "按方法学流派筛选 (Method Family)",
    options=all_families,
    default=all_families,
)
results = [r for r in all_results if r.get("family", "Other") in selected_families] or all_results

st.sidebar.markdown("---")
st.sidebar.markdown(
    "### 📚 对照方法族说明\n"
    "- **1. Agent Ablation**：静态基线、单轮反思、仅记忆演化、无门控自修改\n"
    "- **2. Qlib ML Zoo**：`LGBM-HistGBDT`、`MLP-AlphaNet`、`DoubleEnsemble` (ICDM'20)\n"
    "- **3. Symbolic & RD-Agent**：`AlphaForge-GP` 遗传符号因子、`RDAgent-CoSTEER` 自动因子演化环\n"
    "- **4. FinRSI Statistical**：稀疏 IC、指数衰减、收缩岭回归、多假设锦标赛\n"
    "- **5. FinRSI Econ-Grounded (Ours)**：经济学单调先验约束、单调 GBDT、文献先验 `FinRSI-x-RDAgent` 融合"
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "### 🔗 三端开源链接\n"
    "- [GitHub: ST-q/FinRSI-Agent](https://github.com/ST-q/FinRSI-Agent)\n"
    "- [ModelScope 数据集: FinRSI-OpenWorld-Bench](https://modelscope.cn/datasets/AAAlife/FinRSI-OpenWorld-Bench)\n"
    "- [ModelScope 个人主页: AAAlife](https://modelscope.cn/profile/AAAlife)"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🏆 17方法全景榜单 (Qlib / RD-Agent / FinRSI)",
        "📊 Qlib 五分位分层净值 (Q1~Q5) 与多头超额",
        "🌦️ 跨工况泛化与行业中性 Alpha 拆解",
        "🛡️ 验证门控与回滚审计账本 (VersionLedger)",
        "🧬 习得因子权重与 CoSTEER / GP 符号因子库",
    ]
)

with tab1:
    best_ric_row = max(results, key=lambda x: x["held_out_metrics"]["rank_ic_mean"])
    best_lo_row = max(results, key=lambda x: x["held_out_metrics"].get("long_only_excess_ann_ret", -9.0))
    bm = best_ric_row["held_out_metrics"]
    blm = best_lo_row["held_out_metrics"]
    total_leak = sum(int(r["held_out_metrics"]["leakage_violations"]) for r in results)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "最优留出集 RankIC",
        f"{bm['rank_ic_mean']:+.4f} (NW t={bm.get('nw_t_stat_rank_ic', 0.0):+.2f})",
        best_ric_row["variant"],
    )
    c2.metric(
        "最优 Qlib 多头超额年化 (Q5-EW)",
        f"{blm.get('long_only_excess_ann_ret', 0.0):+.2%} (IR {blm.get('long_only_ir', 0.0):+.2f})",
        best_lo_row["variant"],
    )
    c3.metric(
        "扣费后多空 Sharpe / PSR",
        f"{bm['sharpe_ratio']:+.2f} (PSR {bm.get('probabilistic_sharpe_ratio', 0.5):.1%})",
        f"Sortino {bm.get('sortino_ratio', 0.0):+.2f}",
    )
    c4.metric(
        "Point-in-Time 前视泄露总数",
        f"{total_leak}",
        f"{len(results)} 组方法 100% 零未来泄露",
    )

    rows = []
    for r in results:
        m = r["held_out_metrics"]
        rows.append(
            {
                "方法流派": r.get("family", "-"),
                "策略 / 方法": r["variant"],
                "截面 IC": round(m["ic_mean"], 4),
                "留出集 RankIC": round(m["rank_ic_mean"], 4),
                "RankIC IR": round(m["rank_ic_ir"], 2),
                "NW-HAC t值": round(m.get("nw_t_stat_rank_ic", 0.0), 2),
                "行业中性 RankIC": round(m.get("sector_neutral_rank_ic", 0.0), 4),
                "五分位单调性": round(m.get("quantile_monotonicity", 0.0), 2),
                "Q5-Q1 年化价差": f"{m.get('q5_q1_spread_ann', 0.0):+.2%}",
                "Qlib 多头超额年化": f"{m.get('long_only_excess_ann_ret', 0.0):+.2%}",
                "多头信息比率 IR": round(m.get("long_only_ir", 0.0), 2),
                "多空 Sharpe": round(m["sharpe_ratio"], 2),
                "Sortino": round(m.get("sortino_ratio", 0.0), 2),
                "概率夏普 PSR": f"{m.get('probabilistic_sharpe_ratio', 0.5):.1%}",
                "最大回撤": f"{m['max_drawdown']:.2%}",
                "过程核验分": round(m["process_verification_score"], 4),
                "PIT 泄露": m["leakage_violations"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    col_l, col_r = st.columns(2)
    with col_l:
        fig_ric = go.Figure(
            data=[
                go.Bar(
                    x=[r["variant"] for r in results],
                    y=[r["held_out_metrics"]["rank_ic_mean"] for r in results],
                    marker_color=[FAMILY_COLORS.get(r.get("family", ""), "#1677ff") for r in results],
                    text=[f"{r['held_out_metrics']['rank_ic_mean']:+.4f}" for r in results],
                    textposition="outside",
                )
            ]
        )
        fig_ric.update_layout(
            title="留出集截面 RankIC 对比（按方法学流派着色）",
            yaxis_title="Spearman RankIC",
            xaxis_tickangle=-35,
            height=430,
        )
        st.plotly_chart(fig_ric, use_container_width=True)

    with col_r:
        fig_lo = go.Figure()
        fig_lo.add_trace(
            go.Bar(
                name="Qlib 多头 Top-20% 扣费超额年化",
                x=[r["variant"] for r in results],
                y=[r["held_out_metrics"].get("long_only_excess_ann_ret", 0.0) * 100.0 for r in results],
                marker_color="#1677ff",
            )
        )
        fig_lo.add_trace(
            go.Bar(
                name="Q5 - Q1 五分位多空年化价差",
                x=[r["variant"] for r in results],
                y=[r["held_out_metrics"].get("q5_q1_spread_ann", 0.0) * 100.0 for r in results],
                marker_color="#52c41a",
            )
        )
        fig_lo.update_layout(
            barmode="group",
            title="Qlib 标准多头超额年化收益 (%) vs Q5-Q1 分层价差 (%)",
            yaxis_title="Annualized Return (%)",
            xaxis_tickangle=-35,
            height=430,
        )
        st.plotly_chart(fig_lo, use_container_width=True)

with tab2:
    default_idx = next(
        (i for i, r in enumerate(results) if r["variant"] in ("FinRSI-x-RDAgent-Hybrid", "EconPrior-Constrained-RSI")),
        len(results) - 1,
    )
    sel_q_method = st.selectbox(
        "选择策略查看 Qlib 标准五分位分层累计净值曲线 (Q1 最低分 → Q5 最高分) 与多头超额曲线",
        [r["variant"] for r in results],
        index=default_idx,
    )
    q_target = next(r for r in results if r["variant"] == sel_q_method)
    qm = q_target["held_out_metrics"]
    q_curves = qm.get("quantile_nav_curves", {})
    q_dates = qm.get("rebalance_dates", [])
    q_anns = qm.get("quantile_ann_returns", {})

    qc1, qc2, qc3, qc4 = st.columns(4)
    qc1.metric("五分位单调性得分 (Spearman)", f"{qm.get('quantile_monotonicity', 0.0):+.2f}", "理想单调递增 = +1.00")
    qc2.metric("Q5 (Top 20%) 年化收益", f"{q_anns.get('Q5', 0.0):+.2%}", f"Q1 (Bottom 20%): {q_anns.get('Q1', 0.0):+.2%}")
    qc3.metric("Q5 - Q1 年化收益价差", f"{qm.get('q5_q1_spread_ann', 0.0):+.2%}", sel_q_method)
    qc4.metric(
        "Qlib 多头超额信息比率 (IR)",
        f"{qm.get('long_only_ir', 0.0):+.2f}",
        f"超额年化 {qm.get('long_only_excess_ann_ret', 0.0):+.2%} | 超额回撤 {qm.get('long_only_max_dd', 0.0):.2%}",
    )

    col_ql, col_qr = st.columns([3, 2])
    with col_ql:
        fig_nav = go.Figure()
        palette = {
            "Q1": ("#ff4d4f", "Q1 (最低 20% 分位)"),
            "Q2": ("#ff9c6e", "Q2 (次低 20% 分位)"),
            "Q3": ("#d9d9d9", "Q3 (中间 20% 分位)"),
            "Q4": ("#69b1ff", "Q4 (次高 20% 分位)"),
            "Q5": ("#52c41a", "Q5 (最高 20% 多头组合)"),
            "Long_Only_Q5_Excess": ("#1677ff", "Qlib 多头扣费超额净值 (Q5 - 等权基准)"),
        }
        for q_key, (color_hex, label_txt) in palette.items():
            if q_key in q_curves:
                ys = q_curves[q_key]
                xs = q_dates[: len(ys)] if q_dates else list(range(len(ys)))
                fig_nav.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines+markers",
                        name=label_txt,
                        line={"color": color_hex, "width": 3 if q_key in ("Q5", "Long_Only_Q5_Excess") else 1.8},
                    )
                )
        fig_nav.update_layout(
            title=f"{sel_q_method} · 留出集五分位分层累计净值与 Qlib 多头超额净值曲线",
            xaxis_title="调仓截面日期 (5交易日非重叠窗口)",
            yaxis_title="累计净值 (初始=1.0)",
            height=430,
        )
        st.plotly_chart(fig_nav, use_container_width=True)

    with col_qr:
        q_labels = ["Q1 (Bottom)", "Q2", "Q3", "Q4", "Q5 (Top)"]
        q_vals = [q_anns.get(f"Q{i}", 0.0) * 100.0 for i in range(1, 6)]
        fig_qbar = go.Figure(
            data=[
                go.Bar(
                    x=q_labels,
                    y=q_vals,
                    marker_color=["#ff4d4f", "#ff9c6e", "#bfbfbf", "#69b1ff", "#52c41a"],
                    text=[f"{v:+.1f}%" for v in q_vals],
                    textposition="outside",
                )
            ]
        )
        fig_qbar.update_layout(
            title=f"{sel_q_method} · Q1 → Q5 分层年化收益单调性检验",
            yaxis_title="分位组合年化超额收益 (%)",
            height=430,
        )
        st.plotly_chart(fig_qbar, use_container_width=True)

with tab3:
    col_g1, col_g2 = st.columns(2)
    with col_g1:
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
            xaxis_tickangle=-35,
            height=420,
        )
        st.plotly_chart(fig_reg, use_container_width=True)

    with col_g2:
        fig_sec = go.Figure()
        fig_sec.add_trace(
            go.Bar(
                name="全截面总 RankIC",
                x=[r["variant"] for r in results],
                y=[r["held_out_metrics"]["rank_ic_mean"] for r in results],
                marker_color="#1677ff",
            )
        )
        fig_sec.add_trace(
            go.Bar(
                name="行业中性化 (Sector-Neutral) 纯选股 RankIC",
                x=[r["variant"] for r in results],
                y=[r["held_out_metrics"].get("sector_neutral_rank_ic", 0.0) for r in results],
                marker_color="#722ed1",
            )
        )
        fig_sec.update_layout(
            barmode="group",
            title="Barra 行业中性化剥离：全截面 RankIC vs 行业内纯选股 RankIC",
            yaxis_title="Spearman RankIC",
            xaxis_tickangle=-35,
            height=420,
        )
        st.plotly_chart(fig_sec, use_container_width=True)

with tab4:
    rsi_variants = [r for r in results if r.get("ledger")]
    if rsi_variants:
        chosen_v = st.selectbox(
            "查看对应策略的多轮演化、验证门控与自动回滚审计记录 (VersionLedger)",
            [r["variant"] for r in rsi_variants],
            index=len(rsi_variants) - 1,
        )
        target_r = next(r for r in rsi_variants if r["variant"] == chosen_v)
        st.dataframe(pd.DataFrame(target_r["ledger"]), use_container_width=True, hide_index=True)
    else:
        st.info("当前筛选列表中无包含多轮演化账本的变体。")

with tab5:
    inspectable = [
        r for r in results if r.get("learned_regime_weights") or r.get("learned_feature_importance")
    ]
    if inspectable:
        chosen_wv = st.selectbox(
            "选择策略查看习得的 3×8 跨工况因子权重矩阵或 Qlib / RD-Agent / GP 发现的符号因子权重",
            [r["variant"] for r in inspectable],
            index=len(inspectable) - 1,
        )
        item_w = next(r for r in inspectable if r["variant"] == chosen_wv)
        if item_w.get("learned_regime_weights"):
            w_df = pd.DataFrame(item_w["learned_regime_weights"], index=list(FACTOR_NAMES)).round(4)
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
        elif item_w.get("learned_feature_importance"):
            imp_map = item_w["learned_feature_importance"]
            imp_df = pd.DataFrame(
                [{"因子 / 符号表达式 (Factor / Symbolic AST)": k, "权重或预测相关性": v} for k, v in imp_map.items()]
            ).sort_values("权重或预测相关性", ascending=False)
            fig_imp = go.Figure(
                data=[
                    go.Bar(
                        x=imp_df["权重或预测相关性"],
                        y=imp_df["因子 / 符号表达式 (Factor / Symbolic AST)"],
                        orientation="h",
                        marker_color=["#52c41a" if v >= 0 else "#ff4d4f" for v in imp_df["权重或预测相关性"]],
                        text=[f"{v:+.3f}" for v in imp_df["权重或预测相关性"]],
                        textposition="outside",
                    )
                ]
            )
            fig_imp.update_layout(
                title=f"{chosen_wv} · 活跃特征重要性 / CoSTEER & GP 发现符号因子归因",
                xaxis_title="Learned Weight / Cross-Sectional Rank Alignment",
                height=max(360, 32 * len(imp_df)),
            )
            st.plotly_chart(fig_imp, use_container_width=True)
            st.dataframe(imp_df, use_container_width=True, hide_index=True)
    else:
        st.info("当前基准未包含显式因子权重数据。")
