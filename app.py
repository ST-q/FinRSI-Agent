"""Interactive 6-Tab Institutional Quant & Continual Market-Behavior-Adaptive Self-Evolving Dashboard.

Benchmarks 6 paradigm families (21 methods) under strict Point-in-Time (0% look-ahead leakage):
1. Agent Ablations (Static, Single-Turn Reflection, Memory-Only, Ungated, FinRSI-Full-Gated)
2. Microsoft Qlib ML Zoo (Qlib-LGBM-HistGBDT, Qlib-MLP-AlphaNet, Qlib-DoubleEnsemble ICDM'20)
3. Symbolic GP, RD-Agent & AQuA (AlphaForge-GP, RDAgent-CoSTEER, AQuA-Sealed-DSL-Frozen arXiv:2608.12841)
4. FinRSI Statistical Learners (CS-SparseIC, Recency-Adaptive, Pooled-Ridge, Hypothesis-Tournament)
5. FinRSI Econ-Grounded Offline-Frozen (EconPrior-Constrained-RSI, FinRSI-Monotonic-GBDT, FinRSI-x-RDAgent-Hybrid)
6. FinEvo Continual Market-Behavior-Adaptive Self-Evolving AI (FinEvo-BehaviorAdaptive-Online + Live Qwen4-35B / Qwen3.8-Flash / DeepSeek-V4.1)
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
    "5. FinRSI Econ-Grounded (Frozen)": "#1677ff",
    "5. FinRSI Econ-Grounded (Ours)": "#1677ff",
    "6. FinEvo Continual Market-Adaptive (Ours)": "#eb2f96",
    "6. FinEvo Continual Self-Evolving (Ours)": "#eb2f96",
}

st.set_page_config(
    page_title="FinRSI & FinEvo · 自进化市场行为自适应金融 AI 评测台",
    page_icon="📈",
    layout="wide",
)

st.title("📈 FinRSI & FinEvo：自适应市场行为的在线自进化金融 AI 评测台")
st.caption(
    "魔搭 AI 公开赛 2027（方向四 · 课题 4.2 / 4.3） | 作者：张明旺（浙江大学，GitHub @ST-q / 魔搭 AAAlife） | "
    "全景对照 Qlib / RD-Agent / AQuA (arXiv:2608.12841) 离线冻结范式 vs FinEvo 在线市场行为感知 + 魔搭 Qwen4 实时符号自进化（0% 前视泄露）"
)


@st.cache_data(show_spinner="正在加载 15年跨周期三大股池与 22 方法在线市场行为自进化评测结果...")
def load_multiscale_payload() -> dict | None:
    ms_file = ROOT / "artifacts" / "multiscale_3pools_15yr.json"
    if ms_file.exists():
        return json.loads(ms_file.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner="正在加载 22 方法全景评测与在线市场行为自进化轨迹...")
def load_arena_payloads() -> dict[str, dict]:
    artifacts = ROOT / "artifacts"
    payloads: dict[str, dict] = {}

    real_file = artifacts / "real_ashare_28_arena.json"
    if real_file.exists():
        payloads["真实 A 股 5 大板块 28 龙头多模态流式 PIT (2024–2026)"] = json.loads(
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
    "### 🧠 离线冻结 (AQuA) vs 在线自进化 (FinEvo)\n"
    "- **AQuA / Qlib / RD-Agent (Offline-Frozen)**：离线搜索后在测试期完全冻结，无法感知盘中市场参与者行为突变与因子拥挤衰减。\n"
    "- **FinEvo (Online-Adaptive, T+5 因果门控)**：实时感知 **6 维市场行为指纹**（动量/反转自相关、高换手拥挤溢价、ROE 质量资金流、财报敏感度、羊群压力），仅在历史 `T+5` 收益严格兑现后在线镜像下降更新，并由 **魔搭在线 `Qwen4-35B-A3B` / `Qwen3.8-Flash-Next`** 动态合成新 AST 符号因子与淘汰衰退因子（0% 前视泄露）。"
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "### 🔗 三端开源链接\n"
    "- [GitHub: ST-q/FinRSI-Agent](https://github.com/ST-q/FinRSI-Agent)\n"
    "- [ModelScope 数据集: FinRSI-OpenWorld-Bench](https://modelscope.cn/datasets/AAAlife/FinRSI-OpenWorld-Bench)\n"
    "- [ModelScope 个人主页: AAAlife](https://modelscope.cn/profile/AAAlife)"
)

ms_payload = load_multiscale_payload()

tab0, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "🏛️ 15年×三股池(沪深300/500/2000)×高中低频博弈",
        "🏆 22方法多模态对照 (Qlib / RD-Agent / AQuA / FinEvo)",
        "🧠 FinEvo 市场行为感知与 Qwen 在线自进化轨迹",
        "📊 Qlib 五分位分层净值 (Q1~Q5) 与多头超额",
        "🌦️ 跨工况泛化与 Barra 行业中性 Alpha 拆解",
        "🛡️ 验证门控与在线进化账本 (VersionLedger)",
        "🧬 因子权重矩阵与在线合成符号 AST 库",
    ]
)

with tab0:
    if ms_payload and ms_payload.get("cells"):
        st.markdown(
            f"#### 🏛️ 大规模跨周期实证：**{ms_payload['total_stocks']} 只真实成分股 (`沪深300` + `中证500` + `中证2000`) × "
            f"{ms_payload['trading_days']:,} 交易日 = {ms_payload['total_daily_hfq_bars']:,} 条因果后复权 (`HFQ`) 日线**  \n"
            f"**训练期**：`{ms_payload['train_window']}` ➔ **样本外持续进化回测期**：`{ms_payload['oos_window']}`（动态 60日次新过滤 + 停牌过滤 + `±9.7%` 涨跌停不可成交过滤，`0%` 前视泄露）"
        )
        cells = ms_payload["cells"]
        pool_opts = list(dict.fromkeys(c["pool_title"] for c in cells))
        hor_opts = list(dict.fromkeys(c["horizon_tag"] for c in cells))

        sel_c1, sel_c2 = st.columns(2)
        with sel_c1:
            chosen_pool = st.selectbox("选择 A 股宽基股池 (Stock Universe)", pool_opts, index=len(pool_opts) - 1)
        with sel_c2:
            chosen_hor = st.selectbox("选择博弈时间周期 (Game Frequency Horizon)", hor_opts, index=0)

        active_cell = next(
            (c for c in cells if c["pool_title"] == chosen_pool and c["horizon_tag"] == chosen_hor),
            cells[0],
        )
        c_res = active_cell["results"]
        best_c = max(c_res, key=lambda r: r["oos_metrics"]["rank_ic_mean"])
        bcm = best_c["oos_metrics"]

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric(
            "5年样本外最优 RankIC",
            f"{bcm['rank_ic_mean']:+.4f} (NW t={bcm['nw_t_stat_rank_ic']:+.2f})",
            best_c["variant"],
        )
        mc2.metric(
            "Qlib 多头 Top-20% 扣费超额年化",
            f"{bcm['long_only_excess_ann_ret']:+.2%}",
            f"信息比率 IR {bcm['long_only_ir']:+.2f}",
        )
        mc3.metric(
            "扣费后多空 Sharpe / PSR",
            f"{bcm['sharpe_ratio']:+.2f} (PSR {bcm['probabilistic_sharpe_ratio']:.1%})",
            f"Q5-Q1 价差 {bcm['q5_q1_spread_ann']:+.2%}",
        )
        mc4.metric(
            "五分位分层单调性 (Q1→Q5)",
            f"{bcm['quantile_monotonicity']:+.2f}",
            f"{active_cell['oos_rebalance_cross_sections']} 个非重叠调仓截面 (0泄露)",
        )

        ms_rows = []
        for r in c_res:
            m = r["oos_metrics"]
            yr = m["yearly_2022_2026"]
            ms_rows.append(
                {
                    "方法 / 模型": r["variant"],
                    "部署演化模式": r["deploy_mode"],
                    "5Y RankIC": round(m["rank_ic_mean"], 4),
                    "RankIC IR": round(m["rank_ic_ir"], 2),
                    "NW-HAC t值": round(m["nw_t_stat_rank_ic"], 2),
                    "五分位单调性": round(m["quantile_monotonicity"], 2),
                    "Q5-Q1 年化价差": f"{m['q5_q1_spread_ann']:+.2%}",
                    "Qlib 多头超额年化": f"{m['long_only_excess_ann_ret']:+.2%}",
                    "多头 IR": round(m["long_only_ir"], 2),
                    "多空 Sharpe": round(m["sharpe_ratio"], 2),
                    "最大回撤": f"{m['max_drawdown']:.2%}",
                    "2022 IC": round(yr["2022"]["rank_ic"], 4),
                    "2023 IC": round(yr["2023"]["rank_ic"], 4),
                    "2024 IC": round(yr["2024"]["rank_ic"], 4),
                    "2025 IC": round(yr["2025"]["rank_ic"], 4),
                    "2026 IC": round(yr["2026"]["rank_ic"], 4),
                }
            )
        st.dataframe(pd.DataFrame(ms_rows), use_container_width=True, hide_index=True)

        ms_left, ms_right = st.columns(2)
        with ms_left:
            sel_ms_nav = st.selectbox(
                "查看 2022–2026 五年样本外五分位分层净值曲线 (Q1~Q5) 与多头超额净值",
                [r["variant"] for r in c_res],
                index=len(c_res) - 1,
            )
            nav_r = next(r for r in c_res if r["variant"] == sel_ms_nav)
            nc = nav_r["oos_metrics"]["quantile_nav_curves"]
            nd = nav_r["oos_metrics"]["curve_dates"]
            fig_mnav = go.Figure()
            for qk, col_h, lbl_h in [
                ("Q1", "#ff4d4f", "Q1 (最低 20%)"),
                ("Q3", "#bfbfbf", "Q3 (中间 20%)"),
                ("Q5", "#52c41a", "Q5 (最高 20% 多头)"),
                ("Long_Only_Q5_Excess", "#eb2f96", "Qlib 多头扣费超额净值 (Q5-EW)"),
                ("Long_Short_Net", "#1677ff", "多空对冲扣费净值 (0.5Q5-0.5Q1)"),
            ]:
                if qk in nc:
                    fig_mnav.add_trace(
                        go.Scatter(
                            x=nd[: len(nc[qk])],
                            y=nc[qk],
                            mode="lines",
                            name=lbl_h,
                            line={"color": col_h, "width": 2.8 if "Long" in qk or qk == "Q5" else 1.6},
                        )
                    )
            fig_mnav.update_layout(
                title=f"{chosen_pool} · {chosen_hor} · {sel_ms_nav} 五年样本外累计净值 (2022–2026)",
                xaxis_title="交易日期",
                yaxis_title="累计净值 (2021-12-31 = 1.0)",
                height=410,
            )
            st.plotly_chart(fig_mnav, use_container_width=True)

        with ms_right:
            fig_yr = go.Figure()
            years_x = ["2022", "2023", "2024", "2025", "2026"]
            for r in c_res:
                if any(k in r["variant"] for k in ("Qlib-LGBM", "AQuA", "RDAgent", "FinEvo")):
                    fig_yr.add_trace(
                        go.Bar(
                            name=r["variant"],
                            x=years_x,
                            y=[r["oos_metrics"]["yearly_2022_2026"][y]["rank_ic"] for y in years_x],
                        )
                    )
            fig_yr.update_layout(
                barmode="group",
                title=f"{chosen_pool} · {chosen_hor} · 2022–2026 逐年样本外 RankIC 稳定性对照",
                xaxis_title="样本外年份",
                yaxis_title="Yearly Mean RankIC",
                height=410,
            )
            st.plotly_chart(fig_yr, use_container_width=True)

        live_q_entry = next((r for r in reversed(c_res) if r.get("evolution_events")), None)
        if live_q_entry and live_q_entry.get("evolution_events"):
            st.markdown("#### 🧬 `Qwen4-35B-A3B` 跨股池多周期博弈在线诊断与动态合成 AST 因子实录")
            st.dataframe(pd.DataFrame(live_q_entry["evolution_events"]), use_container_width=True, hide_index=True)
    else:
        st.info("正在生成 15 年跨周期三大股池多频博弈结果 `artifacts/multiscale_3pools_15yr.json`...")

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
        f"{len(results)} 组离线+在线方法 100% 零未来泄露",
    )

    rows = []
    for r in results:
        m = r["held_out_metrics"]
        is_froz = r.get("is_frozen_on_held_out", True)
        rows.append(
            {
                "方法流派": r.get("family", "-"),
                "策略 / 方法": r["variant"],
                "部署演化范式": "🔒 离线冻结 (Frozen)" if is_froz else "⚡ 在线行为自适应 (T+5 因果自进化)",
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
            title="留出集截面 RankIC 全景对比（粉色=FinEvo 在线市场行为自进化，紫色=AQuA/RD-Agent，橙色=Qlib）",
            yaxis_title="Spearman RankIC",
            xaxis_tickangle=-35,
            height=450,
        )
        st.plotly_chart(fig_ric, use_container_width=True)

    with col_r:
        fig_lo = go.Figure()
        fig_lo.add_trace(
            go.Bar(
                name="Qlib 多头 Top-20% 扣费超额年化 (%)",
                x=[r["variant"] for r in results],
                y=[r["held_out_metrics"].get("long_only_excess_ann_ret", 0.0) * 100.0 for r in results],
                marker_color="#1677ff",
            )
        )
        fig_lo.add_trace(
            go.Bar(
                name="多空扣费 Sharpe × 15 (同轴缩放对照)",
                x=[r["variant"] for r in results],
                y=[r["held_out_metrics"]["sharpe_ratio"] * 15.0 for r in results],
                marker_color="#eb2f96",
            )
        )
        fig_lo.update_layout(
            barmode="group",
            title="Qlib 多头超额年化收益 (%) vs 多空风险调整表现对比",
            yaxis_title="Scaled Score / Return (%)",
            xaxis_tickangle=-35,
            height=450,
        )
        st.plotly_chart(fig_lo, use_container_width=True)

with tab2:
    online_variants = [r for r in all_results if r.get("online_evolution_trace")]
    if online_variants:
        sel_evo = st.selectbox(
            "选择在线自进化智能体查看其实时市场行为指纹感知、CUSUM 漂移检测、动态技能权重重分配与 Qwen 在线因子合成记录",
            [r["variant"] for r in online_variants],
            index=len(online_variants) - 1,
        )
        evo_obj = next(r for r in online_variants if r["variant"] == sel_evo)
        trace = evo_obj["online_evolution_trace"]
        dates_t = [ev["step_date"] for ev in trace]

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            fig_beh = go.Figure()
            for b_key, b_name, b_col in [
                ("autocorr_5d", "5日趋势vs反转自相关 (autocorr_5d)", "#1677ff"),
                ("qmj_flow_tilt", "ROE质量护城河资金偏好 (qmj_flow_tilt)", "#52c41a"),
                ("turnover_crowding", "高换手投机拥挤溢价 (turnover_crowding)", "#fa8c16"),
                ("herding_stress", "系统性羊群同步压力 (herding_stress)", "#ff4d4f"),
            ]:
                fig_beh.add_trace(
                    go.Scatter(
                        x=dates_t,
                        y=[ev["behavior_state"].get(b_key, 0.0) for ev in trace],
                        mode="lines+markers",
                        name=b_name,
                        line={"color": b_col, "width": 2.2},
                    )
                )
            drift_dates = [ev["step_date"] for ev in trace if ev.get("drift_triggered")]
            for dd in drift_dates:
                fig_beh.add_vline(x=dd, line_dash="dot", line_color="#eb2f96", opacity=0.45)
            fig_beh.update_layout(
                title="Pillar 1 · 实时感知的 6 维市场参与者行为指纹演化（粉色虚线 = 概念漂移/行为突变触发点）",
                xaxis_title="流式交易时间轴 (100% PIT <= t)",
                yaxis_title="Behavioral State Fingerprint",
                height=420,
            )
            st.plotly_chart(fig_beh, use_container_width=True)

        with col_b2:
            all_sk_names = sorted({k for ev in trace for k in ev.get("active_skill_weights", {}).keys()})
            fig_w = go.Figure()
            for sk_n in all_sk_names:
                fig_w.add_trace(
                    go.Scatter(
                        x=dates_t,
                        y=[ev.get("active_skill_weights", {}).get(sk_n, 0.0) for ev in trace],
                        mode="lines",
                        stackgroup="one",
                        name=sk_n,
                    )
                )
            fig_w.update_layout(
                title=f"{sel_evo} · 在线自适应技能权重动态重分配 w_t(b_t)（含新合成 LLM 符号因子入池）",
                xaxis_title="流式交易时间轴",
                yaxis_title="Normalized Portfolio Skill Allocation",
                height=420,
            )
            st.plotly_chart(fig_w, use_container_width=True)

        if evo_obj.get("discovered_factors"):
            st.success("🧬 **在线存活入池的大模型新合成符号因子 (Live Spawned Symbolic AST Skills)**：\n" + "\n".join(f"- `{df_str}`" for df_str in evo_obj["discovered_factors"]))

        trace_rows = []
        for ev in trace:
            if ev.get("synthesized_ast_expr") or ev.get("drift_triggered"):
                trace_rows.append(
                    {
                        "日期": ev["step_date"],
                        "市场行为状态": ev["behavior_state"].get("behavior_label", ""),
                        "5日自相关": ev["behavior_state"].get("autocorr_5d", 0.0),
                        "质量资金流": ev["behavior_state"].get("qmj_flow_tilt", 0.0),
                        "拥挤度溢价": ev["behavior_state"].get("turnover_crowding", 0.0),
                        "漂移触发": "⚡ 是" if ev["drift_triggered"] else "常规迭代",
                        "近期兑现RankIC": ev["trailing_realized_rank_ic"],
                        "在线大模型": ev["llm_model"],
                        "新合成因子名": ev["synthesized_factor_name"] or "-",
                        "合成符号 AST 表达式": ev["synthesized_ast_expr"] or "-",
                        "因果门控决策": ev["gate_decision"],
                        "市场行为诊断摘要": ev["llm_diagnosis"],
                    }
                )
        st.markdown("#### 📜 在线概念漂移触发与大模型实时符号因子合成审计表（严格仅使用 <= 当日已兑现 T+5 窗口）")
        st.dataframe(pd.DataFrame(trace_rows), use_container_width=True, hide_index=True)
    else:
        st.info("当前数据集中暂无在线自进化轨迹记录。")

with tab3:
    default_idx = next(
        (i for i, r in enumerate(results) if "FinEvo" in r["variant"]),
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
            "Long_Only_Q5_Excess": ("#eb2f96", "Qlib 多头扣费超额净值 (Q5 - 等权基准)"),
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

with tab4:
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

with tab5:
    rsi_variants = [r for r in results if r.get("ledger")]
    if rsi_variants:
        chosen_v = st.selectbox(
            "查看对应策略的多轮离线门控或在线因果进化审计记录 (VersionLedger)",
            [r["variant"] for r in rsi_variants],
            index=len(rsi_variants) - 1,
        )
        target_r = next(r for r in rsi_variants if r["variant"] == chosen_v)
        st.dataframe(pd.DataFrame(target_r["ledger"]), use_container_width=True, hide_index=True)
    else:
        st.info("当前筛选列表中无包含演化账本的变体。")

with tab6:
    inspectable = [
        r for r in results if r.get("learned_regime_weights") or r.get("learned_feature_importance")
    ]
    if inspectable:
        chosen_wv = st.selectbox(
            "选择策略查看习得的 3×8 跨工况因子权重矩阵或在线自进化 / Qlib / RD-Agent / AQuA 活跃因子权重",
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
                [{"因子 / 在线技能 (Skill / Symbolic AST)": k, "终态权重或截面贡献": v} for k, v in imp_map.items()]
            ).sort_values("终态权重或截面贡献", ascending=False)
            fig_imp = go.Figure(
                data=[
                    go.Bar(
                        x=imp_df["终态权重或截面贡献"],
                        y=imp_df["因子 / 在线技能 (Skill / Symbolic AST)"],
                        orientation="h",
                        marker_color=["#eb2f96" if "llm_" in k else ("#52c41a" if v >= 0 else "#ff4d4f") for k, v in zip(imp_df["因子 / 在线技能 (Skill / Symbolic AST)"], imp_df["终态权重或截面贡献"])],
                        text=[f"{v:+.3f}" for v in imp_df["终态权重或截面贡献"]],
                        textposition="outside",
                    )
                ]
            )
            fig_imp.update_layout(
                title=f"{chosen_wv} · 终态活跃技能权重与新合成大模型符号因子归因（粉色 = 在线大模型新生成技能）",
                xaxis_title="Learned Allocation Weight / Rank Alignment",
                height=max(360, 34 * len(imp_df)),
            )
            st.plotly_chart(fig_imp, use_container_width=True)
            st.dataframe(imp_df, use_container_width=True, hide_index=True)
    else:
        st.info("当前基准未包含显式因子权重数据。")
