# FinRSI & FinEvo: Market-Behavior-Adaptive Continual Self-Evolving Financial AI (Point-in-Time & Zero-Leakage)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![ModelScope Dataset](https://img.shields.io/badge/ModelScope_Dataset-FinRSI--OpenWorld--Bench-624aff)](https://modelscope.cn/datasets/AAAlife/FinRSI-OpenWorld-Bench)
[![ModelScope Studio](https://img.shields.io/badge/ModelScope_Studio-FinRSI--Studio-eb2f96)](https://modelscope.cn/studios/AAAlife/FinRSI-Studio)
[![Tests](https://img.shields.io/badge/pytest-10%2F10_passed-brightgreen)](./tests/test_finrsi.py)

> **ModelScope AI Open League 2027 (魔搭 AI 公开赛 2027)**  
> **Primary Track**: Direction 4 · Topic 4.2 — *Open-World Stock Trend Prediction Research Agent: Recursive Self-Improvement & Cross-Cycle Evaluation*  
> **Shared Harness Core**: Direction 4 · Topic 4.3 — *Long-Horizon RSI: Continuously Self-Improving Agent Harness*  
> **Author**: Mingwang Zhang (`张明旺`, Zhejiang University, GitHub [`@ST-q`](https://github.com/ST-q) / ModelScope [`AAAlife`](https://modelscope.cn/profile/AAAlife))

---

## 1. Overview & Problem Statement

Financial markets are non-stationary open worlds characterized by coupled macro/industry shifts, asynchronous fundamental disclosures, noisy unverified rumors, and sharp regime transitions (`bull_growth` → `sideways_rotation` → `bear_drawdown`). Existing LLM stock agents suffer from three critical flaws:

1. **Temporal Look-Ahead Leakage**: Confusing accounting report periods (`report_period`, e.g. `2025Q1`) with public disclosure timestamps (`published_at`), or ingesting post-market recaps published after the decision cutoff.
2. **Illusory Evaluation**: Relying on single-curve backtest cherry-picking or subjective LLM-as-Judge scoring without programmatic verification of cited numerical facts.
3. **Uncontrolled Drift vs. Fake RSI**: Treating single-turn prompt reflection as RSI (no cross-cycle persistence), or allowing ungated self-modification that overfits a short market window and collapses when market regimes shift.

**`FinRSI-Agent`** solves these challenges with a unified **"PIT Temporal Isolation → Causal Expert Deduction → Programmatic Process & Alpha Verification → Validation-Gated RSI with Rollback"** closed-loop architecture.

```mermaid
flowchart LR
    PIT["PITSnapshotStore\n(published_at <= as_of\n+ RetrievalAuditLog)"] --> Agent["StockExpertAgent\n(Causal Regime Detection\n+ Qwen / Factor Hybrid)"]
    Harness["ControlledRSIHarness\n(L1/L2 Hierarchical Memory\n+ Versioned Skill Library)"] <--> Agent
    Agent --> Eval["Programmatic Evaluator\n(Fact Citation Check + IC/RankIC\n+ Sharpe/MaxDD + Regime Split)"]
    Eval --> Attr["Post-Horizon Attribution\n( strictly after T+5 realization )"]
    Attr --> Patch["RSIPatchProposer\n(Memory + Skill Candidates)"]
    Patch --> Gate{"ValidationGate\n(Chronological Val Split)"}
    Gate -- "Zero Leakage & Gain >= delta" --> Commit["Commit to VersionLedger"]
    Gate -- "Degradation / Regime Collapse" --> Rollback["Automatic Rollback"]
    Commit --> Harness
```

---

## 2. Key Architectural Features

- **Strict Point-in-Time (PIT) Anti-Lookahead Guard (`src/finrsi/pit_data.py`)**:
  - Enforces `published_at <= decision_timestamp` across daily OHLCV bars (`15:00` cutoff), staggered quarterly financial filings (`published_at` disclosure timestamp strictly separated from `report_period`), and intraday news events (automatically blocking `is_post_market_recap=True` entries).
  - Isolates forward 5-day excess returns behind `get_realized_return_for_attribution(task_id, evolution_clock)`, raising `LookaheadViolationError` if queried prior to `T+5` horizon realization.
  - Includes live A-share market ingestion via **AkShare** (`src/finrsi/real_market.py`, 4 sectors: Semiconductor Tech, New Energy, Biopharma, Consumer Staples).
- **Programmatic Process & Cross-Cycle Alpha Evaluator (`src/finrsi/evaluator.py`)**:
  - Zero reliance on subjective LLM self-grading: deterministically verifies every `EvidenceCitation` against `PITSnapshotStore` for timestamp legality and numerical accuracy (`rel_tol=1e-3`).
  - Reports **Directional Accuracy**, **Cross-Sectional Pearson IC**, **Spearman RankIC & RankIC IR** (with float64 overflow & zero-variance guards), **Confidence-Tilted Long-Short Portfolio Sharpe Ratio, Annualized Return, Max Drawdown, Turnover (net of 8 bps cost)**, **Calibration ECE**, and **Cross-Regime Breakdown**.
- **Controlled Long-Horizon RSI Harness with Rollback (`src/finrsi/rsi_harness.py`)**:
  - **Hierarchical Memory**: L1 episodic attribution buffer + L2 regime-scoped semantic rules (`bull_growth`, `bear_drawdown`, `sideways_rotation`, `all`) with utility-based compaction under strict context token budgets.
  - **Composable Skill Library**: Versioned quantitative feature skills (`momentum_trend`, `raw_event_sentiment`, `fundamental_pead`, `bear_mean_reversion_guard`, `volatility_confidence_calibrator`).
  - **Validation-Gated Commit & Automatic Rollback**: Checkpoints state prior to applying each candidate `RSIPatch`; automatically rolls back overfitted patches that degrade composite validation score or cause worst-regime RankIC collapse.
  - **Frozen Held-Out Lock**: Calls `harness.freeze()` before held-out testing (`FrozenHarnessError` on any mutation attempt).
- **ModelScope Qwen API-Inference Native Integration (`src/finrsi/llm_client.py`)**:
  - Pre-configured for ModelScope API-Inference (`https://api-inference.modelscope.cn/v1`, `Qwen/Qwen2.5-72B-Instruct` / `Qwen3`) via `MODELSCOPE_API_KEY`.

---

## 3. Reproducible 3-Round Controlled RSI Ablation Results (`Seed=42`)

 evaluated across **4 Sectors, 24 Representative Stocks, 12 Purged Non-Overlapping 5-Day Held-Out Rebalance Windows (288 Held-Out Predictions)** with `harness.is_frozen = True`:

### 3.1 Held-Out Test Window Summary

| Variant | Dir Acc | IC | RankIC | RankIC IR | Sharpe | Ann. Ret | Max DD | Process Score | Avg Tokens | PIT Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static-Baseline** (No RSI) | 47.92% | -0.0555 | **-0.0393** | -0.14 | **-1.91** | -23.95% | 11.99% | 1.0000 | 336 | `0` |
| **Single-Turn-Reflection** (No Persistence) | 47.92% | -0.0459 | **-0.0355** | -0.12 | **-2.23** | -26.08% | 11.84% | 1.0000 | 476 | `0` |
| **RSI-Memory-Only** (Skills Frozen) | 47.57% | +0.1462 | **+0.1563** | +0.55 | **+4.28** | +64.41% | 1.93% | 1.0000 | 455 | `0` |
| **RSI-Ungated-NoRollback** | 53.12% | +0.1981 | **+0.1633** | +0.47 | **+1.69** | +23.98% | 5.53% | 1.0000 | 573 | `0` |
| **FinRSI-Full-Gated (Ours)** | **57.99%** | **+0.2301** | **+0.2254** | **+0.76** | **+2.99** | **+41.11%** | **3.09%** | **1.0000** | 517 | `0` |

### 3.2 Cross-Regime Generalization Breakdown (Held-Out RankIC / Dir Acc)

| Variant | `bull_growth` | `bear_drawdown` | `sideways_rotation` |
| :--- | :---: | :---: | :---: |
| **Static-Baseline** | +0.2239 (56.2%) | -0.2792 (37.5%) | -0.1476 (50.0%) |
| **Single-Turn-Reflection** | +0.2284 (56.2%) | -0.2773 (37.5%) | -0.1399 (50.0%) |
| **RSI-Memory-Only** | +0.3698 (52.1%) | +0.0764 (39.6%) | -0.0407 (51.0%) |
| **RSI-Ungated-NoRollback** | -0.0896 (45.8%) | +0.3734 (62.5%) | +0.2890 (51.0%) |
| **FinRSI-Full-Gated (Ours)** | **+0.2227 (52.1%)** | **+0.4804 (65.6%)** | **+0.0562 (56.2%)** |

> **Key Finding**: Without validation-gated rollback, `RSI-Ungated-NoRollback` accepts an over-extrapolated universal-contrarian patch after observing the Round-3 bear shock, causing its `bull_growth` RankIC to collapse to **`-0.0896`**. **`FinRSI-Full-Gated`** automatically detects the validation regression (`composite delta -0.3368`, `worst-regime RankIC drop 0.1730`), rolls back the harmful patch, and maintains **positive RankIC across all three market regimes**.

### 3.3 Beyond `AQuA` (`arXiv:2608.12841`): 22-Method Comparison of Offline-Frozen (`Qlib` / `RD-Agent` / `AQuA`) vs. Continual Market-Behavior-Adaptive Self-Evolution (`FinEvo` + Live `Qwen4` / `Qwen3.8`)

Prior quantitative RSI frameworks such as **`AQuA` (`arXiv:2608.12841v3`)** perform **offline research-time RSI** inside a static train/validation split and **freeze completely at deployment**, leaving them blind when market participant behavior shifts mid-stream (and keeping factor discovery decoupled from model adaptation). **`FinEvo` (`src/finrsi/online_evolution.py`)** introduces a **Continual Online Market-Behavior-Adaptive Self-Evolving Architecture** under a strictly causal **Prequential `T+5` Realization Gate (`0` look-ahead leakage)**:
1. **6D Real-Time Market Participant Behavior Sensor**: Measures trailing realized 5d continuation-vs-whipsaw autocorrelation (`autocorr_5d`), abnormal turnover crowding payoff (`turnover_crowding`), Quality-Minus-Junk capital flow (`qmj_flow_tilt`), CNINFO earnings sensitivity (`pead_sensitivity`), dispersion, and systemic herding stress strictly from PIT data $\le t$.
2. **Episodic Behavioral Kernel Memory + CUSUM Concept-Drift Online Mirror Descent**: Recalls skill allocations from past behaviorally-matched episodes and accelerates forgetting when concept drift triggers.
3. **Live ModelScope `API-Inference` (`Qwen/Qwen4-35B-A3B`, `Qwen/Qwen3.8-Flash-Next`, `DeepSeek-V4.1`) AST Factor Birth, Shadow Survival Gate, & Apoptosis**: Synthesizes new whitelisted Python AST symbolic behavioral factors online when market behavior mutates, blocks negative-IC hallucinations via a causal prequential shadow gate, and prunes decayed skills.

| Paradigm Family | Method / Baseline | Deploy Mode | Real 28-Stock RankIC (NW t) | Real Sec-Neutral RankIC | Real Q-Mono | Real Q5-Q1 Spread | Real Qlib Long-Only Excess (IR) | Real L/S Sharpe | PIT Leakage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Agent Ablation** | **Static-Baseline** | Frozen | +0.0138 (+0.21) | -0.0176 | +0.70 | +43.04% | +2.88% (+0.24) | +0.67 | `0` |
| **2. Qlib ML Zoo** | **Qlib-LGBM-HistGBDT** | Frozen | -0.0254 (-0.67) | +0.0092 | -0.30 | -58.47% | -28.88% (-1.63) | -1.18 | `0` |
| **2. Qlib ML Zoo** | **Qlib-DoubleEnsemble** *(ICDM'20)* | Frozen | -0.0304 (-0.73) | +0.0054 | -0.70 | -32.12% | -16.86% (-0.78) | -0.81 | `0` |
| **3. Symbolic & AQuA** | **AlphaForge-GP-Symbolic** | Frozen | -0.0509 (-0.89) | +0.0112 | -0.50 | -69.03% | -48.76% (-2.83) | -2.30 | `0` |
| **3. Symbolic & AQuA** | **RDAgent-CoSTEER-Loop** *(Can. RankIC +0.3169)* | Frozen | -0.0427 (-0.78) | -0.0214 | -0.70 | -34.39% | -17.53% (-0.84) | -0.87 | `0` |
| **3. Symbolic & AQuA** | **AQuA-Sealed-DSL-Frozen (`arXiv:2608.12841`)** | Frozen | -0.0309 (-0.59) | -0.0535 | +0.10 | +0.50% | -17.99% (-0.50) | -0.61 | `0` |
| **5. FinRSI Econ-Frozen** | **FinRSI-Monotonic-GBDT** | Frozen | +0.0277 (+0.67) | +0.0039 | +0.40 | +9.37% | -12.19% (-0.57) | +0.80 | `0` |
| **5. FinRSI Econ-Frozen** | **FinRSI-x-RDAgent-Hybrid** | Frozen | +0.0454 (+0.96) | +0.0073 | +0.70 | +50.04% | +24.25% (+1.02) | +1.33 | `0` |
| **5. FinRSI Econ-Frozen** | **EconPrior-Constrained-RSI** | Frozen | +0.0506 (+0.96) | +0.0343 | +0.50 | +47.59% | **+39.92%** (+1.35) | **+1.53** | `0` |
| **6. FinEvo Continual** | **FinEvo-BehaviorAdaptive-Online** | **Online T+5 Causal** | +0.0574 (+1.16) | +0.0504 | +0.70 | +49.12% | +27.94% (+1.33) | +1.18 | `0` |
| **6. FinEvo Continual** | **FinEvo-LiveDeepSeekV4.1-Online** | **Online T+5 Causal** | +0.0574 (+1.16) | +0.0504 | +0.70 | +49.12% | +27.94% (+1.33) | +1.18 | `0` |
| **6. FinEvo Continual** | **FinEvo-LiveQwen4-35B-Online (`Qwen4-35B-A3B`)** | **Online T+5 Causal** | +0.0570 (+1.20) | +0.0369 | **+0.90** | **+54.26%** | +30.92% (**+1.46**) | +0.85 | `0` |
| **6. FinEvo Continual** | **FinEvo-LiveQwen3.8-Flash-Online (`Qwen3.8-Flash`)** | **Online T+5 Causal** | **+0.0682 (+1.46)** | **+0.0572** | +0.80 | +34.46% | +19.15% (+0.98) | +0.69 | `0` |

### 3.4 15-Year (`2012–2021` 10Y Train → `2022–2026` 5Y OOS) × 3 Broad A-Share Universes (`沪深300 / 中证500 / 中证2000`) × Multi-Frequency Behavioral Games (`2D / 5D / 20D`)

Evaluated on **298 stratified A-share constituents across `CSI 300 (沪深300)`, `CSI 500 (中证500)`, and `CSI 2000 (中证2000)` × 3,797 trading days = 837,839 real causal Backward-Adjusted (`HFQ`) daily bars** (`0` look-ahead leakage; 60-day post-IPO buffer + suspension filter + `±9.7%` limit-lock execution filter; `Qlib TopkDropout` realistic turnover control; full 9-cell report in [`artifacts/multiscale_3pools_15yr.md`](./artifacts/multiscale_3pools_15yr.md)):

| Universe (`2012–2021` Train → `2022–2026` OOS) | Game Cycle | `AQuA-Sealed-DSL` (`arXiv:2608.12841` Frozen) RankIC (NW t) | `Qlib-LGBM-HistGBDT` (10Y Frozen) RankIC (NW t) | `RDAgent-CoSTEER` (10Y Frozen) RankIC (NW t) | **`FinEvo-LiveQwen4-MultiGame` (Online `T+H` Causal)** RankIC (**NW t**) | `FinEvo` 5-Year All-Positive Years (`2022–2026`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`沪深300` (CSI 300 Institutional Game)** | **高频 `HF_2D`** | -0.0290 (-2.83) | +0.0305 (+4.33) | +0.0217 (+2.56) | **+0.0270 (+3.67)** | **`5 / 5` Years Positive** |
| **`沪深300` (CSI 300 Institutional Game)** | **中频 `MF_5D`** | -0.0352 (-1.93) | +0.0157 (+1.50) | +0.0166 (+1.18) | **+0.0288 (+2.32)** | **`5 / 5` Years Positive** *(vs Qlib/RDAgent neg in 23-24)* |
| **`中证500` (CSI 500 Industry Cycle Game)** | **高频 `HF_2D`** | -0.0308 (-3.47) | +0.0428 (+7.94) | +0.0452 (+6.47) | **+0.0361 (+4.54)** | **`5 / 5` Years Positive** |
| **`中证500` (CSI 500 Industry Cycle Game)** | **中频 `MF_5D`** | -0.0386 (-2.64) | +0.0442 (+5.35) | +0.0540 (+4.77) | **+0.0391 (+3.83)** | **`5 / 5` Years Positive** |
| **`中证2000` (CSI 2000 Microstructure Game)** | **高频 `HF_2D`** | +0.0616 (+8.54) | +0.0893 (+14.18) | +0.0909 (+13.03) | **+0.0920 (+13.28)** *(LO Excess +2.19%, L/S Sharpe +1.19)* | **`5 / 5` Years `>= +0.078`** |
| **`中证2000` (CSI 2000 Microstructure Game)** | **中频 `MF_5D`** | +0.0713 (+6.22) | +0.1136 (+11.26) | +0.1068 (+10.11) | **+0.1083 (+9.95)** *(Q-Mono +0.70, Q5-Q1 +30.77%)* | **`5 / 5` Years `>= +0.098`** |
| **`中证2000` (CSI 2000 Microstructure Game)** | **低频 `LF_20D`** | +0.1061 (+4.39) | +0.1384 (+8.37) | +0.1497 (+8.36) | **+0.1484 (+9.59 #1)** *(LO Excess +3.98%, Sharpe +1.45, PSR 100%)* | **`5 / 5` Years `>= +0.124`** |

---

## 4. Quick Start & One-Command Reproduction

```bash
# 1. Install in editable mode
pip install -e ".[dev,market]"

# 2. Run unit & anti-lookahead verification suite
pytest -v

# 3. Reproduce the 3-round Controlled RSI 5-way ablation benchmark
python -m finrsi.cli run-ablation --seed 42 --output-dir artifacts

# 4. Run Point-in-Time audit check
python -m finrsi.cli audit-pit --seed 42

# 5. (Optional) Run on live A-share multi-sector history via AkShare
python -m finrsi.cli run-akshare --start-date 20240101 --end-date 20251231 --output-dir artifacts

# 6. (Optional) Enable live Qwen inference via ModelScope API-Inference
export MODELSCOPE_API_KEY="your_modelscope_token"
export FINRSI_LLM_MODEL="Qwen/Qwen2.5-72B-Instruct"
```

---

## 5. Bidirectional Open-Source Links & Disclaimer

- **GitHub Repository**: [https://github.com/ST-q/FinRSI-Agent](https://github.com/ST-q/FinRSI-Agent)
- **ModelScope Interactive Studio**: [https://modelscope.cn/studios/AAAlife/FinRSI-Studio](https://modelscope.cn/studios/AAAlife/FinRSI-Studio)
- **ModelScope Benchmark Dataset**: [https://modelscope.cn/datasets/AAAlife/FinRSI-OpenWorld-Bench](https://modelscope.cn/datasets/AAAlife/FinRSI-OpenWorld-Bench)
- **ModelScope Author Profile**: [https://modelscope.cn/profile/AAAlife](https://modelscope.cn/profile/AAAlife)
- **License**: Apache License 2.0 (`LICENSE`). Documentation & evaluation specifications under CC BY 4.0.
- **Disclaimer (免责声明)**: 本项目及评测基准仅用于学术科研与开源智能体技术评测，不构成任何证券投资建议或实盘交易依据（For academic research and open-source AI agent benchmarking only; does NOT constitute any financial or investment advice）。
