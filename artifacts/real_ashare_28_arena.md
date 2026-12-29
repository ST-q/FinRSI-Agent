# FinRSI & FinEvo Comprehensive Quant ML, RD-Agent/Qlib, AQuA & Continual Self-Evolving Arena (Real A-Share 5-Sector 28-Stock Multi-Modal PIT (2024-2026))

## 1. Cross-Sectional Factor Alpha, Sector-Neutral IC, & 5-Quantile Stratification (Offline-Frozen vs Online-Self-Evolving)

| Family | Method / Variant | Deploy Mode | IC | RankIC | RankIC IR | NW t-Stat | Sec-Neutral RankIC | Q-Mono | Q5-Q1 Spread | Qlib Long-Only Excess | Long-Only IR | L/S Sharpe | Sortino | PSR | Max DD | PIT Leakage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Agent Ablation | **Static-Baseline** | Frozen (Offline) | -0.0220 | **+0.0138** | +0.04 | +0.21 | -0.0176 | +0.70 | +43.04% | **+2.88%** | +0.24 | **+0.67** | +1.17 | 70.9% | 14.90% | `0` |
| 1. Agent Ablation | **Single-Turn-Reflection** | Frozen (Offline) | -0.0220 | **+0.0138** | +0.04 | +0.21 | -0.0176 | +0.60 | +40.62% | **+2.68%** | +0.23 | **+0.72** | +1.27 | 72.3% | 14.41% | `0` |
| 1. Agent Ablation | **RSI-Memory-Only** | Frozen (Offline) | +0.0076 | **+0.0306** | +0.10 | +0.58 | -0.0386 | +0.40 | +25.33% | **-11.52%** | -0.16 | **+1.07** | +1.89 | 81.1% | 15.28% | `0` |
| 1. Agent Ablation | **RSI-Ungated-NoRollback** | Frozen (Offline) | +0.0215 | **-0.0060** | -0.02 | -0.09 | +0.0183 | -0.70 | -31.86% | **-34.96%** | -1.51 | **-0.63** | -0.79 | 30.5% | 23.38% | `0` |
| 1. Agent Ablation | **FinRSI-Full-Gated** | Frozen (Offline) | -0.0071 | **+0.0346** | +0.11 | +0.56 | -0.0275 | +0.70 | +32.99% | **-8.84%** | -0.14 | **+0.61** | +1.02 | 68.9% | 16.66% | `0` |
| 2. Qlib ML Zoo | **Qlib-LGBM-HistGBDT** | Frozen (Offline) | -0.0313 | **-0.0254** | -0.12 | -0.67 | +0.0092 | -0.30 | -58.47% | **-28.88%** | -1.63 | **-1.18** | -1.42 | 16.4% | 15.45% | `0` |
| 2. Qlib ML Zoo | **Qlib-MLP-AlphaNet** | Frozen (Offline) | -0.0556 | **-0.0456** | -0.13 | -0.75 | -0.0151 | -0.80 | -15.00% | **-5.49%** | -0.02 | **-0.40** | -0.54 | 37.5% | 24.79% | `0` |
| 2. Qlib ML Zoo | **Qlib-DoubleEnsemble** | Frozen (Offline) | -0.0366 | **-0.0304** | -0.13 | -0.73 | +0.0054 | -0.70 | -32.12% | **-16.86%** | -0.78 | **-0.81** | -1.06 | 25.6% | 15.74% | `0` |
| 3. Symbolic & RD-Agent | **AlphaForge-GP-Symbolic** | Frozen (Offline) | -0.0632 | **-0.0509** | -0.17 | -0.89 | +0.0112 | -0.50 | -69.03% | **-48.76%** | -2.83 | **-2.30** | -2.62 | 4.6% | 31.70% | `0` |
| 3. Symbolic & RD-Agent | **RDAgent-CoSTEER-Loop** | Frozen (Offline) | -0.0528 | **-0.0427** | -0.15 | -0.78 | -0.0214 | -0.70 | -34.39% | **-17.53%** | -0.84 | **-0.87** | -1.05 | 23.2% | 21.96% | `0` |
| 3. Symbolic & RD-Agent | **AQuA-Sealed-DSL-Frozen (arXiv:2608.12841)** | Frozen (Offline) | -0.0338 | **-0.0309** | -0.10 | -0.59 | -0.0535 | +0.10 | +0.50% | **-17.99%** | -0.50 | **-0.61** | -0.82 | 31.2% | 29.07% | `0` |
| 4. FinRSI Statistical | **CS-SparseIC-RSI** | Frozen (Offline) | -0.0491 | **-0.0605** | -0.17 | -0.93 | -0.0640 | -1.00 | -17.97% | **-15.51%** | -0.30 | **-0.61** | -0.86 | 31.7% | 28.01% | `0` |
| 4. FinRSI Statistical | **Recency-Adaptive-RSI** | Frozen (Offline) | -0.0400 | **-0.0236** | -0.08 | -0.43 | -0.0134 | -0.60 | -25.05% | **-28.40%** | -1.21 | **-0.10** | -0.15 | 46.7% | 12.37% | `0` |
| 4. FinRSI Statistical | **Pooled-Ridge-RiskParity-RSI** | Frozen (Offline) | -0.0542 | **-0.0581** | -0.19 | -1.05 | -0.0170 | -0.20 | -34.46% | **-12.07%** | -0.32 | **-0.74** | -1.08 | 28.7% | 24.69% | `0` |
| 4. FinRSI Statistical | **Hypothesis-Tournament-RSI** | Frozen (Offline) | -0.0506 | **-0.0551** | -0.16 | -0.86 | -0.0557 | -0.70 | -22.33% | **-16.08%** | -0.38 | **-0.32** | -0.47 | 40.1% | 26.29% | `0` |
| 5. FinRSI Econ-Grounded (Frozen) | **EconPrior-Constrained-RSI** | Frozen (Offline) | +0.0436 | **+0.0506** | +0.21 | +0.96 | +0.0343 | +0.50 | +47.59% | **+39.92%** | +1.35 | **+1.53** | +3.13 | 90.3% | 18.42% | `0` |
| 5. FinRSI Econ-Grounded (Frozen) | **FinRSI-Monotonic-GBDT** | Frozen (Offline) | +0.0167 | **+0.0277** | +0.12 | +0.67 | +0.0039 | +0.40 | +9.37% | **-12.19%** | -0.57 | **+0.80** | +1.69 | 75.2% | 12.82% | `0` |
| 5. FinRSI Econ-Grounded (Frozen) | **FinRSI-x-RDAgent-Hybrid** | Frozen (Offline) | +0.0297 | **+0.0454** | +0.22 | +0.96 | +0.0073 | +0.70 | +50.04% | **+24.25%** | +1.02 | **+1.33** | +2.46 | 86.3% | 12.49% | `0` |
| 6. FinEvo Continual Market-Adaptive (Ours) | **FinEvo-BehaviorAdaptive-Online** | **Online-Adaptive (T+5 Causal)** | +0.0525 | **+0.0574** | +0.22 | +1.16 | +0.0504 | +0.70 | +49.12% | **+27.94%** | +1.33 | **+1.18** | +1.84 | 82.1% | 14.16% | `0` |
| 6. FinEvo Continual Market-Adaptive (Ours) | **FinEvo-LiveQwen4-35B-Online** | **Online-Adaptive (T+5 Causal)** | +0.0552 | **+0.0570** | +0.24 | +1.20 | +0.0369 | +0.90 | +54.26% | **+30.92%** | +1.46 | **+0.85** | +1.23 | 74.3% | 17.85% | `0` |
| 6. FinEvo Continual Market-Adaptive (Ours) | **FinEvo-LiveQwen3.8-Flash-Online** | **Online-Adaptive (T+5 Causal)** | +0.0633 | **+0.0682** | +0.26 | +1.46 | +0.0572 | +0.80 | +34.46% | **+19.15%** | +0.98 | **+0.69** | +1.00 | 70.4% | 19.15% | `0` |
| 6. FinEvo Continual Market-Adaptive (Ours) | **FinEvo-LiveDeepSeekV4.1-Online** | **Online-Adaptive (T+5 Causal)** | +0.0525 | **+0.0574** | +0.22 | +1.16 | +0.0504 | +0.70 | +49.12% | **+27.94%** | +1.33 | **+1.18** | +1.84 | 82.1% | 14.16% | `0` |
