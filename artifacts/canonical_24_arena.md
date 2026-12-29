# FinRSI & FinEvo Comprehensive Quant ML, RD-Agent/Qlib, AQuA & Continual Self-Evolving Arena (Canonical 4-Sector 24-Stock Multi-Regime PIT (Seed=42))

## 1. Cross-Sectional Factor Alpha, Sector-Neutral IC, & 5-Quantile Stratification (Offline-Frozen vs Online-Self-Evolving)

| Family | Method / Variant | Deploy Mode | IC | RankIC | RankIC IR | NW t-Stat | Sec-Neutral RankIC | Q-Mono | Q5-Q1 Spread | Qlib Long-Only Excess | Long-Only IR | L/S Sharpe | Sortino | PSR | Max DD | PIT Leakage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Agent Ablation | **Static-Baseline** | Frozen (Offline) | -0.0555 | **-0.0393** | -0.14 | -0.37 | -0.0471 | -0.30 | -43.98% | **-40.32%** | -3.35 | **-1.91** | -2.26 | 18.8% | 11.99% | `0` |
| 1. Agent Ablation | **Single-Turn-Reflection** | Frozen (Offline) | -0.0459 | **-0.0355** | -0.12 | -0.34 | -0.0372 | -0.60 | -50.70% | **-36.84%** | -3.12 | **-2.23** | -2.59 | 16.0% | 11.84% | `0` |
| 1. Agent Ablation | **RSI-Memory-Only** | Frozen (Offline) | +0.1462 | **+0.1563** | +0.55 | +1.87 | +0.1257 | +0.60 | +106.78% | **+53.32%** | +3.35 | **+4.28** | +14.67 | 98.1% | 1.93% | `0` |
| 1. Agent Ablation | **RSI-Ungated-NoRollback** | Frozen (Offline) | +0.1981 | **+0.1633** | +0.47 | +1.49 | +0.1809 | +0.90 | +51.99% | **+0.35%** | +0.09 | **+1.69** | +2.50 | 75.0% | 5.53% | `0` |
| 1. Agent Ablation | **FinRSI-Full-Gated** | Frozen (Offline) | +0.2301 | **+0.2254** | +0.76 | +2.98 | +0.2264 | +0.80 | +80.14% | **+32.05%** | +2.26 | **+2.99** | +5.50 | 87.5% | 3.09% | `0` |
| 2. Qlib ML Zoo | **Qlib-LGBM-HistGBDT** | Frozen (Offline) | +0.1293 | **+0.1468** | +0.79 | +3.06 | +0.1036 | +0.30 | +22.23% | **-19.61%** | -1.80 | **+1.89** | +3.42 | 80.2% | 1.47% | `0` |
| 2. Qlib ML Zoo | **Qlib-MLP-AlphaNet** | Frozen (Offline) | +0.2114 | **+0.2114** | +1.11 | +3.23 | +0.2097 | +1.00 | +90.85% | **+38.46%** | +2.65 | **+5.03** | +9.84 | 93.5% | 2.34% | `0` |
| 2. Qlib ML Zoo | **Qlib-DoubleEnsemble** | Frozen (Offline) | +0.1223 | **+0.1349** | +0.84 | +2.86 | +0.0861 | +0.90 | +51.32% | **+13.68%** | +1.27 | **+3.10** | +8.35 | 93.8% | 1.20% | `0` |
| 3. Symbolic & RD-Agent | **AlphaForge-GP-Symbolic** | Frozen (Offline) | +0.2460 | **+0.2381** | +1.20 | +3.85 | +0.2122 | +0.90 | +131.65% | **+95.67%** | +6.65 | **+4.44** | +12.00 | 97.0% | 1.87% | `0` |
| 3. Symbolic & RD-Agent | **RDAgent-CoSTEER-Loop** | Frozen (Offline) | +0.3220 | **+0.3169** | +1.37 | +5.20 | +0.3189 | +1.00 | +155.57% | **+94.07%** | +5.13 | **+10.73** | +683.15 | 100.0% | 0.06% | `0` |
| 3. Symbolic & RD-Agent | **AQuA-Sealed-DSL-Frozen (arXiv:2608.12841)** | Frozen (Offline) | +0.1671 | **+0.1699** | +0.52 | +1.65 | +0.1800 | +0.90 | +58.85% | **+16.40%** | +1.22 | **+2.37** | +3.68 | 81.8% | 6.08% | `0` |
| 4. FinRSI Statistical | **CS-SparseIC-RSI** | Frozen (Offline) | +0.1121 | **+0.0994** | +0.45 | +1.50 | +0.1002 | +0.90 | +39.25% | **+3.59%** | +0.39 | **+1.83** | +3.43 | 80.8% | 3.98% | `0` |
| 4. FinRSI Statistical | **Recency-Adaptive-RSI** | Frozen (Offline) | +0.1175 | **+0.0786** | +0.39 | +1.24 | +0.0959 | +0.40 | +59.14% | **+22.29%** | +1.90 | **+3.98** | +10.93 | 96.6% | 1.74% | `0` |
| 4. FinRSI Statistical | **Pooled-Ridge-RiskParity-RSI** | Frozen (Offline) | +0.2938 | **+0.2919** | +1.44 | +6.05 | +0.3039 | +1.00 | +129.18% | **+74.49%** | +5.40 | **+7.02** | +25.89 | 99.4% | 1.02% | `0` |
| 4. FinRSI Statistical | **Hypothesis-Tournament-RSI** | Frozen (Offline) | +0.2846 | **+0.2809** | +1.26 | +4.59 | +0.2973 | +0.90 | +74.89% | **+23.29%** | +1.76 | **+5.41** | +13.37 | 97.1% | 1.58% | `0` |
| 5. FinRSI Econ-Grounded (Frozen) | **EconPrior-Constrained-RSI** | Frozen (Offline) | +0.1631 | **+0.1420** | +0.59 | +2.70 | +0.1657 | +0.70 | +45.58% | **+7.77%** | +0.77 | **+2.73** | +7.03 | 91.5% | 2.24% | `0` |
| 5. FinRSI Econ-Grounded (Frozen) | **FinRSI-Monotonic-GBDT** | Frozen (Offline) | +0.2390 | **+0.2406** | +1.10 | +5.11 | +0.2443 | +1.00 | +88.84% | **+42.46%** | +3.62 | **+6.51** | +48.88 | 100.0% | 0.40% | `0` |
| 5. FinRSI Econ-Grounded (Frozen) | **FinRSI-x-RDAgent-Hybrid** | Frozen (Offline) | +0.2224 | **+0.2260** | +1.00 | +5.06 | +0.2260 | +0.90 | +81.83% | **+31.10%** | +2.28 | **+6.27** | +15.95 | 97.6% | 1.44% | `0` |
| 6. FinEvo Continual Market-Adaptive (Ours) | **FinEvo-BehaviorAdaptive-Online** | **Online-Adaptive (T+5 Causal)** | +0.2300 | **+0.2381** | +0.82 | +2.93 | +0.2612 | +0.90 | +69.90% | **+18.90%** | +1.39 | **+2.68** | +8.15 | 93.1% | 2.24% | `0` |
| 6. FinEvo Continual Market-Adaptive (Ours) | **FinEvo-LiveQwen4-35B-Online** | **Online-Adaptive (T+5 Causal)** | +0.2299 | **+0.2325** | +0.87 | +3.01 | +0.2413 | +0.70 | +60.00% | **+10.69%** | +0.79 | **+2.96** | +9.03 | 94.4% | 2.22% | `0` |
