# FinRSI-Agent 3-Round Controlled RSI Ablation Report (Real A-Share 5-Sector 28-Stock Multi-Modal PIT (20240101~20261225))

## 1. Held-Out Test Window Comparison (Frozen Harness, Zero Lookahead)

| Variant | Dir Acc | IC | RankIC | RankIC IR | Sharpe | Ann. Ret | Max DD | Process Score | Avg Tokens | PIT Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static-Baseline** | 50.54% | -0.0220 | **+0.0138** | +0.04 | **+0.67** | +15.56% | 14.90% | 1.0000 | 336 | `0` |
| **Single-Turn-Reflection** | 50.54% | -0.0220 | **+0.0138** | +0.04 | **+0.72** | +17.23% | 14.41% | 1.0000 | 476 | `0` |
| **RSI-Memory-Only** | 46.65% | +0.0076 | **+0.0306** | +0.10 | **+1.07** | +28.24% | 15.28% | 1.0000 | 453 | `0` |
| **RSI-Ungated-NoRollback** | 47.94% | +0.0215 | **-0.0060** | -0.02 | **-0.63** | -18.51% | 23.38% | 1.0000 | 571 | `0` |
| **FinRSI-Full-Gated** | 50.43% | -0.0071 | **+0.0346** | +0.11 | **+0.61** | +12.59% | 16.66% | 1.0000 | 458 | `0` |

## 2. Cross-Regime Generalization Breakdown (Held-Out RankIC / Dir Acc)

| Variant | `bull_growth` | `bear_drawdown` | `sideways_rotation` |
| :--- | :---: | :---: | :---: |
| **Static-Baseline** | +0.0054 (50.5%) | +0.0493 (50.4%) | +0.2040 (51.8%) |
| **Single-Turn-Reflection** | +0.0054 (50.5%) | +0.0493 (50.4%) | +0.2040 (51.8%) |
| **RSI-Memory-Only** | +0.0490 (51.0%) | +0.0868 (46.1%) | +0.0528 (37.5%) |
| **RSI-Ungated-NoRollback** | +0.0180 (47.4%) | -0.0316 (48.2%) | -0.1837 (46.4%) |
| **FinRSI-Full-Gated** | +0.0229 (50.0%) | +0.0470 (50.9%) | +0.1810 (46.4%) |

## 3. Validation-Gated RSI Version Ledger (`FinRSI-Full-Gated`)

| Round | Patch ID | Gate Decision | Val RankIC (Before -> After) | Val Sharpe (Before -> After) | Audit Reason |
| :---: | :--- | :---: | :---: | :---: | :--- |
| R1 | `patch_r1_event_reliability_and_pead` | **ACCEPTED** | +0.0934 -> +0.0933 | +1.36 -> +1.57 | Accepted: composite +0.0173 (RankIC +0.0934->+0.0933, Sharpe +1.36->+1.57) |
| R2 | `patch_r2_rotation_mean_reversion` | **ROLLED_BACK** | +0.0933 -> -0.0303 | +1.57 -> -0.86 | Rolled back automatically: composite delta -0.2960 < +0.0030, worst-regime RankIC dropped by 0.3070 |
| R3 | `patch_r3_bear_reversal_and_vol_calibration` | **ROLLED_BACK** | +0.0933 -> -0.0327 | +1.57 -> -0.97 | Rolled back automatically: composite delta -0.3124 < +0.0030, worst-regime RankIC dropped by 0.3087 |
| R3 | `patch_r3_exploratory_overfit` | **ROLLED_BACK** | +0.0933 -> +0.0419 | +1.57 -> +1.05 | Rolled back automatically: composite delta -0.0683 < +0.0030 |
