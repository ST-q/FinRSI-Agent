# FinRSI-Agent 3-Round Controlled RSI Ablation Report (Real A-Share AkShare 20240101~20251231)

## 1. Held-Out Test Window Comparison (Frozen Harness, Zero Lookahead)

| Variant | Dir Acc | IC | RankIC | RankIC IR | Sharpe | Ann. Ret | Max DD | Process Score | Avg Tokens | PIT Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static-Baseline** | 45.49% | -0.0135 | **-0.0076** | -0.02 | **+0.25** | +2.67% | 5.39% | 0.8000 | 336 | `0` |
| **Single-Turn-Reflection** | 45.49% | -0.0135 | **-0.0076** | -0.02 | **+0.14** | +1.08% | 5.66% | 0.8000 | 476 | `0` |
| **RSI-Memory-Only** | 45.49% | -0.0135 | **-0.0076** | -0.02 | **+0.27** | +2.84% | 5.58% | 0.8000 | 378 | `0` |
| **RSI-Ungated-NoRollback** | 53.12% | +0.0135 | **+0.0076** | +0.02 | **-1.07** | -14.87% | 10.59% | 0.8000 | 564 | `0` |
| **FinRSI-Full-Gated** | 40.28% | +0.0608 | **+0.0857** | +0.23 | **+0.49** | +6.14% | 5.51% | 0.8000 | 378 | `0` |

## 2. Cross-Regime Generalization Breakdown (Held-Out RankIC / Dir Acc)

| Variant | `bull_growth` | `bear_drawdown` | `sideways_rotation` |
| :--- | :---: | :---: | :---: |
| **Static-Baseline** | -0.1331 (39.6%) | +0.0968 (50.0%) | +0.0391 (45.8%) |
| **Single-Turn-Reflection** | -0.1331 (39.6%) | +0.0968 (50.0%) | +0.0391 (45.8%) |
| **RSI-Memory-Only** | -0.1331 (39.6%) | +0.0968 (50.0%) | +0.0391 (45.8%) |
| **RSI-Ungated-NoRollback** | +0.1331 (54.2%) | -0.0935 (50.8%) | -0.0388 (55.6%) |
| **FinRSI-Full-Gated** | +0.1331 (54.2%) | +0.1010 (33.3%) | +0.0643 (33.3%) |

## 3. Validation-Gated RSI Version Ledger (`FinRSI-Full-Gated`)

| Round | Patch ID | Gate Decision | Val RankIC (Before -> After) | Val Sharpe (Before -> After) | Audit Reason |
| :---: | :--- | :---: | :---: | :---: | :--- |
| R1 | `patch_r1_event_reliability_and_pead` | **ROLLED_BACK** | -0.0726 -> -0.0726 | -1.98 -> -1.98 | Rolled back automatically: composite delta +0.0000 < +0.0030 |
| R2 | `patch_r2_rotation_mean_reversion` | **ROLLED_BACK** | -0.0726 -> -0.0715 | -1.98 -> -2.38 | Rolled back automatically: composite delta -0.0140 < +0.0030 |
| R3 | `patch_r3_bear_reversal_and_vol_calibration` | **ROLLED_BACK** | -0.0726 -> -0.0715 | -1.98 -> -2.54 | Rolled back automatically: composite delta -0.0222 < +0.0030 |
| R3 | `patch_r3_exploratory_overfit` | **ACCEPTED** | -0.0726 -> +0.0711 | -1.98 -> +1.42 | Accepted: composite +0.3351 (RankIC -0.0726->+0.0711, Sharpe -1.98->+1.42) |
