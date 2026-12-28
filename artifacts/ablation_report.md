# FinRSI-Agent 3-Round Controlled RSI Ablation Report (Seed=42)

## 1. Held-Out Test Window Comparison (Frozen Harness, Zero Lookahead)

| Variant | Dir Acc | IC | RankIC | RankIC IR | Sharpe | Ann. Ret | Max DD | Process Score | Avg Tokens | PIT Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static-Baseline** | 47.92% | -0.0555 | **-0.0393** | -0.14 | **-1.91** | -23.95% | 11.99% | 1.0000 | 336 | `0` |
| **Single-Turn-Reflection** | 47.92% | -0.0459 | **-0.0355** | -0.12 | **-2.23** | -26.08% | 11.84% | 1.0000 | 476 | `0` |
| **RSI-Memory-Only** | 47.57% | +0.1462 | **+0.1563** | +0.55 | **+4.28** | +64.41% | 1.93% | 1.0000 | 455 | `0` |
| **RSI-Ungated-NoRollback** | 53.12% | +0.1981 | **+0.1633** | +0.47 | **+1.69** | +23.98% | 5.53% | 1.0000 | 573 | `0` |
| **FinRSI-Full-Gated** | 57.99% | +0.2301 | **+0.2254** | +0.76 | **+2.99** | +41.11% | 3.09% | 1.0000 | 517 | `0` |

## 2. Cross-Regime Generalization Breakdown (Held-Out RankIC / Dir Acc)

| Variant | `bull_growth` | `bear_drawdown` | `sideways_rotation` |
| :--- | :---: | :---: | :---: |
| **Static-Baseline** | +0.2239 (56.2%) | -0.2792 (37.5%) | -0.1476 (50.0%) |
| **Single-Turn-Reflection** | +0.2284 (56.2%) | -0.2773 (37.5%) | -0.1399 (50.0%) |
| **RSI-Memory-Only** | +0.3698 (52.1%) | +0.0764 (39.6%) | -0.0407 (51.0%) |
| **RSI-Ungated-NoRollback** | -0.0896 (45.8%) | +0.3734 (62.5%) | +0.2890 (51.0%) |
| **FinRSI-Full-Gated** | +0.2227 (52.1%) | +0.4804 (65.6%) | +0.0562 (56.2%) |

## 3. Validation-Gated RSI Version Ledger (`FinRSI-Full-Gated`)

| Round | Patch ID | Gate Decision | Val RankIC (Before -> After) | Val Sharpe (Before -> After) | Audit Reason |
| :---: | :--- | :---: | :---: | :---: | :--- |
| R1 | `patch_r1_event_reliability_and_pead` | **ACCEPTED** | -0.1440 -> +0.0327 | -0.98 -> +2.37 | Accepted: composite +0.3492 (RankIC -0.1440->+0.0327, Sharpe -0.98->+2.37) |
| R2 | `patch_r2_rotation_mean_reversion` | **ACCEPTED** | +0.0327 -> +0.2061 | +2.37 -> +6.62 | Accepted: composite +0.1808 (RankIC +0.0327->+0.2061, Sharpe +2.37->+6.62) |
| R3 | `patch_r3_bear_reversal_and_vol_calibration` | **ROLLED_BACK** | +0.2061 -> +0.2255 | +6.62 -> +3.93 | Rolled back automatically: composite delta -0.0235 < +0.0030 |
| R3 | `patch_r3_exploratory_overfit` | **ROLLED_BACK** | +0.2061 -> +0.1806 | +6.62 -> -0.72 | Rolled back automatically: composite delta -0.3368 < +0.0030, worst-regime RankIC dropped by 0.1730 |
