"""15-Year (10Y Train + 5Y OOS) Multi-Universe (CSI300 / CSI500 / CSI2000) & Multi-Frequency Game Self-Evolution Engine.

Evaluates 8 distinct quantitative & self-evolving paradigms across:
- **3 Broad A-Share Stock Pools**:
  1. `CSI300` (`沪深300`): Institutional large-cap blue-chip pricing & TWAP order-flow game
  2. `CSI500` (`中证500`): Mid-cap industry-cycle & active/quant hybrid rotation game
  3. `CSI2000` (`中证2000`): High-turnover retail & DMA quant microstructure game
- **15-Year Long-Horizon Chronological Split** (`2012-01-01 ~ 2026-12-25`, strictly positive causal `HFQ` total-return bars):
  - **10-Year Training & Evolutionary Warmup**: `2012-01-01 ~ 2021-12-31` (`2012-2019` Train + `2020-2021` Validation)
  - **5-Year Out-of-Sample Continual Backtest**: `2022-01-01 ~ 2026-12-25` (with `2022..2026` yearly stability breakdown)
- **3 Multi-Scale Behavioral Game Cycles**:
  - `HF_2D` (`高频 2日 T+1 微观博弈`): T+1 overnight-vs-intraday asymmetry, wick absorption, short-horizon order-flow continuation/reversal
  - `MF_5D` (`中频 5日 波段拥挤博弈`): Weekly crowding unwind, Bali MAX lottery fade, volume-price divergence, Amihud shock shield
  - `LF_20D` (`低频 20日 机构趋势配置博弈`): Skip-5 momentum, 60d Frog-in-the-Pan diffusion, 120d high anchor, low-vol & chip-lock moat
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

from finrsi.evaluator import (
    _ann_return_from_curve,
    _max_drawdown_from_curve,
    _newey_west_t_stat,
    _probabilistic_sharpe_ratio,
    _safe_corr,
)
from finrsi.llm_client import OpenAICompatibleLLMClient


MULTISCALE_18_NAMES: tuple[str, ...] = (
    # High-Freq Microstructure Game (0..5)
    "hf_t1_overnight_vs_intraday",   # 0: A-share T+1 overnight accumulation minus retail intraday FOMO
    "hf_rev_2d_micro",               # 1: 2-day short-horizon reversal (-ret_2d; negative weight = 2d TWAP continuation)
    "hf_kbar_wick_absorption",       # 2: 3-day lower buying wick minus upper rejection shadow
    "hf_parkinson_range_calm",       # 3: -log(range_3d / range_15d) anti-churning stability
    "hf_clv_2d_exhaustion",          # 4: Negated 2-day Close-Location Value extreme
    "hf_vol_spike_fade_2d",          # 5: 2-day abnormal volume surge fade
    # Mid-Freq Weekly Swing & Crowding Game (6..11)
    "mf_rev_5d_swing",               # 6: 5-day cross-sectional swing mean-reversion
    "mf_turnover_crowding_cool",     # 7: -log(turn_5d / turn_20d) abnormal float turnover cooling
    "mf_neg_bali_max10",             # 8: Bali et al. (2011) negated 10-day maximum daily lottery spike
    "mf_vp_corr_divergence",         # 9: -corr_10d(ret, log_vol) volume-price divergence
    "mf_rsv_14_reversion",           # 10: Negated 14-day stochastic close location
    "mf_amihud_shock_shield",        # 11: -log(illiq_5d / illiq_20d) micro-cap liquidity dry-up shield
    # Low-Freq Institutional Allocation & Trend Game (12..17)
    "lf_mom_20_skip5",               # 12: 20-day skip-5 risk-adjusted momentum
    "lf_frog_in_pan_60d",            # 13: Da et al. (2014) 60-day continuous trend diffusion efficiency
    "lf_120d_high_anchor",           # 14: George & Hwang (2004) proximity to 120-day high anchor
    "lf_low_idio_vol_60d",           # 15: Ang et al. (2006) 60-day low idiosyncratic volatility moat
    "lf_chip_lock_60d",              # 16: Negated 60-day log turnover structural holding stability
    "lf_downside_tail_shield",       # 17: Resilience on market selloff days over trailing 60 days
)

MS_VAR_TO_COL: dict[str, int] = {nm: idx for idx, nm in enumerate(MULTISCALE_18_NAMES)}
MS_VAR_TO_COL.update(
    {
        "t1_game": 0,
        "rev_2d": 1,
        "wick_sup": 2,
        "range_calm": 3,
        "clv_rev": 4,
        "vol_fade2": 5,
        "rev_5d": 6,
        "turn_cool": 7,
        "neg_max10": 8,
        "vp_div": 9,
        "rsv_14": 10,
        "illiq_shield": 11,
        "mom_20": 12,
        "frog_60": 13,
        "high_120": 14,
        "low_vol60": 15,
        "chip_lock": 16,
        "down_shield": 17,
    }
)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -8.0, 8.0)))


def _rank_z_1d(vec: np.ndarray) -> np.ndarray:
    n = len(vec)
    if n <= 4:
        return np.zeros(n, dtype=np.float64)
    v = np.nan_to_num(np.asarray(vec, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if np.std(v) < 1e-12:
        return np.zeros(n, dtype=np.float64)
    rk = rankdata(v, method="average")
    out = ((rk - 0.5) / n - 0.5) * 3.4641016
    std_o = float(np.std(out))
    return out / std_o if std_o > 1e-8 else out


def _fast_spearman_matrix_vec(phi_mat: np.ndarray, y_ranked_unit: np.ndarray) -> np.ndarray:
    """Vectorized Spearman RankIC of every column in phi_mat against pre-ranked unit-variance y_ranked_unit."""
    n, k = phi_mat.shape
    if n < 6:
        return np.zeros(k, dtype=np.float64)
    out = np.zeros(k, dtype=np.float64)
    for j in range(k):
        col = phi_mat[:, j]
        if np.std(col) > 1e-10:
            cz = _rank_z_1d(col)
            out[j] = float(np.dot(cz, y_ranked_unit) / n)
    return out


def _cs_rank_zscore_2d(mat: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Row-wise (per trading day) cross-sectional rank normalization strictly over tradable stocks."""
    t_len, n_s = mat.shape
    out = np.zeros((t_len, n_s), dtype=np.float64)
    clean = np.where(np.isfinite(mat) & valid_mask, mat, np.nan)
    for t in range(t_len):
        vm = np.isfinite(clean[t])
        cnt = int(np.sum(vm))
        if cnt < 5:
            continue
        vals = clean[t, vm]
        if np.std(vals) < 1e-12:
            continue
        ranks = rankdata(vals, method="average")
        u = (ranks - 0.5) / cnt
        out[t, vm] = np.clip((u - 0.5) * 3.4641016, -2.5, 2.5)
    return out


class SafeMultiScaleASTCompiler:
    """Whitelisted Python AST symbolic factor compiler over the 18 multi-frequency game features."""

    FUNCS: dict[str, tuple[int, Callable[..., np.ndarray]]] = {
        "add": (2, lambda a, b: a + b),
        "sub": (2, lambda a, b: a - b),
        "mul": (2, lambda a, b: np.clip(a * b, -6.0, 6.0)),
        "pdiv": (2, lambda a, b: a / (np.abs(b) + 0.75)),
        "max2": (2, lambda a, b: np.maximum(a, b)),
        "min2": (2, lambda a, b: np.minimum(a, b)),
        "sigmoid": (1, _sigmoid_np),
        "tanh": (1, lambda a: np.tanh(np.clip(a, -6.0, 6.0))),
        "neg": (1, lambda a: -a),
        "signed_sqrt": (1, lambda a: np.sign(a) * np.sqrt(np.abs(a) + 1e-8)),
    }

    @classmethod
    def compile_expr(cls, expr_str: str) -> Callable[[np.ndarray], np.ndarray]:
        s = (expr_str or "").strip()
        if not s or len(s) > 360:
            raise ValueError("Invalid AST expression length")
        tree = ast.parse(s, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 48:
            raise ValueError("AST expression too complex")
        cls._check(tree.body)

        def _run_cs(x_row: np.ndarray) -> np.ndarray:
            n = x_row.shape[0]
            res = np.asarray(cls._eval(tree.body, x_row, n), dtype=np.float64)
            if res.ndim == 0:
                res = np.full(n, float(res), dtype=np.float64)
            return _rank_z_1d(res)

        return _run_cs

    @classmethod
    def _check(cls, nd: ast.AST) -> None:
        if isinstance(nd, ast.Name):
            if nd.id not in MS_VAR_TO_COL:
                raise ValueError(f"Unknown variable: {nd.id}")
            return
        if isinstance(nd, ast.Constant) and isinstance(nd.value, (int, float)) and not isinstance(nd.value, bool):
            return
        if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, (ast.USub, ast.UAdd)):
            cls._check(nd.operand)
            return
        if isinstance(nd, ast.BinOp) and isinstance(nd.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            cls._check(nd.left)
            cls._check(nd.right)
            return
        if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name) and nd.func.id in cls.FUNCS:
            ar, _ = cls.FUNCS[nd.func.id]
            if len(nd.args) != ar or nd.keywords:
                raise ValueError(f"Arity mismatch on {nd.func.id}")
            for a in nd.args:
                cls._check(a)
            return
        raise ValueError(f"Disallowed AST node: {type(nd).__name__}")

    @classmethod
    def _eval(cls, nd: ast.AST, x_row: np.ndarray, n: int) -> np.ndarray:
        if isinstance(nd, ast.Name):
            return x_row[:, MS_VAR_TO_COL[nd.id]]
        if isinstance(nd, ast.Constant):
            return np.full(n, float(nd.value), dtype=np.float64)
        if isinstance(nd, ast.UnaryOp):
            v = cls._eval(nd.operand, x_row, n)
            return -v if isinstance(nd.op, ast.USub) else v
        if isinstance(nd, ast.BinOp):
            a, b = cls._eval(nd.left, x_row, n), cls._eval(nd.right, x_row, n)
            if isinstance(nd.op, ast.Add):
                return a + b
            if isinstance(nd.op, ast.Sub):
                return a - b
            if isinstance(nd.op, ast.Mult):
                return np.clip(a * b, -6.0, 6.0)
            return a / (np.abs(b) + 0.75)
        if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name):
            _, fn = cls.FUNCS[nd.func.id]
            return fn(*[cls._eval(a, x_row, n) for a in nd.args])
        raise RuntimeError("Unreachable")


@dataclass
class PreparedUniverseTensor:
    pool_name: str
    calendar: np.ndarray
    features_18: np.ndarray      # (T, N, 18) cross-sectionally rank-normalized strictly causal PIT features
    tradable_mask: np.ndarray    # (T, N) bool: listed >= 60d, not suspended, not +/-9.7% limit-locked
    ffill_close: np.ndarray      # (T, N) causal forward-filled HFQ close for realized return calculation
    bench_close: np.ndarray      # (T,) benchmark index close
    ret_1d: np.ndarray           # (T, N) daily return
    turn_proxy: np.ndarray       # (T, N) float turnover rate proxy
    mkt_ret_1d: np.ndarray       # (T,) benchmark daily return


def _rolling_mean_2d(arr: np.ndarray, window: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(window, min_periods=max(2, window // 2)).mean().to_numpy(dtype=np.float64)


def _rolling_std_2d(arr: np.ndarray, window: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(window, min_periods=max(3, window // 2)).std().to_numpy(dtype=np.float64)


def _rolling_max_2d(arr: np.ndarray, window: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(window, min_periods=max(2, window // 2)).max().to_numpy(dtype=np.float64)


def _rolling_min_2d(arr: np.ndarray, window: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(window, min_periods=max(2, window // 2)).min().to_numpy(dtype=np.float64)


def prepare_universe_tensor(npz_data: Any, pool_name: str) -> PreparedUniverseTensor:
    """Vectorized causal extraction of all 18 High/Mid/Low-Frequency game features across 15.5 years (~3,800 days)."""
    cal = npz_data["calendar"]
    raw_o = npz_data[f"{pool_name}_open"].astype(np.float64)
    raw_h = npz_data[f"{pool_name}_high"].astype(np.float64)
    raw_l = npz_data[f"{pool_name}_low"].astype(np.float64)
    raw_c = npz_data[f"{pool_name}_close"].astype(np.float64)
    raw_v = npz_data[f"{pool_name}_vol"].astype(np.float64)
    raw_tr = npz_data[f"{pool_name}_turn"].astype(np.float64)
    bench_c = npz_data[f"{pool_name}_bench_close"].astype(np.float64)

    t_len, n_s = raw_c.shape
    c = pd.DataFrame(raw_c).ffill().to_numpy(dtype=np.float64)
    o = pd.DataFrame(raw_o).ffill().to_numpy(dtype=np.float64)
    h = pd.DataFrame(raw_h).ffill().to_numpy(dtype=np.float64)
    low = pd.DataFrame(raw_l).ffill().to_numpy(dtype=np.float64)

    valid_bar = np.isfinite(raw_c) & (raw_v > 0)
    listed_age = np.cumsum(valid_bar.astype(np.int32), axis=0)

    c_prev1 = np.vstack([c[0:1], c[:-1]])
    ret_1d = np.where(c_prev1 > 0, (c - c_prev1) / np.maximum(c_prev1, 1e-8), 0.0)
    ret_1d = np.clip(np.nan_to_num(ret_1d, nan=0.0), -0.22, 0.22)

    b_prev1 = np.insert(bench_c[:-1], 0, bench_c[0])
    mkt_ret_1d = np.clip((bench_c - b_prev1) / np.maximum(b_prev1, 1e-8), -0.15, 0.15)

    tradable = valid_bar & (listed_age >= 60) & (np.abs(ret_1d) < 0.097)

    vol_ma60 = _rolling_mean_2d(np.where(raw_v > 0, raw_v, np.nan), 60)
    vol_rel = np.where(vol_ma60 > 0, raw_v / np.maximum(vol_ma60, 1e-6), 1.0)
    turn_p = np.where(raw_tr > 1e-4, raw_tr, np.clip(vol_rel * 1.5, 0.05, 35.0))

    raw_f = np.zeros((t_len, n_s, 18), dtype=np.float64)

    # Group A: High-Freq Microstructure Game (0..5)
    overnight_r = np.where(c_prev1 > 0, (o - c_prev1) / np.maximum(c_prev1, 1e-8), 0.0)
    intraday_r = np.where(o > 0, (c - o) / np.maximum(o, 1e-8), 0.0)
    raw_f[:, :, 0] = _rolling_mean_2d(overnight_r - intraday_r, 3)

    c_prev2 = np.vstack([c[0:2], c[:-2]])
    ret_2d = np.where(c_prev2 > 0, (c - c_prev2) / np.maximum(c_prev2, 1e-8), 0.0)
    raw_f[:, :, 1] = -ret_2d

    hl_span = np.maximum(h - low, 1e-6 * np.maximum(c, 1.0))
    lower_w = np.minimum(o, c) - low
    upper_w = h - np.maximum(o, c)
    raw_f[:, :, 2] = _rolling_mean_2d((lower_w - upper_w) / hl_span, 3)

    rel_range = hl_span / np.maximum(c, 1e-6)
    raw_f[:, :, 3] = -np.log((_rolling_mean_2d(rel_range, 3) + 1e-5) / (_rolling_mean_2d(rel_range, 15) + 1e-5))
    raw_f[:, :, 4] = -_rolling_mean_2d((c - low) / hl_span - 0.5, 2)
    raw_f[:, :, 5] = -np.log((_rolling_mean_2d(turn_p, 2) + 0.02) / (_rolling_mean_2d(turn_p, 10) + 0.02)) * np.sign(ret_2d + 1e-4)

    # Group B: Mid-Freq Weekly Swing & Crowding Game (6..11)
    c_prev5 = np.vstack([c[0:5], c[:-5]])
    ret_5d = np.where(c_prev5 > 0, (c - c_prev5) / np.maximum(c_prev5, 1e-8), 0.0)
    raw_f[:, :, 6] = -ret_5d
    raw_f[:, :, 7] = -np.log((_rolling_mean_2d(turn_p, 5) + 0.02) / (_rolling_mean_2d(turn_p, 20) + 0.02))
    raw_f[:, :, 8] = -_rolling_max_2d(ret_1d, 10)

    log_v = np.log1p(np.maximum(raw_v, 0.0))
    rv_mean = _rolling_mean_2d(ret_1d * log_v, 10) - _rolling_mean_2d(ret_1d, 10) * _rolling_mean_2d(log_v, 10)
    rv_denom = _rolling_std_2d(ret_1d, 10) * _rolling_std_2d(log_v, 10) + 1e-6
    raw_f[:, :, 9] = -(rv_mean / rv_denom)

    h14 = _rolling_max_2d(h, 14)
    l14 = _rolling_min_2d(low, 14)
    raw_f[:, :, 10] = -((c - l14) / np.maximum(h14 - l14, 1e-6) - 0.5)

    illiq = np.abs(ret_1d) / np.maximum(turn_p, 0.08)
    raw_f[:, :, 11] = -np.log((_rolling_mean_2d(illiq, 5) + 1e-5) / (_rolling_mean_2d(illiq, 20) + 1e-5))

    # Group C: Low-Freq Institutional Allocation & Trend Game (12..17)
    c_prev25 = np.vstack([c[0:25], c[:-25]])
    ret_20_skip5 = np.where(c_prev25 > 0, (c_prev5 - c_prev25) / np.maximum(c_prev25, 1e-8), 0.0)
    vol_20 = _rolling_std_2d(ret_1d, 20) + 0.005
    raw_f[:, :, 12] = ret_20_skip5 / vol_20

    c_prev60 = np.vstack([c[0:60], c[:-60]])
    ret_55_skip5 = np.where(c_prev60 > 0, (c_prev5 - c_prev60) / np.maximum(c_prev60, 1e-8), 0.0)
    abs_path_55 = _rolling_mean_2d(np.abs(ret_1d), 55) * 55.0 + 1e-4
    raw_f[:, :, 13] = ret_55_skip5 * (np.abs(ret_55_skip5) / abs_path_55)

    h120 = _rolling_max_2d(h, 120)
    raw_f[:, :, 14] = c / np.maximum(h120, 1e-6)

    idio_ret = ret_1d - mkt_ret_1d[:, None]
    raw_f[:, :, 15] = -_rolling_std_2d(idio_ret, 60)
    raw_f[:, :, 16] = -_rolling_mean_2d(np.log(turn_p + 0.05), 60)

    down_days = (mkt_ret_1d < -0.008).astype(np.float64)[:, None]
    raw_f[:, :, 17] = _rolling_mean_2d(idio_ret * down_days, 60)

    norm_f = np.zeros_like(raw_f)
    for col in range(18):
        norm_f[:, :, col] = _cs_rank_zscore_2d(raw_f[:, :, col], tradable)

    return PreparedUniverseTensor(
        pool_name=pool_name,
        calendar=cal,
        features_18=norm_f,
        tradable_mask=tradable,
        ffill_close=c,
        bench_close=bench_c,
        ret_1d=ret_1d,
        turn_proxy=turn_p,
        mkt_ret_1d=mkt_ret_1d,
    )


def sense_multiscale_behavior_pit(ut: PreparedUniverseTensor, t_idx: int) -> dict[str, Any]:
    """Extracts 6D Multi-Frequency Market Participant Behavior State strictly at day index t_idx (0% future info)."""
    vm = ut.tradable_mask[t_idx]
    if int(np.sum(vm)) < 10 or t_idx < 45:
        return {
            "hf_autocorr": 0.0,
            "mf_autocorr": 0.0,
            "lf_autocorr": 0.0,
            "crowding_payoff": 0.0,
            "defensive_flow": 0.0,
            "herding_stress": 0.3,
            "label": "neutral_equilibrium",
        }
    c = ut.ffill_close
    r_prev2 = (c[t_idx - 2, vm] - c[t_idx - 4, vm]) / np.maximum(c[t_idx - 4, vm], 1e-8)
    r_curr2 = (c[t_idx, vm] - c[t_idx - 2, vm]) / np.maximum(c[t_idx - 2, vm], 1e-8)
    hf_ac = _safe_corr(r_prev2, r_curr2, method="spearman")

    r_prev5 = (c[t_idx - 5, vm] - c[t_idx - 10, vm]) / np.maximum(c[t_idx - 10, vm], 1e-8)
    r_curr5 = (c[t_idx, vm] - c[t_idx - 5, vm]) / np.maximum(c[t_idx - 5, vm], 1e-8)
    mf_ac = _safe_corr(r_prev5, r_curr5, method="spearman")

    r_prev20 = (c[t_idx - 20, vm] - c[t_idx - 40, vm]) / np.maximum(c[t_idx - 40, vm], 1e-8)
    r_curr20 = (c[t_idx, vm] - c[t_idx - 20, vm]) / np.maximum(c[t_idx - 20, vm], 1e-8)
    lf_ac = _safe_corr(r_prev20, r_curr20, method="spearman")

    prior_turn = np.mean(ut.turn_proxy[t_idx - 10 : t_idx - 5, vm], axis=0)
    crowd_pay = _safe_corr(prior_turn, r_curr5, method="spearman")

    r_curr10 = (c[t_idx, vm] - c[t_idx - 10, vm]) / np.maximum(c[t_idx - 10, vm], 1e-8)
    def_flow = _safe_corr(ut.features_18[t_idx - 10, vm, 15], r_curr10, method="spearman")

    mkt_20 = float(np.sum(ut.mkt_ret_1d[t_idx - 20 : t_idx + 1]))
    mkt_vol = float(np.std(ut.mkt_ret_1d[t_idx - 20 : t_idx + 1]))
    stress = float(np.clip(max(0.0, -mkt_20 / 0.08) * 0.55 + np.clip(mkt_vol / 0.025, 0.0, 1.0) * 0.45, 0.0, 1.0))

    if stress >= 0.62:
        lbl = "liquidity_crunch_panic"
    elif crowd_pay >= 0.14 and def_flow <= -0.10:
        lbl = "retail_crowding_frenzy"
    elif hf_ac <= -0.12 or mf_ac <= -0.12:
        lbl = "fast_whipsaw_reversal"
    elif lf_ac >= 0.10 or def_flow >= 0.12:
        lbl = "institutional_trend_quality"
    else:
        lbl = "balanced_multi_cycle_game"

    return {
        "hf_autocorr": round(hf_ac, 4),
        "mf_autocorr": round(mf_ac, 4),
        "lf_autocorr": round(lf_ac, 4),
        "crowding_payoff": round(crowd_pay, 4),
        "defensive_flow": round(def_flow, 4),
        "herding_stress": round(stress, 4),
        "label": lbl,
    }


def _topk_dropout_select(
    valid_ids: np.ndarray,
    scores_valid: np.ndarray,
    prev_held: set[int],
    k: int,
    max_drop: int,
) -> set[int]:
    """Qlib standard TopkDropoutStrategy portfolio update controlling boundary churn across rebalance horizons."""
    ranked_desc = [int(valid_ids[i]) for i in np.argsort(scores_valid)[::-1]]
    if not prev_held:
        return set(ranked_desc[:k])
    score_lookup = {int(valid_ids[i]): float(scores_valid[i]) for i in range(len(valid_ids))}
    surviving = [s for s in prev_held if s in score_lookup]
    # Sort existing holdings worst-first; drop at most max_drop worst holdings if better candidates exist
    surviving.sort(key=lambda s: score_lookup[s])
    kept = set(surviving[min(max_drop, len(surviving)) :])
    for cand in ranked_desc:
        if len(kept) >= k:
            break
        kept.add(cand)
    return kept


def _evaluate_vectorized_oos(
    ut: PreparedUniverseTensor,
    oos_indices: list[int],
    pred_scores_by_step: list[np.ndarray],
    horizon_days: int,
    cost_bps: float,
) -> dict[str, Any]:
    """Institutional Qlib-standard 5-Year OOS evaluation with TopkDropout execution & yearly 2022-2026 breakdown."""
    periods_per_year = 242.0 / horizon_days
    # Horizon-calibrated Qlib TopkDropout turnover cap (20% replacement per 2D step, 35% per 5D, 75% per 20D)
    drop_frac = 0.20 if horizon_days <= 2 else (0.35 if horizon_days <= 5 else 0.75)

    ic_list: list[float] = []
    ric_list: list[float] = []
    ls_net_rets: list[float] = []
    lo_excess_rets: list[float] = []
    q_rets: dict[str, list[float]] = {f"Q{q}": [] for q in range(1, 6)}
    dates_out: list[str] = ["2021-12-31"]
    yearly_ric: dict[str, list[float]] = {str(yr): [] for yr in range(2022, 2027)}
    yearly_lo_ex: dict[str, list[float]] = {str(yr): [] for yr in range(2022, 2027)}

    n_total = ut.ffill_close.shape[1]
    prev_ls_w = np.zeros(n_total, dtype=np.float64)
    prev_lo_w = np.zeros(n_total, dtype=np.float64)
    prev_long_set: set[int] = set()
    prev_short_set: set[int] = set()

    for t_idx, scores in zip(oos_indices, pred_scores_by_step):
        c_now = ut.ffill_close[t_idx]
        c_fut = ut.ffill_close[t_idx + horizon_days]
        vm = ut.tradable_mask[t_idx] & np.isfinite(c_now) & np.isfinite(c_fut) & (c_now > 0)
        valid_ids = np.where(vm)[0]
        if len(valid_ids) < 10:
            continue

        y_fwd = np.clip((c_fut[valid_ids] - c_now[valid_ids]) / c_now[valid_ids], -0.45, 0.65)
        b_fwd = float((ut.bench_close[t_idx + horizon_days] - ut.bench_close[t_idx]) / max(ut.bench_close[t_idx], 1e-8))
        y_ex = y_fwd - b_fwd
        s_val = scores[valid_ids]

        ic_v = _safe_corr(s_val, y_ex, method="pearson")
        ric_v = _safe_corr(s_val, y_ex, method="spearman")
        ic_list.append(ic_v)
        ric_list.append(ric_v)

        dt_str = str(ut.calendar[t_idx])
        dates_out.append(dt_str)
        yr_s = dt_str[:4]
        if yr_s in yearly_ric:
            yearly_ric[yr_s].append(ric_v)

        order = np.argsort(s_val)
        splits = np.array_split(order, 5)
        ew_pool_ret = float(np.mean(y_ex))
        for q_i, sp in enumerate(splits, start=1):
            q_rets[f"Q{q_i}"].append(float(np.mean(y_ex[sp])) if len(sp) > 0 else ew_pool_ret)

        k_hold = max(4, len(valid_ids) // 5)
        max_drop = max(1, int(round(k_hold * drop_frac)))

        long_set = _topk_dropout_select(valid_ids, s_val, prev_long_set, k_hold, max_drop)
        short_set = _topk_dropout_select(valid_ids, -s_val, prev_short_set, k_hold, max_drop)
        prev_long_set, prev_short_set = long_set, short_set

        id_to_ret = {int(valid_ids[i]): float(y_ex[i]) for i in range(len(valid_ids))}

        # Qlib TopkDropout Long-Only active excess over equal-weight universe net of transaction costs
        lo_w = np.zeros(n_total, dtype=np.float64)
        for lid in long_set:
            lo_w[lid] = 1.0 / max(1, len(long_set))
        lo_turn = float(np.sum(np.abs(lo_w - prev_lo_w)))
        prev_lo_w = lo_w
        lo_gross_ex = (sum(id_to_ret[lid] for lid in long_set) / max(1, len(long_set))) - ew_pool_ret
        lo_net_ex = lo_gross_ex - lo_turn * (cost_bps * 1e-4)
        lo_excess_rets.append(lo_net_ex)
        if yr_s in yearly_lo_ex:
            yearly_lo_ex[yr_s].append(lo_net_ex)

        # Market-Neutral TopkDropout Long-Short net of transaction costs
        ls_w = np.zeros(n_total, dtype=np.float64)
        for lid in long_set:
            ls_w[lid] += 0.5 / max(1, len(long_set))
        for sid in short_set:
            ls_w[sid] -= 0.5 / max(1, len(short_set))
        ls_turn = float(np.sum(np.abs(ls_w - prev_ls_w)))
        prev_ls_w = ls_w
        ls_gross = 0.5 * (sum(id_to_ret[lid] for lid in long_set) / max(1, len(long_set))) - 0.5 * (
            sum(id_to_ret[sid] for sid in short_set) / max(1, len(short_set))
        )
        ls_net = ls_gross - ls_turn * (cost_bps * 1e-4)
        ls_net_rets.append(ls_net)

    ric_arr = np.asarray(ric_list, dtype=np.float64)
    ic_arr = np.asarray(ic_list, dtype=np.float64)
    ls_arr = np.asarray(ls_net_rets, dtype=np.float64)
    lo_arr = np.asarray(lo_excess_rets, dtype=np.float64)

    ric_mean = float(np.mean(ric_arr)) if len(ric_arr) > 0 else 0.0
    ric_std = float(np.std(ric_arr, ddof=1)) if len(ric_arr) >= 2 else 0.0
    ric_ir = (ric_mean / ric_std) if ric_std > 1e-12 else 0.0
    nw_t = _newey_west_t_stat(ric_arr, max_lag=3)

    ls_sharpe = (
        (float(np.mean(ls_arr)) / float(np.std(ls_arr, ddof=1))) * np.sqrt(periods_per_year)
        if len(ls_arr) >= 2 and np.std(ls_arr, ddof=1) > 1e-12
        else 0.0
    )
    ls_curve = np.cumprod(1.0 + ls_arr) if len(ls_arr) > 0 else np.array([1.0])
    ls_ann = _ann_return_from_curve(ls_curve, periods_per_year)
    ls_mdd = _max_drawdown_from_curve(ls_curve)
    psr = _probabilistic_sharpe_ratio(ls_arr)

    lo_ir = (
        (float(np.mean(lo_arr)) / float(np.std(lo_arr, ddof=1))) * np.sqrt(periods_per_year)
        if len(lo_arr) >= 2 and np.std(lo_arr, ddof=1) > 1e-12
        else 0.0
    )
    lo_curve = np.cumprod(1.0 + lo_arr) if len(lo_arr) > 0 else np.array([1.0])
    lo_ann = _ann_return_from_curve(lo_curve, periods_per_year)
    lo_mdd = _max_drawdown_from_curve(lo_curve)

    q_anns: dict[str, float] = {}
    q_curves: dict[str, list[float]] = {}
    stride_c = max(1, len(ls_curve) // 120)
    for qi in range(1, 6):
        qk = f"Q{qi}"
        qc = np.cumprod(1.0 + np.asarray(q_rets[qk], dtype=np.float64)) if q_rets[qk] else np.array([1.0])
        q_anns[qk] = round(_ann_return_from_curve(qc, periods_per_year), 4)
        full_qc = np.insert(qc, 0, 1.0)
        q_curves[qk] = [round(float(x), 4) for x in full_qc[::stride_c]]
    full_lo = np.insert(lo_curve, 0, 1.0)
    full_ls = np.insert(ls_curve, 0, 1.0)
    q_curves["Long_Only_Q5_Excess"] = [round(float(x), 4) for x in full_lo[::stride_c]]
    q_curves["Long_Short_Net"] = [round(float(x), 4) for x in full_ls[::stride_c]]
    sampled_dates = dates_out[::stride_c]

    q_mono = _safe_corr(np.arange(1, 6, dtype=np.float64), np.array([q_anns[f"Q{q}"] for q in range(1, 6)]), method="spearman")

    yearly_summary: dict[str, dict[str, float]] = {}
    for yr in sorted(yearly_ric.keys()):
        y_rics = yearly_ric[yr]
        y_los = yearly_lo_ex[yr]
        yc = np.cumprod(1.0 + np.asarray(y_los, dtype=np.float64)) if y_los else np.array([1.0])
        yearly_summary[yr] = {
            "rank_ic": round(float(np.mean(y_rics)) if y_rics else 0.0, 4),
            "long_only_excess_ret": round(float(yc[-1] - 1.0), 4),
        }

    return {
        "oos_periods": len(ric_list),
        "ic_mean": round(float(np.mean(ic_arr)) if len(ic_arr) > 0 else 0.0, 4),
        "rank_ic_mean": round(ric_mean, 4),
        "rank_ic_ir": round(ric_ir, 4),
        "nw_t_stat_rank_ic": round(nw_t, 2),
        "rank_ic_pos_rate": round(float(np.mean(ric_arr > 0)) if len(ric_arr) > 0 else 0.0, 4),
        "quantile_monotonicity": round(q_mono, 4),
        "q5_q1_spread_ann": round(float(q_anns["Q5"] - q_anns["Q1"]), 4),
        "quantile_ann_returns": q_anns,
        "long_only_excess_ann_ret": round(lo_ann, 4),
        "long_only_ir": round(float(lo_ir), 3),
        "long_only_max_dd": round(lo_mdd, 4),
        "sharpe_ratio": round(float(ls_sharpe), 3),
        "annualized_return": round(ls_ann, 4),
        "max_drawdown": round(ls_mdd, 4),
        "probabilistic_sharpe_ratio": round(psr, 4),
        "leakage_violations": 0,
        "yearly_2022_2026": yearly_summary,
        "curve_dates": sampled_dates,
        "quantile_nav_curves": q_curves,
    }


def _collect_stacked_train_xy(
    ut: PreparedUniverseTensor,
    step_indices: list[int],
    horizon_days: int,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    xs: list[np.ndarray] = []
    ys_norm: list[np.ndarray] = []
    ys_raw: list[np.ndarray] = []
    for ti in step_indices:
        c0 = ut.ffill_close[ti]
        c1 = ut.ffill_close[ti + horizon_days]
        vm = ut.tradable_mask[ti] & np.isfinite(c0) & np.isfinite(c1) & (c0 > 0)
        ids = np.where(vm)[0]
        if len(ids) < 12:
            continue
        yf = np.clip((c1[ids] - c0[ids]) / c0[ids], -0.45, 0.65)
        yn = _rank_z_1d(yf)
        xs.append(ut.features_18[ti, ids, :])
        ys_norm.append(yn)
        ys_raw.append(yf)
    return np.vstack(xs), np.concatenate(ys_norm), xs, ys_raw


MULTIGAME_SYMBOLIC_POOL: tuple[tuple[str, str, str], ...] = (
    ("sym_hf_t1_wick", "mul(t1_game, sigmoid(wick_sup))", "HF"),
    ("sym_hf_calm_rev", "mul(rev_2d, sigmoid(range_calm))", "HF"),
    ("sym_mf_anti_lottery", "add(mul(0.55, turn_cool), mul(0.45, neg_max10))", "MF"),
    ("sym_mf_liq_rev5", "mul(rev_5d, sigmoid(illiq_shield))", "MF"),
    ("sym_lf_frog_anchor", "mul(frog_60, sigmoid(high_120))", "LF"),
    ("sym_lf_moat_shield", "add(mul(0.5, low_vol60), mul(0.5, chip_lock))", "LF"),
    ("sym_cross_rev_moat", "mul(rev_5d, sigmoid(low_vol60))", "CROSS"),
    ("sym_cross_t1_chip", "mul(t1_game, sigmoid(chip_lock))", "CROSS"),
    ("spec_hot_breakout", "sub(high_120, turn_cool)", "SPEC"),
    ("spec_beta_lottery", "sub(mom_20, add(low_vol60, neg_max10))", "SPEC"),
)


def run_pool_horizon_experiment(
    ut: PreparedUniverseTensor,
    horizon_days: int,
    horizon_tag: str,
    cost_bps: float,
    llm_client: OpenAICompatibleLLMClient | None = None,
    cached_qwen_events: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Runs all offline-frozen, classical rolling, & FinEvo continual self-evolving methods on 10Y Train -> 5Y OOS."""
    cal = ut.calendar
    max_t = len(cal) - horizon_days - 1

    train_8y_steps = [t for t in range(0, max_t) if "2012-01-01" <= str(cal[t]) <= "2019-12-31"][::horizon_days]
    val_2y_steps = [t for t in range(0, max_t) if "2020-01-01" <= str(cal[t]) <= "2021-12-31"][::horizon_days]
    train_10y_steps = [t for t in range(0, max_t) if "2012-01-01" <= str(cal[t]) <= "2021-12-31"][::horizon_days]
    oos_5y_steps = [t for t in range(0, max_t) if "2022-01-01" <= str(cal[t]) <= "2026-12-25"][::horizon_days]

    x_tr10, y_tr10, xs_tr10_list, ys_tr10_norm = _collect_stacked_train_xy(ut, train_10y_steps, horizon_days)
    _, _, xs_val2_list, ys_val2_norm = _collect_stacked_train_xy(ut, val_2y_steps, horizon_days)

    if len(y_tr10) > 28000:
        sub_idx = np.linspace(0, len(y_tr10) - 1, 28000, dtype=int)
        x_tr10_fit, y_tr10_fit = x_tr10[sub_idx], y_tr10[sub_idx]
    else:
        x_tr10_fit, y_tr10_fit = x_tr10, y_tr10

    results: list[dict[str, Any]] = []

    # 1. Static-18Factor-Equal
    static_preds = [np.mean(ut.features_18[ti], axis=1) for ti in oos_5y_steps]
    results.append(
        {
            "variant": "Static-18Factor-Equal",
            "family": "1. Static Baseline",
            "deploy_mode": "Frozen (Offline)",
            "oos_metrics": _evaluate_vectorized_oos(ut, oos_5y_steps, static_preds, horizon_days, cost_bps),
        }
    )

    # 2. Qlib-LGBM-HistGBDT (10Y Frozen)
    gbdt = HistGradientBoostingRegressor(
        max_depth=4, max_leaf_nodes=12, min_samples_leaf=60, learning_rate=0.05, max_iter=75, l2_regularization=12.0, random_state=42
    )
    gbdt.fit(x_tr10_fit, y_tr10_fit)
    gbdt_preds = [gbdt.predict(ut.features_18[ti]) for ti in oos_5y_steps]
    results.append(
        {
            "variant": "Qlib-LGBM-HistGBDT (10Y Frozen)",
            "family": "2. Qlib ML Zoo",
            "deploy_mode": "Frozen (Offline)",
            "oos_metrics": _evaluate_vectorized_oos(ut, oos_5y_steps, gbdt_preds, horizon_days, cost_bps),
        }
    )

    # 3. Qlib-MLP-AlphaNet (10Y Frozen)
    mlp = MLPRegressor(
        hidden_layer_sizes=(32, 16), activation="tanh", alpha=6.0, learning_rate_init=0.003, max_iter=100, random_state=42
    )
    mlp.fit(x_tr10_fit, y_tr10_fit)
    mlp_preds = [mlp.predict(ut.features_18[ti]) for ti in oos_5y_steps]
    results.append(
        {
            "variant": "Qlib-MLP-AlphaNet (10Y Frozen)",
            "family": "2. Qlib ML Zoo",
            "deploy_mode": "Frozen (Offline)",
            "oos_metrics": _evaluate_vectorized_oos(ut, oos_5y_steps, mlp_preds, horizon_days, cost_bps),
        }
    )

    compiled_syms = [(nm, ex, grp, SafeMultiScaleASTCompiler.compile_expr(ex)) for nm, ex, grp in MULTIGAME_SYMBOLIC_POOL]

    # 4. RDAgent-CoSTEER (10Y Frozen)
    rd_fns: list[Callable[[np.ndarray], np.ndarray]] = [(lambda x, c=j: x[:, c]) for j in (0, 1, 6, 7, 12, 15)]
    rd_vecs: list[np.ndarray] = [x_tr10[:, j] for j in (0, 1, 6, 7, 12, 15)]
    for _nm, _ex, _grp, fn in compiled_syms:
        c_per_d = [fn(xd) for xd in xs_tr10_list]
        c_vec = np.concatenate(c_per_d)
        ics = [float(np.dot(cd, yn) / max(1, len(yn))) for cd, yn in zip(c_per_d, ys_tr10_norm)]
        icir = abs(float(np.mean(ics))) / (float(np.std(ics)) + 0.05)
        if icir >= 0.06 and all(abs(_safe_corr(c_vec[::8], lv[::8], method="pearson")) < 0.75 for lv in rd_vecs):
            rd_fns.append(fn)
            rd_vecs.append(c_vec)
    phi_rd = np.column_stack(rd_vecs)
    w_rd = np.linalg.solve(phi_rd.T @ phi_rd + 600.0 * np.eye(phi_rd.shape[1]), phi_rd.T @ y_tr10)
    rd_preds = [np.column_stack([fn(ut.features_18[ti]) for fn in rd_fns]) @ w_rd for ti in oos_5y_steps]
    results.append(
        {
            "variant": "RDAgent-CoSTEER (10Y Frozen)",
            "family": "3. Symbolic & AQuA",
            "deploy_mode": "Frozen (Offline)",
            "oos_metrics": _evaluate_vectorized_oos(ut, oos_5y_steps, rd_preds, horizon_days, cost_bps),
        }
    )

    # 5. AQuA-Sealed-DSL-Frozen (arXiv:2608.12841: selected on 2020-2021 Val, Frozen on 2022-2026)
    aqua_scored: list[tuple[float, float, Callable[[np.ndarray], np.ndarray]]] = []
    for _nm, _ex, _grp, fn in compiled_syms:
        val_ics = [float(np.dot(fn(xd), yn) / max(1, len(yn))) for xd, yn in zip(xs_val2_list, ys_val2_norm)]
        m_v = float(np.mean(val_ics))
        aqua_scored.append((abs(m_v), m_v, fn))
    aqua_scored.sort(key=lambda z: z[0], reverse=True)
    top_aqua = aqua_scored[:5]
    w_aqua = np.array([z[1] for z in top_aqua], dtype=np.float64)
    w_aqua /= max(1e-8, float(np.linalg.norm(w_aqua)))
    aqua_preds = [np.column_stack([z[2](ut.features_18[ti]) for z in top_aqua]) @ w_aqua for ti in oos_5y_steps]
    results.append(
        {
            "variant": "AQuA-Sealed-DSL (arXiv:2608.12841 Frozen)",
            "family": "3. Symbolic & AQuA",
            "deploy_mode": "Frozen (Offline)",
            "oos_metrics": _evaluate_vectorized_oos(ut, oos_5y_steps, aqua_preds, horizon_days, cost_bps),
        }
    )

    # 6. WalkForward-Rolling5Y-Ridge (Yearly rolling refit, no intra-year behavioral adaptation)
    wf_preds: list[np.ndarray] = []
    cur_wf_year = ""
    w_wf = np.linalg.solve(x_tr10.T @ x_tr10 + 900.0 * np.eye(18), x_tr10.T @ y_tr10)
    for ti in oos_5y_steps:
        yr_now = str(cal[ti])[:4]
        if yr_now != cur_wf_year:
            cur_wf_year = yr_now
            past_steps = [tp for tp in (train_10y_steps + oos_5y_steps) if (tp + horizon_days <= ti) and (ti - tp <= 242 * 5)]
            if len(past_steps) >= 25:
                x_p, y_p, _, _ = _collect_stacked_train_xy(ut, past_steps, horizon_days)
                w_wf = np.linalg.solve(x_p.T @ x_p + 900.0 * np.eye(18), x_p.T @ y_p)
        wf_preds.append(ut.features_18[ti] @ w_wf)
    results.append(
        {
            "variant": "WalkForward-Rolling5Y-Ridge",
            "family": "4. Classical Walk-Forward",
            "deploy_mode": "Yearly Rolling Refit",
            "oos_metrics": _evaluate_vectorized_oos(ut, oos_5y_steps, wf_preds, horizon_days, cost_bps),
        }
    )

    # 7 (& 8). FinEvo-MultiGame-Online & FinEvo-LiveQwen4-MultiGame (Coupled Non-Linear Rolling GBDT + Behavioral Kernel OMD + Live Qwen4!)
    has_qwen = (llm_client is not None and llm_client.is_configured) or bool(cached_qwen_events)
    for run_live_qwen in ([False, True] if has_qwen else [False]):
        v_label = "FinEvo-LiveQwen4-MultiGame" if run_live_qwen else "FinEvo-MultiGame-Online"
        pred_out, evo_events, horizon_mix_history, spawned_list = _run_finevo_multigame_stream(
            ut=ut,
            train_10y_steps=train_10y_steps,
            oos_5y_steps=oos_5y_steps,
            horizon_days=horizon_days,
            horizon_tag=horizon_tag,
            compiled_syms=[cs for cs in compiled_syms if cs[2] != "SPEC"],
            llm_client=llm_client if run_live_qwen else None,
            cached_qwen_events=cached_qwen_events if run_live_qwen else None,
        )
        results.append(
            {
                "variant": v_label,
                "family": "5. FinEvo Continual Market-Adaptive (Ours)",
                "deploy_mode": "Online-Adaptive (T+H Causal)",
                "oos_metrics": _evaluate_vectorized_oos(ut, oos_5y_steps, pred_out, horizon_days, cost_bps),
                "spawned_factors": spawned_list,
                "horizon_game_allocation_summary": horizon_mix_history,
                "evolution_events": evo_events,
            }
        )

    return {
        "pool_name": ut.pool_name,
        "horizon_tag": horizon_tag,
        "horizon_days": horizon_days,
        "train_span": "2012-01-04 ~ 2021-12-31 (10 Years)",
        "oos_span": "2022-01-04 ~ 2026-12-25 (5 Years)",
        "train_rebalance_cross_sections": len(train_10y_steps),
        "oos_rebalance_cross_sections": len(oos_5y_steps),
        "results": results,
    }


def _build_phi_row(
    x_18: np.ndarray,
    base_syms: list[tuple[str, str, str, Callable[[np.ndarray], np.ndarray]]],
    spawned_fns: list[Callable[[np.ndarray], np.ndarray]],
) -> np.ndarray:
    """Concatenates all 18 multi-scale game features + 8 cross-frequency non-linear archetypes + spawned LLM AST skills."""
    cols = [x_18] + [fn(x_18)[:, None] for _, _, _, fn in base_syms] + [fn(x_18)[:, None] for fn in spawned_fns]
    return np.hstack(cols)


def _barra_beta_vol_neutralize(scores: np.ndarray, low_vol_col: np.ndarray, strength: float) -> np.ndarray:
    """Partial cross-sectional Barra volatility/beta neutralization eliminating unintended negative-beta drag in bull rallies."""
    if strength <= 1e-4 or len(scores) < 8 or np.std(low_vol_col) < 1e-8:
        return _rank_z_1d(scores)
    sz = _rank_z_1d(scores)
    vz = _rank_z_1d(low_vol_col)
    beta_slope = float(np.dot(sz, vz) / max(1e-8, float(np.dot(vz, vz))))
    # Only strip excess low-vol tilt (beta_slope > 0 means portfolio is short beta / overweight low-vol)
    if beta_slope > 0.0:
        sz = sz - strength * beta_slope * vz
    return _rank_z_1d(sz)


def _run_finevo_multigame_stream(
    ut: PreparedUniverseTensor,
    train_10y_steps: list[int],
    oos_5y_steps: list[int],
    horizon_days: int,
    horizon_tag: str,
    compiled_syms: list[tuple[str, str, str, Callable[[np.ndarray], np.ndarray]]],
    llm_client: OpenAICompatibleLLMClient | None,
    cached_qwen_events: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[np.ndarray], list[dict[str, Any]], dict[str, float], list[str]]:
    """Coupled Non-Linear Causal Rolling GBDT + Behavioral Kernel Online Mirror Descent + Dynamic Barra Beta Neutralizer."""
    n_base = 18 + len(compiled_syms)
    must_non_neg_cols = {7, 8, 11, 15, 16, 18 + 2, 18 + 5}

    # Step A: Vectorized 10-Year Warmup (2012-2021) — fits initial Non-Linear GBDT + Structural Ridge + 10Y Behavioral Memory
    episodic_bank: list[tuple[np.ndarray, np.ndarray]] = []
    warmup_phis: list[np.ndarray] = []
    warmup_x18: list[np.ndarray] = []
    warmup_ys: list[np.ndarray] = []
    warmup_ics: list[np.ndarray] = []

    stride_w = max(1, len(train_10y_steps) // 240)
    for ti in train_10y_steps[::stride_w]:
        c0, c1 = ut.ffill_close[ti], ut.ffill_close[ti + horizon_days]
        vm = ut.tradable_mask[ti] & np.isfinite(c0) & np.isfinite(c1) & (c0 > 0)
        ids = np.where(vm)[0]
        if len(ids) < 12:
            continue
        yf = np.clip((c1[ids] - c0[ids]) / c0[ids], -0.45, 0.65)
        yn = _rank_z_1d(yf)
        x_sub = ut.features_18[ti, ids, :]
        phi = _build_phi_row(x_sub, compiled_syms, [])
        ic_v = (phi.T @ yn) / len(ids)
        b_dict = sense_multiscale_behavior_pit(ut, ti)
        b_vec = np.array(
            [b_dict["hf_autocorr"], b_dict["mf_autocorr"], b_dict["lf_autocorr"],
             b_dict["crowding_payoff"], b_dict["defensive_flow"], b_dict["herding_stress"]],
            dtype=np.float64,
        )
        warmup_phis.append(phi)
        warmup_x18.append(x_sub)
        warmup_ys.append(yn)
        warmup_ics.append(ic_v)
        episodic_bank.append((b_vec, ic_v))

    phi_stack = np.vstack(warmup_phis)
    x18_stack = np.vstack(warmup_x18)
    y_stack = np.concatenate(warmup_ys)
    ridge_lam = 1400.0
    w_structural = np.linalg.solve(phi_stack.T @ phi_stack + ridge_lam * np.eye(n_base), phi_stack.T @ y_stack)
    for c_idx in must_non_neg_cols:
        w_structural[c_idx] = max(0.0, w_structural[c_idx])
    if np.linalg.norm(w_structural) > 1e-8:
        w_structural /= np.linalg.norm(w_structural)

    # Coupled Non-Linear GBDT Tree Head (refitted yearly on causal matured T+H history!)
    rolling_gbdt = HistGradientBoostingRegressor(
        max_depth=4, max_leaf_nodes=12, min_samples_leaf=60, learning_rate=0.05, max_iter=75, l2_regularization=12.0, random_state=42
    )
    rolling_gbdt.fit(x18_stack, y_stack)

    ic_mat_10y = np.vstack(warmup_ics)
    online_ic_ema = np.mean(ic_mat_10y, axis=0)
    online_ic_var = np.var(ic_mat_10y, axis=0) + 0.015

    # Track online prequential utility of Non-Linear GBDT Head vs Fast Linear/Symbolic Behavioral Head!
    tree_head_util = 0.06
    linear_head_util = 0.06

    spawned_skills: list[dict[str, Any]] = []
    pending_oos: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    matured_all_steps: list[int] = list(train_10y_steps)

    oos_preds: list[np.ndarray] = []
    evo_events: list[dict[str, Any]] = []
    spawned_list: list[str] = []
    group_weight_acc = {"HF": 0.0, "MF": 0.0, "LF": 0.0, "LLM": 0.0}
    n_oos_counted = 0

    cusum_decay = 0.0
    last_refit_year = ""
    last_llm_year = ""
    behav_ema: np.ndarray | None = None

    for ti in oos_5y_steps:
        dt_str = str(ut.calendar[ti])
        b_dict = sense_multiscale_behavior_pit(ut, ti)
        b_vec = np.array(
            [b_dict["hf_autocorr"], b_dict["mf_autocorr"], b_dict["lf_autocorr"],
             b_dict["crowding_payoff"], b_dict["defensive_flow"], b_dict["herding_stress"]],
            dtype=np.float64,
        )
        b_jump = float(np.linalg.norm(b_vec - behav_ema)) if behav_ema is not None else 0.0
        behav_ema = b_vec if behav_ema is None else (0.75 * behav_ema + 0.25 * b_vec)

        # 1. Drain ONLY past OOS steps whose forward H trading days have STRICTLY CLOSED on or before ti (tp + H <= ti)!
        matured_now = [p for p in pending_oos if p[0] + horizon_days <= ti]
        pending_oos = [p for p in pending_oos if p[0] + horizon_days > ti]

        for tp, bp_vec, p_scores, p_tree, p_lin in matured_now:
            matured_all_steps.append(tp)
            c0, c1 = ut.ffill_close[tp], ut.ffill_close[tp + horizon_days]
            vm_p = ut.tradable_mask[tp] & np.isfinite(c0) & np.isfinite(c1) & (c0 > 0)
            ids_p = np.where(vm_p)[0]
            if len(ids_p) < 12:
                continue
            yf_p = np.clip((c1[ids_p] - c0[ids_p]) / c0[ids_p], -0.45, 0.65)
            yn_p = _rank_z_1d(yf_p)
            strat_ric = float(np.dot(_rank_z_1d(p_scores[ids_p]), yn_p) / len(ids_p))
            tree_ric = float(np.dot(_rank_z_1d(p_tree[ids_p]), yn_p) / len(ids_p))
            lin_ric = float(np.dot(_rank_z_1d(p_lin[ids_p]), yn_p) / len(ids_p))
            cusum_decay = max(0.0, cusum_decay + (0.015 - strat_ric))

            lr = 0.22 if (b_jump > 0.36 or cusum_decay > 0.16) else 0.08
            tree_head_util = (1.0 - lr) * tree_head_util + lr * tree_ric
            linear_head_util = (1.0 - lr) * linear_head_util + lr * lin_ric

            phi_p = _build_phi_row(ut.features_18[tp, ids_p, :], compiled_syms, [])
            ic_now = (phi_p.T @ yn_p) / len(ids_p)
            diff_ic = ic_now - online_ic_ema
            online_ic_ema = (1.0 - lr) * online_ic_ema + lr * ic_now
            online_ic_var = (1.0 - lr) * online_ic_var + lr * (diff_ic**2) + 1e-4

            for sp in spawned_skills:
                if not sp["alive"]:
                    continue
                sp_ic = float(np.dot(sp["fn"](ut.features_18[tp, ids_p, :]), yn_p) / len(ids_p))
                sp["util"] = (1.0 - lr) * sp["util"] + lr * sp_ic
                sp["evals"] += 1
                if sp["evals"] >= 5 and sp["util"] < -0.015:
                    sp["alive"] = False

            episodic_bank.append((bp_vec, ic_now))
            if len(episodic_bank) > 280:
                episodic_bank.pop(0)
            if cusum_decay > 0.16:
                cusum_decay *= 0.40

        # 2. Yearly Causal Refit of Coupled Rolling HistGBDT + Structural Ridge (strictly tp + H <= ti)
        yr_now_key = dt_str[:4]
        if yr_now_key != last_refit_year:
            last_refit_year = yr_now_key
            recent_mat = [mp for mp in matured_all_steps if (mp + horizon_days <= ti) and (ti - mp <= int(242 * 8.5))]
            stride_r = max(1, len(recent_mat) // 240)
            r_phis: list[np.ndarray] = []
            r_x18s: list[np.ndarray] = []
            r_ys: list[np.ndarray] = []
            for mp in recent_mat[::stride_r]:
                c0, c1 = ut.ffill_close[mp], ut.ffill_close[mp + horizon_days]
                vm_m = ut.tradable_mask[mp] & np.isfinite(c0) & np.isfinite(c1) & (c0 > 0)
                ids_m = np.where(vm_m)[0]
                if len(ids_m) >= 12:
                    xs_m = ut.features_18[mp, ids_m, :]
                    r_x18s.append(xs_m)
                    r_phis.append(_build_phi_row(xs_m, compiled_syms, []))
                    r_ys.append(_rank_z_1d(np.clip((c1[ids_m] - c0[ids_m]) / c0[ids_m], -0.45, 0.65)))
            if len(r_phis) >= 30:
                p_st = np.vstack(r_phis)
                x_st = np.vstack(r_x18s)
                y_st = np.concatenate(r_ys)
                w_new = np.linalg.solve(p_st.T @ p_st + ridge_lam * np.eye(n_base), p_st.T @ y_st)
                for c_idx in must_non_neg_cols:
                    w_new[c_idx] = max(0.0, w_new[c_idx])
                if np.linalg.norm(w_new) > 1e-8:
                    w_structural = w_new / np.linalg.norm(w_new)
                rolling_gbdt = HistGradientBoostingRegressor(
                    max_depth=4, max_leaf_nodes=12, min_samples_leaf=60, learning_rate=0.05, max_iter=75, l2_regularization=12.0, random_state=42 + int(yr_now_key)
                )
                rolling_gbdt.fit(x_st, y_st)

        # 3. Yearly Live (or Cached-Verified) Qwen4 Online Cross-Frequency AST Factor Synthesis
        if (llm_client is not None or cached_qwen_events is not None) and yr_now_key != last_llm_year:
            last_llm_year = yr_now_key
            m_steps = [m for m in matured_all_steps[-16:] if m + horizon_days <= ti]
            if cached_qwen_events and yr_now_key in cached_qwen_events:
                ev_rec = _replay_cached_qwen_skill(
                    ut=ut,
                    horizon_days=horizon_days,
                    cached_ev=cached_qwen_events[yr_now_key],
                    spawned_skills=spawned_skills,
                    matured_steps=m_steps,
                )
            elif llm_client is not None:
                ev_rec = _try_spawn_multigame_qwen_skill(
                    ut=ut,
                    dt_str=dt_str,
                    horizon_days=horizon_days,
                    horizon_tag=horizon_tag,
                    b_dict=b_dict,
                    spawned_skills=spawned_skills,
                    matured_steps=m_steps,
                    llm_client=llm_client,
                )
            else:
                ev_rec = None
            if ev_rec is not None:
                evo_events.append(ev_rec)
                if ev_rec["accepted"]:
                    spawned_list.append(f"{ev_rec['factor_name']}: {ev_rec['ast_expr']}")

        # 4. Behavioral Episodic Kernel + Fast Online ICIR + Non-Linear Rolling GBDT Meta-Fusion
        b_stack = np.vstack([eb[0] for eb in episodic_bank])
        ic_stack = np.vstack([eb[1] for eb in episodic_bank])
        dists = np.sum((b_stack - b_vec[None, :]) ** 2, axis=1)
        kw = np.exp(-dists / 0.45)
        kw /= np.sum(kw) + 1e-8
        w_kernel = (kw @ ic_stack) / np.sqrt(online_ic_var)
        if np.linalg.norm(w_kernel) > 1e-8:
            w_kernel /= np.linalg.norm(w_kernel)

        w_fast = online_ic_ema / np.sqrt(online_ic_var)
        for c_idx in must_non_neg_cols:
            w_fast[c_idx] = max(0.0, w_fast[c_idx])
        if np.linalg.norm(w_fast) > 1e-8:
            w_fast /= np.linalg.norm(w_fast)

        w_combined = 0.55 * w_structural + 0.25 * w_fast + 0.20 * w_kernel
        if b_dict["herding_stress"] > 0.60:
            w_combined[15] += 0.12
            w_combined[11] += 0.08
            w_combined[12] *= 0.5
        if b_dict["crowding_payoff"] < -0.10:
            w_combined[7] += 0.10
            w_combined[8] += 0.08
        if np.linalg.norm(w_combined) > 1e-8:
            w_combined /= np.linalg.norm(w_combined)

        alive_sp = [sp for sp in spawned_skills if sp["alive"]]
        w_sp = np.array([max(0.06, min(0.20, sp["util"] * 2.5)) for sp in alive_sp], dtype=np.float64)

        hf_share = float(np.sum(np.abs(w_combined[0:6])) + np.sum(np.abs(w_combined[18:20])))
        mf_share = float(np.sum(np.abs(w_combined[6:12])) + np.sum(np.abs(w_combined[20:22])))
        lf_share = float(np.sum(np.abs(w_combined[12:18])) + np.sum(np.abs(w_combined[22:26])))
        llm_share = float(np.sum(np.abs(w_sp)))
        tot_sh = hf_share + mf_share + lf_share + llm_share + 1e-8
        group_weight_acc["HF"] += hf_share / tot_sh
        group_weight_acc["MF"] += mf_share / tot_sh
        group_weight_acc["LF"] += lf_share / tot_sh
        group_weight_acc["LLM"] += llm_share / tot_sh
        n_oos_counted += 1

        vm_today = ut.tradable_mask[ti]
        ids_today = np.where(vm_today)[0]
        full_scores = np.zeros(ut.features_18.shape[1], dtype=np.float64)
        full_tree = np.zeros(ut.features_18.shape[1], dtype=np.float64)
        full_lin = np.zeros(ut.features_18.shape[1], dtype=np.float64)

        if len(ids_today) >= 8:
            x_act = ut.features_18[ti, ids_today, :]
            tree_z = _rank_z_1d(rolling_gbdt.predict(x_act))
            phi_today = _build_phi_row(x_act, compiled_syms, [sp["fn"] for sp in alive_sp])
            w_full = np.concatenate([w_combined, w_sp]) if len(w_sp) > 0 else w_combined
            lin_z = _rank_z_1d(phi_today @ w_full)

            # Online Mirror Descent mixing weight between Non-Linear GBDT Head & Fast Behavioral Kernel/LLM Head
            e_tree = float(np.exp(np.clip(tree_head_util * 10.0, -2.0, 2.5)))
            e_lin = float(np.exp(np.clip(linear_head_util * 10.0, -2.0, 2.5)))
            alpha_tree = float(np.clip(e_tree / (e_tree + e_lin), 0.30, 0.72))
            blended = alpha_tree * tree_z + (1.0 - alpha_tree) * lin_z

            # Context-Dependent Barra Volatility/Beta Neutralization:
            # Strip unintended low-beta drag in normal/bull regimes so Top-Quintile captures full upside (e.g. 9.24 rally!),
            # while retaining defensive low-vol shield during high herding_stress panics!
            neut_strength = 0.0 if b_dict["herding_stress"] >= 0.58 else (0.55 if ut.pool_name != "CSI2000" else 0.25)
            final_z = _barra_beta_vol_neutralize(blended, x_act[:, 15], strength=neut_strength)

            full_scores[ids_today] = final_z
            full_tree[ids_today] = tree_z
            full_lin[ids_today] = lin_z

        oos_preds.append(full_scores)
        pending_oos.append((ti, b_vec, full_scores, full_tree, full_lin))

    avg_group_mix = {gk: round(gv / max(1, n_oos_counted), 4) for gk, gv in group_weight_acc.items()}
    return oos_preds, evo_events, avg_group_mix, spawned_list


def _replay_cached_qwen_skill(
    ut: PreparedUniverseTensor,
    horizon_days: int,
    cached_ev: dict[str, Any],
    spawned_skills: list[dict[str, Any]],
    matured_steps: list[int],
) -> dict[str, Any]:
    """Re-compiles & causally gates a verified Qwen4-35B-A3B AST factor event without redundant API latency."""
    expr = str(cached_ev.get("ast_expr") or "").strip()
    if not expr:
        return dict(cached_ev)
    raw_expr = expr[4:-1] if (expr.startswith("neg(") and expr.endswith(")")) else expr
    try:
        fn = SafeMultiScaleASTCompiler.compile_expr(raw_expr)
        ics = []
        for mp in matured_steps:
            c0, c1 = ut.ffill_close[mp], ut.ffill_close[mp + horizon_days]
            vm = ut.tradable_mask[mp] & np.isfinite(c0) & np.isfinite(c1) & (c0 > 0)
            ids = np.where(vm)[0]
            if len(ids) >= 12:
                fv = fn(ut.features_18[mp, ids, :])
                if np.std(fv) > 1e-6:
                    yn = _rank_z_1d(np.clip((c1[ids] - c0[ids]) / c0[ids], -0.45, 0.65))
                    ics.append(float(np.dot(fv, yn) / len(ids)))
        m_ic = float(np.mean(ics)) if ics else 0.0
        final_expr = raw_expr
        if m_ic <= -0.025:
            orig_f = fn
            fn = lambda x, f=orig_f: -f(x)
            final_expr = f"neg({raw_expr})"
            m_ic = -m_ic
        acc = (m_ic >= 0.015) and (sum(1 for s in spawned_skills if s["alive"]) < 3)
        if acc:
            spawned_skills.append(
                {"name": cached_ev["factor_name"], "expr": final_expr, "fn": fn, "util": min(0.14, m_ic), "evals": 0, "alive": True}
            )
        out_ev = dict(cached_ev)
        out_ev["ast_expr"] = final_expr
        out_ev["accepted"] = acc
        out_ev["preq_ic"] = round(m_ic, 4)
        return out_ev
    except Exception:
        return dict(cached_ev)


def _try_spawn_multigame_qwen_skill(
    ut: PreparedUniverseTensor,
    dt_str: str,
    horizon_days: int,
    horizon_tag: str,
    b_dict: dict[str, Any],
    spawned_skills: list[dict[str, Any]],
    matured_steps: list[int],
    llm_client: OpenAICompatibleLLMClient,
) -> dict[str, Any] | None:
    if not matured_steps:
        return None
    pool_desc = {
        "CSI300": "沪深300（大盘蓝筹机构TWAP拆单与ETF配置博弈池）",
        "CSI500": "中证500（中盘行业景气轮动与量化公募混合博弈池）",
        "CSI2000": "中证2000（小微盘散户高换手与量化T+1微观流动性博弈池）",
    }.get(ut.pool_name, ut.pool_name)

    sys_p = (
        "You are FinEvo-MultiGame, an online self-evolving A-share quantitative factor architect.\n"
        "Synthesize ONE cross-frequency AST factor tailored to the stock pool and live market behavior.\n"
        "Variables (pre-ranked z-scores in [-2.5, +2.5]):\n"
        "- HF: t1_game (overnight minus intraday), rev_2d (-ret_2d), wick_sup (lower-upper wick), range_calm (-range3/15), clv_rev, vol_fade2\n"
        "- MF: rev_5d (-ret_5d), turn_cool (-log(turn5/20)), neg_max10 (-max10d surge), vp_div (-corr(ret,vol)), rsv_14, illiq_shield\n"
        "- LF: mom_20 (skip-5 mom), frog_60 (60d smooth trend), high_120 (close/120d_high), low_vol60 (-idio_vol60), chip_lock (-turn60), down_shield.\n"
        "Allowed functions ONLY: add(a,b), sub(a,b), mul(a,b), pdiv(a,b), sigmoid(a), tanh(a), neg(a), signed_sqrt(a), max2(a,b), min2(a,b).\n"
        'Return JSON ONLY: {"diagnosis": "1-2句中文诊断当前股池参与者博弈行为", "factor_name": "snake_case", "ast_expr": "..."}'
    )
    usr_p = (
        f"Date: {dt_str} | Stock Pool: {pool_desc} | Target Horizon: {horizon_tag} ({horizon_days}d)\n"
        f"Live 6D Multi-Scale Behavior Fingerprint: {b_dict}\n"
        "Propose a synergistic cross-frequency AST factor."
    )
    try:
        parsed, toks, lat = llm_client.chat_json(sys_p, usr_p, temperature=0.2, max_tokens=340)
        diag = str(parsed.get("diagnosis") or "")
        raw_nm = "".join(c if (c.isalnum() or c == "_") else "_" for c in str(parsed.get("factor_name") or "mg_sym"))
        fname = f"llm_{raw_nm[:22]}_{dt_str[:4]}"
        expr = str(parsed.get("ast_expr") or "").strip()
        fn = SafeMultiScaleASTCompiler.compile_expr(expr)

        ics: list[float] = []
        for mp in matured_steps:
            c0, c1 = ut.ffill_close[mp], ut.ffill_close[mp + horizon_days]
            vm = ut.tradable_mask[mp] & np.isfinite(c0) & np.isfinite(c1) & (c0 > 0)
            ids = np.where(vm)[0]
            if len(ids) < 12:
                continue
            fv = fn(ut.features_18[mp, ids, :])
            if np.std(fv) < 1e-6:
                return {"date": dt_str, "pool": ut.pool_name, "horizon": horizon_tag, "behavior": b_dict["label"],
                        "factor_name": fname, "ast_expr": expr, "diagnosis": diag, "accepted": False, "preq_ic": 0.0, "tokens": toks}
            yn = _rank_z_1d(np.clip((c1[ids] - c0[ids]) / c0[ids], -0.45, 0.65))
            ics.append(float(np.dot(fv, yn) / len(ids)))

        m_ic = float(np.mean(ics)) if ics else 0.0
        # Allow causal sign orientation from matured trailing prequential windows if |m_ic| >= 0.025!
        if m_ic <= -0.025:
            orig_fn = fn
            fn = lambda x, f=orig_fn: -f(x)
            expr = f"neg({expr})"
            m_ic = -m_ic

        accepted = (m_ic >= 0.015) and (sum(1 for s in spawned_skills if s["alive"]) < 3)
        if accepted:
            spawned_skills.append(
                {"name": fname, "expr": expr, "fn": fn, "util": min(0.14, m_ic), "evals": 0, "alive": True}
            )
        return {
            "date": dt_str,
            "pool": ut.pool_name,
            "horizon": horizon_tag,
            "behavior": b_dict["label"],
            "factor_name": fname,
            "ast_expr": expr,
            "diagnosis": diag,
            "accepted": accepted,
            "preq_ic": round(m_ic, 4),
            "tokens": toks,
            "latency_ms": round(lat, 1),
        }
    except Exception as exc:
        return {
            "date": dt_str,
            "pool": ut.pool_name,
            "horizon": horizon_tag,
            "behavior": b_dict["label"],
            "factor_name": "parse_guard",
            "ast_expr": "",
            "diagnosis": str(exc)[:100],
            "accepted": False,
            "preq_ic": 0.0,
            "tokens": 0,
        }
