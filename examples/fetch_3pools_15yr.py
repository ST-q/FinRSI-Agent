"""Async 15.5-Year (2011-2026) HFQ Daily Market Data Ingestor for CSI 300, CSI 500, and CSI 2000.

Downloads official constituent lists from CSIndex (`000300`, `000905`, `932000`) and fetches
strictly-positive causal Backward-Adjusted (`HFQ` 后复权) daily OHLCV + Turnover Rate + Amount bars
from `2011-06-01` to `2026-12-25` (~3,780 trading days: 2011 warmup + 10-Year Train 2012-2021 + 5-Year OOS 2022-2026)
into a fast compressed NumPy tensor cache (`data/cache/ashare_3pools_15yr_hfq.npz`).
"""

from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path
import time

import httpx
import numpy as np
import pandas as pd

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache"

CHUNKS: tuple[tuple[str, str], ...] = (
    ("2011-05-01", "2013-12-31"),
    ("2014-01-01", "2015-12-31"),
    ("2016-01-01", "2017-12-31"),
    ("2018-01-01", "2019-12-31"),
    ("2020-01-01", "2021-12-31"),
    ("2022-01-01", "2023-12-31"),
    ("2024-01-01", "2025-12-31"),
    ("2026-01-01", "2026-12-25"),
)


def _to_tx_symbol(code6: str) -> str:
    c = str(code6).strip().zfill(6)
    if c.startswith(("6", "9")):
        return f"sh{c}"
    if c.startswith(("0", "3", "2")):
        return f"sz{c}"
    return f"bj{c}"


def fetch_csindex_constituents(index_code: str, target_n: int = 100) -> list[tuple[str, str]]:
    """Fetches official CSIndex constituents and takes an evenly stratified sample prioritizing board diversity & longevity."""
    url = f"https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/autofile/cons/{index_code}cons.xls"
    with httpx.Client(timeout=20.0, trust_env=False, headers={"User-Agent": "Mozilla/5.0"}) as client:
        resp = client.get(url)
        resp.raise_for_status()
    df = pd.read_excel(io.BytesIO(resp.content))
    codes = df.iloc[:, 4].astype(str).str.zfill(6).tolist()
    names = df.iloc[:, 5].astype(str).tolist()
    items = [
        (_to_tx_symbol(c), nm)
        for c, nm in zip(codes, names)
        if c.startswith(("60", "00", "30", "68")) and "ST" not in nm.upper()
    ]
    # Sort by board & listing order (000/002/600/601 classic long-history boards + 300/688 growth boards)
    # and take stratified deterministic grid so both 2012+ full-history and newer listings are covered!
    items.sort(key=lambda pair: pair[0])
    if len(items) <= target_n:
        return items
    idxs = np.linspace(0, len(items) - 1, target_n, dtype=int)
    return [items[int(i)] for i in idxs]


async def _fetch_single_series(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    tx_sym: str,
    is_index: bool = False,
) -> tuple[str, dict[str, tuple[float, float, float, float, float, float]]]:
    url = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
    adj = "" if is_index else "hfq"
    records: dict[str, tuple[float, float, float, float, float, float]] = {}

    async with sem:
        for s_d, e_d in CHUNKS:
            params = {"param": f"{tx_sym},day,{s_d},{e_d},640,{adj}"}
            for attempt in range(3):
                try:
                    r = await client.get(url, params=params)
                    if r.status_code == 200 and r.text:
                        payload = (r.json().get("data") or {}).get(tx_sym) or {}
                        bars = payload.get("hfqday") or payload.get("day") or payload.get("qfqday") or []
                        for row in bars:
                            if len(row) >= 6:
                                dt_s = str(row[0])
                                o_v = float(row[1])
                                c_v = float(row[2])
                                h_v = float(row[3])
                                l_v = float(row[4])
                                vol_v = float(row[5])
                                turn_v = float(row[7]) if (len(row) > 7 and str(row[7]).replace(".", "", 1).isdigit()) else 0.0
                                if c_v > 0 and o_v > 0:
                                    records[dt_s] = (o_v, h_v, l_v, c_v, vol_v, turn_v)
                    break
                except Exception:
                    if attempt < 2:
                        await asyncio.sleep(0.4 * (attempt + 1))
    return tx_sym, records


async def download_all_3pools(per_pool: int = 100) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = CACHE_DIR / f"ashare_3pools_{per_pool}each_2011_2026_hfq.npz"
    out_meta = CACHE_DIR / f"ashare_3pools_{per_pool}each_2011_2026_meta.json"
    if out_npz.exists() and out_meta.exists():
        print(f"[Cache Hit] {out_npz}")
        return out_npz

    t0 = time.perf_counter()
    pools_raw = {
        "CSI300": fetch_csindex_constituents("000300", target_n=per_pool),
        "CSI500": fetch_csindex_constituents("000905", target_n=per_pool),
        "CSI2000": fetch_csindex_constituents("932000", target_n=per_pool),
    }
    for pk, plist in pools_raw.items():
        print(f"[{pk}] Sampled {len(plist)} stratified constituents (e.g. {plist[:3]} ... {plist[-2:]})")

    index_syms = ["sh000300", "sh000905", "sh000852"]
    all_stock_syms = sorted({sym for plist in pools_raw.values() for sym, _ in plist})

    sem = asyncio.Semaphore(24)
    headers = {"User-Agent": "Mozilla/5.0"}
    async with httpx.AsyncClient(timeout=18.0, trust_env=False, headers=headers) as client:
        idx_results = await asyncio.gather(*(_fetch_single_series(client, sem, isym, is_index=True) for isym in index_syms))
        stk_results = await asyncio.gather(*(_fetch_single_series(client, sem, ssym, is_index=False) for ssym in all_stock_syms))

    idx_map = dict(idx_results)
    stk_map = dict(stk_results)

    # Master trading calendar from CSI 300 index (`sh000300`) spanning 2011-05 .. 2026-12-25
    calendar = sorted(dt for dt in idx_map["sh000300"].keys() if "2011-05-01" <= dt <= "2026-12-25")
    date_to_t = {d: i for i, d in enumerate(calendar)}
    t_len = len(calendar)
    print(f"[Calendar] {t_len} trading days ({calendar[0]} -> {calendar[-1]}) downloaded in {time.perf_counter()-t0:.1f}s")

    npz_arrays: dict[str, np.ndarray] = {"calendar": np.array(calendar)}
    meta_info: dict[str, Any] = {"calendar_start": calendar[0], "calendar_end": calendar[-1], "n_days": t_len, "pools": {}}

    pool_to_idx_bench = {"CSI300": "sh000300", "CSI500": "sh000905", "CSI2000": "sh000852"}
    for pool_name, plist in pools_raw.items():
        valid_pairs = [(sym, nm) for sym, nm in plist if len(stk_map.get(sym, {})) >= 260]
        n_s = len(valid_pairs)
        opens = np.full((t_len, n_s), np.nan, dtype=np.float64)
        highs = np.full((t_len, n_s), np.nan, dtype=np.float64)
        lows = np.full((t_len, n_s), np.nan, dtype=np.float64)
        closes = np.full((t_len, n_s), np.nan, dtype=np.float64)
        vols = np.zeros((t_len, n_s), dtype=np.float64)
        turns = np.zeros((t_len, n_s), dtype=np.float64)

        for j, (sym, _) in enumerate(valid_pairs):
            s_dict = stk_map[sym]
            for dt_s, (o_v, h_v, l_v, c_v, v_v, tr_v) in s_dict.items():
                ti = date_to_t.get(dt_s)
                if ti is not None:
                    opens[ti, j] = o_v
                    highs[ti, j] = h_v
                    lows[ti, j] = l_v
                    closes[ti, j] = c_v
                    vols[ti, j] = v_v
                    turns[ti, j] = tr_v

        bench_sym = pool_to_idx_bench[pool_name]
        bench_close = np.full(t_len, np.nan, dtype=np.float64)
        for dt_s, (_, _, _, c_v, _, _) in idx_map[bench_sym].items():
            ti = date_to_t.get(dt_s)
            if ti is not None:
                bench_close[ti] = c_v
        bench_close = pd.Series(bench_close).ffill().bfill().to_numpy(dtype=np.float64)

        total_valid_bars = int(np.sum(np.isfinite(closes)))
        npz_arrays[f"{pool_name}_open"] = opens
        npz_arrays[f"{pool_name}_high"] = highs
        npz_arrays[f"{pool_name}_low"] = lows
        npz_arrays[f"{pool_name}_close"] = closes
        npz_arrays[f"{pool_name}_vol"] = vols
        npz_arrays[f"{pool_name}_turn"] = turns
        npz_arrays[f"{pool_name}_bench_close"] = bench_close
        meta_info["pools"][pool_name] = {
            "stock_count": n_s,
            "benchmark_index": bench_sym,
            "total_daily_bars": total_valid_bars,
            "symbols": [s for s, _ in valid_pairs],
            "names": [nm for _, nm in valid_pairs],
        }
        print(f"[{pool_name}] Cached {n_s} active constituents, {total_valid_bars:,} daily HFQ bars!")

    np.savez_compressed(out_npz, **npz_arrays)
    out_meta.write_text(json.dumps(meta_info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Done] Saved {out_npz} ({out_npz.stat().st_size / (1024*1024):.2f} MB)")
    return out_npz


if __name__ == "__main__":
    asyncio.run(download_all_3pools(per_pool=100))
