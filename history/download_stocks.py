"""下载全市场个股日线的一份（分片并行）。

用法：python history/download_stocks.py --shard 0 --nshards 6
先用新浪（带前收盘价），新浪失败再用腾讯。结果写到 data/cache/stocks_s{shard}.parquet，
另写一份不含行情的小结 data/cache/stocks_s{shard}_log.json（成功、失败、改用腾讯的只数）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, clean, fetch_sina, fetch_tx, log, universe, write_parquet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, required=True)
    ap.add_argument("--limit", type=int, default=0, help="只下前 N 只（调试用）")
    ap.add_argument("--universe-only", action="store_true", help="只生成股票范围文件")
    a = ap.parse_args()
    if a.universe_only:
        write_parquet(universe(), CACHE / "universe.parquet")
        return

    upath = CACHE / "universe.parquet"
    uni = pd.read_parquet(upath) if upath.exists() else universe()
    mine = uni.iloc[a.shard:: a.nshards]
    if a.limit:
        mine = mine.head(a.limit)
    log(f"股票范围 {len(uni)} 只（其中已退市 {int(uni['delisted'].sum())} 只），本片 {len(mine)} 只")

    frames, stat = [], {"shard": a.shard, "total": len(mine), "sina": 0, "tx": 0, "none": 0, "fail": 0, "fail_codes": []}
    t0 = time.time()
    for i, row in enumerate(mine.itertuples(), 1):
        df, err = None, None
        for attempt in range(3):
            try:
                df = fetch_sina(row.sym)
                break
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(2 + 3 * attempt)
        if df is None and err is not None:
            try:
                df = fetch_tx(row.sym)
            except Exception as e:  # noqa: BLE001
                err = e
        if df is not None and len(df):
            df.insert(0, "code", row.code)
            frames.append(df)
            stat[df["src"].iloc[0]] += 1
        elif err is not None:
            stat["fail"] += 1
            stat["fail_codes"].append(row.code)
            log(f"{row.code} 失败：{clean(err)}")
        else:
            stat["none"] += 1           # 新浪没有（多半是 2009 年以前就退市了）
        time.sleep(0.4)
        if i % 100 == 0:
            log(f"{i}/{len(mine)}，用时 {(time.time() - t0) / 60:.1f} 分钟")

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    write_parquet(out, CACHE / f"stocks_s{a.shard}.parquet")
    stat["minutes"] = round((time.time() - t0) / 60, 1)
    stat["rows"] = len(out)
    (CACHE / f"stocks_s{a.shard}_log.json").write_text(json.dumps(stat, ensure_ascii=False), encoding="utf-8")
    log(f"完成：{stat}")


if __name__ == "__main__":
    main()
