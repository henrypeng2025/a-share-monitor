"""2005–2009 年样本外检验用的历史数据下载（用户 2026-12-11 同意）。

和第 3 步的下载（history.yml）完全分开：数据放在 data/cache2005/，存成单独的 Actions 缓存（ashare-raw2005-v1-…），
不动每天管线用的缓存（ashare-raw-v1-…），也不动美股仓库。只下载公开市场数据；原始数据不进公开仓库，
公开仓库里只放 results/history/data_check_2005.md 里的统计数字。

个股：2010 年以前上市的沪深 A 股，含 2004 年以后退市的（股票范围和 probe_2005.py 一样），2004-07-01 至 2009-12-31
      （2004 年下半年是均线的预热）。来源和字段与第 3 步相同（新浪日线 + 流通股本 + 后复权因子；新浪失败用腾讯）。
指数：中证全指 000985、沪深 300，中证官网，2005-01-01 至 2010-06-30（2010 年上半年只用来算 2009 年信号之后 60 天的涨跌）。

用法（都在 GitHub 上由 history2005.yml 调用）：
  python history/download_2005.py --universe
  python history/download_2005.py --shard 0 --nshards 3
  python history/download_2005.py --index
  python history/download_2005.py --merge        数据检查不过关时退出码为 1，后面的检验就不跑
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import clean, fetch_sina, fetch_tx, log, retry  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE5 = ROOT / "data" / "cache2005"
OUT = ROOT / "results" / "history"
START5, END5, IDX_END = "2004-07-01", "2009-12-31", "20100630"
common.START = START5          # fetch_sina / fetch_tx 按这个日期截取（只改本进程里的值，不改文件）

# 已知的大涨大跌日（核对数据有没有大面积缺失；2026-12-11 数据检查里已核对过一次）
EVENTS = ["2007-02-27", "2007-05-30", "2007-06-04", "2008-04-24", "2008-09-19", "2009-08-31"]


def write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log(f"写入 {path.name}：{len(df)} 行")


def do_universe() -> None:
    from probe_2005 import universe
    fails: list[str] = []
    u = universe(fails)
    if fails:
        raise SystemExit(f"股票范围取数不全，停止：{fails}")
    write(u, CACHE5 / "universe.parquet")
    log(f"股票范围 {len(u)} 只，其中已退市 {int(u['delisted'].sum())}")


def do_shard(shard: int, nshards: int) -> None:
    uni = pd.read_parquet(CACHE5 / "universe.parquet")
    mine = uni.iloc[shard::nshards]
    frames, stat = [], {"shard": shard, "total": len(mine), "sina": 0, "tx": 0, "none": 0, "fail": 0, "fail_codes": []}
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
            df = df[df["date"] <= END5]
        if df is not None and len(df):
            df.insert(0, "code", row.code)
            frames.append(df)
            stat[df["src"].iloc[0]] += 1
        elif err is not None and df is None:
            stat["fail"] += 1
            stat["fail_codes"].append(row.code)
            log(f"{row.code} 失败：{clean(err)}")
        else:
            stat["none"] += 1
        time.sleep(0.4)
        if i % 100 == 0:
            log(f"{i}/{len(mine)}，用时 {(time.time() - t0) / 60:.1f} 分钟")
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    write(out, CACHE5 / f"stocks_s{shard}.parquet")
    stat["minutes"] = round((time.time() - t0) / 60, 1)
    stat["rows"] = len(out)
    (CACHE5 / f"stocks_s{shard}_log.json").write_text(json.dumps(stat, ensure_ascii=False), encoding="utf-8")
    log(f"完成：{stat}")


def do_index() -> None:
    import akshare as ak
    parts = []
    for code in ("000985", "000300"):
        df = retry(lambda: ak.index_hist_csindex(symbol=code, start_date="20050101", end_date=IDX_END))
        df.insert(0, "index", code)
        parts.append(df)
        time.sleep(1)
    out = pd.concat(parts, ignore_index=True)
    out["日期"] = out["日期"].astype(str)
    write(out, CACHE5 / "misc_index_csindex.parquet")


def do_merge() -> int:
    uni = pd.read_parquet(CACHE5 / "universe.parquet")
    frames, logs = [], []
    for p in sorted(CACHE5.glob("stocks_s*.parquet")):
        frames.append(pd.read_parquet(p))
        lp = p.with_name(p.stem + "_log.json")
        if lp.exists():
            logs.append(json.loads(lp.read_text(encoding="utf-8")))
    st = pd.concat(frames, ignore_index=True)
    st["date"] = pd.to_datetime(st["date"])
    st = st[(st["date"] >= START5) & (st["date"] <= END5)].drop_duplicates(["code", "date"])
    write(st, CACHE5 / "stocks.parquet")
    tot = {k: sum(x.get(k, 0) for x in logs) for k in ("total", "sina", "tx", "none", "fail")}
    fail_codes = sorted(c for x in logs for c in x.get("fail_codes", []))

    idx = pd.read_parquet(CACHE5 / "misc_index_csindex.parquet")
    d = pd.to_datetime(idx.loc[idx["index"] == "000985", "日期"].str.slice(0, 10), errors="coerce")
    traded = st[st["volume"] > 0]
    per_day = traded.groupby("date")["code"].nunique()
    yr = per_day.groupby(per_day.index.year)

    # 每天应有只数（按交易所上市、退市日期）
    def expected(day):
        return int(((uni["list_date"] <= day) & (uni["delist_date"].isna() | (uni["delist_date"] > day))).sum())

    checks = {
        "shards": len(logs),
        "covered": tot["total"] == len(uni),
        "fail_share": tot["fail"] / max(1, len(uni)),
        "none_share": tot["none"] / max(1, len(uni)),
        "index_rows_2005_2009": int(((d >= "2005-01-01") & (d <= END5)).sum()),
        "index_last": str(d.max().date()) if d.notna().any() else None,
        "hfq_missing_share": float(st["hfq_factor"].isna().mean()) if "hfq_factor" in st else 1.0,
        "float_missing_share": float(st["float_shares"].isna().mean()) if "float_shares" in st else 1.0,
    }
    ok = (checks["shards"] == 3 and checks["covered"] and checks["fail_share"] <= 0.01 and checks["none_share"] <= 0.02
          and checks["index_rows_2005_2009"] >= 1200 and checks["hfq_missing_share"] <= 0.05)

    L = ["# 2005–2009 年历史数据检查", "", f"生成时间（北京时间）：{common.bj_now():%Y-%m-%d %H:%M}", "",
         "只含统计数字，不含行情数据本身。原始数据存放在 GitHub Actions 的缓存里（ashare-raw2005-v1），不在公开仓库，"
         "也和每天管线用的缓存分开。", "",
         f"- 股票范围 {len(uni)} 只（2010 年以前上市，含 2004 年以后退市的 {int(uni['delisted'].sum())} 只）："
         f"新浪 {tot['sina']}，改用腾讯 {tot['tx']}，没有数据 {tot['none']}，下载失败 {tot['fail']} {fail_codes[:20]}",
         f"- 取到 {st['code'].nunique()} 只，{len(st):,} 行，{st['date'].min():%Y-%m-%d} 至 {st['date'].max():%Y-%m-%d}",
         f"- 没有复权因子的行 {checks['hfq_missing_share']:.2%}；没有流通股本的行 {checks['float_missing_share']:.2%}",
         f"- 中证全指 2005–2009 年 {checks['index_rows_2005_2009']} 行，最后一天 {checks['index_last']}", "",
         "| 年 | 交易日数 | 平均每天有成交的只数 | 最少 | 最多 | 年中应有只数 |", "|---|---|---|---|---|---|"]
    for y, g in yr:
        L.append(f"| {y} | {len(g)} | {g.mean():.0f} | {g.min()} | {g.max()} | {expected(pd.Timestamp(f'{y}-06-30'))} |")
    L += ["", "| 已知大涨大跌日 | 有成交的只数 | 跌 ≥ 9.5% | 涨 ≥ 9.5% |", "|---|---|---|---|"]
    s2 = st.sort_values(["code", "date"])
    s2 = s2.assign(r=s2["close"] / s2.groupby("code")["close"].shift(1) - 1)
    for e in EVENTS:
        x = s2[(s2["date"] == e) & (s2["volume"] > 0)]
        L.append(f"| {e} | {len(x)} | {int((x['r'] <= -0.095).sum())} | {int((x['r'] >= 0.095).sum())} |")
    L += ["", f"**数据检查：{'通过，接着跑检验' if ok else '不通过，检验不跑'}**", "",
          f"```\n{json.dumps(checks, ensure_ascii=False, indent=1)}\n```"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_check_2005.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", action="store_true")
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--shard", type=int)
    ap.add_argument("--nshards", type=int, default=3)
    a = ap.parse_args()
    if a.universe:
        return do_universe()
    if a.index:
        return do_index()
    if a.merge:
        return do_merge()
    return do_shard(a.shard, a.nshards)


if __name__ == "__main__":
    sys.exit(main())
