"""第 3 步：从个股日线算出每天的全市场统计（判定规则用到的原料）。

输入：data/cache/stocks.parquet（history/merge_check.py 合并好的）
输出：data/cache/market_daily.parquet（每天一行），data/cache/stock_flags.parquet（每只每天的涨跌停等标记）

口径都按判定规则 v0.5 第 1 节：
  - 个股范围：沪深主板、创业板、科创板的非 ST 股票，上市满 20 个交易日；退市股在退市前照常计入
  - 涨停：收盘价等于涨停价；炸板：最高价触及涨停价、收盘未封住；跌停同理
  - 涨跌幅限制：主板 10%；创业板 2020-08-24 起 20%（以前 10%）；科创板 20%；ST 5%（主板和改革前创业板）
  - 新股前 5 个交易日不算涨跌停
  - ST 的历史名单拿不到，用价格行为推断：某段时间里从来没有超过 5.5% 的涨跌、又至少一次正好停在 5% 的价位
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
CHINEXT_REFORM = pd.Timestamp("2020-08-24")


def log(msg):
    print(msg, flush=True)


def load_stocks(path: Path = CACHE / "stocks.parquet") -> pd.DataFrame:
    cols = ["code", "date", "open", "high", "low", "close", "volume", "amount", "float_shares", "hfq_factor"]
    df = pd.read_parquet(path, columns=None)
    df = df[[c for c in cols if c in df.columns]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["close"] > 0) & (df["volume"] > 0)]              # 停牌日（没有成交）不算
    df = df[df["date"].dt.dayofweek < 5]                          # 数据检查发现 2021-06-27（周日）有 7 行脏数据
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    for c in ("open", "high", "low", "close", "amount", "float_shares", "hfq_factor"):
        if c in df.columns:
            df[c] = df[c].astype("float64")
    return df


def stock_flags(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("code", sort=False)
    df["n_days"] = g.cumcount() + 1
    fac = df["hfq_factor"] if "hfq_factor" in df.columns else pd.Series(np.nan, index=df.index)
    fac = fac.fillna(1.0)
    prev_close = g["close"].shift(1)
    prev_fac = fac.groupby(df["code"]).shift(1)
    df["prevclose"] = prev_close * prev_fac / fac
    df["ret"] = df["close"] / df["prevclose"] - 1
    df["adj"] = df["close"] * fac

    code = df["code"]
    star = code.str.startswith("688")
    gem = code.str.startswith("30")
    pct = np.where(star, 0.20, np.where(gem & (df["date"] >= CHINEXT_REFORM), 0.20, 0.10))

    # 推断 ST：只对 10% 限制的股票（主板、改革前创业板）做
    ten = pct == 0.10
    up5 = np.round(df["prevclose"] * 1.05 + 1e-9, 2)
    dn5 = np.round(df["prevclose"] * 0.95 + 1e-9, 2)
    hit5 = ((df["close"] - up5).abs() < 0.006) | ((df["close"] - dn5).abs() < 0.006)
    hit5 &= df["ret"].abs().between(0.045, 0.0549)
    big = (df["ret"].abs() > 0.055) & (df["n_days"] > 5)
    w = 121
    hits = hit5.astype(float).groupby(code).transform(lambda s: s.rolling(w, center=True, min_periods=20).sum())
    bigs = big.astype(float).groupby(code).transform(lambda s: s.rolling(w, center=True, min_periods=20).sum())
    df["st_guess"] = ten & (hits >= 1) & (bigs == 0)
    pct = np.where(df["st_guess"], 0.05, pct)
    df["limit_pct"] = pct

    upp = np.round(df["prevclose"] * (1 + pct) + 1e-9, 2)
    dnp = np.round(df["prevclose"] * (1 - pct) + 1e-9, 2)
    valid = (df["n_days"] > 5) & df["prevclose"].notna()
    df["zt"] = valid & (df["close"] >= upp - 0.0101) & (df["ret"] > pct - 0.015)
    df["zt_touch"] = valid & (df["high"] >= upp - 0.0101) & (df["ret"] > -1)
    df["dt"] = valid & (df["close"] <= dnp + 0.0101) & (df["ret"] < -pct + 0.015)

    # 连板数
    z = df["zt"].astype(int)
    brk = (z == 0).groupby(code).cumsum()
    df["streak"] = z.groupby([code, brk]).cumsum()
    # 连续跌停天数（冲击评估用：连着跌停的卖不出去）
    dz = df["dt"].astype(int)
    brk2 = (dz == 0).groupby(code).cumsum()
    df["dt_streak"] = dz.groupby([code, brk2]).cumsum()

    # 均线、新高新低、区间收益（用后复权价）
    for n in (20, 60, 250):
        df[f"ma{n}"] = df.groupby("code", sort=False)["adj"].transform(lambda s, n=n: s.rolling(n, min_periods=n).mean())
    df["hi60"] = df.groupby("code", sort=False)["adj"].transform(lambda s: s.rolling(60, min_periods=60).max())
    df["lo60"] = df.groupby("code", sort=False)["adj"].transform(lambda s: s.rolling(60, min_periods=60).min())
    df["hi20"] = df.groupby("code", sort=False)["adj"].transform(lambda s: s.rolling(20, min_periods=20).max())
    for n in (5, 20):
        df[f"r{n}"] = df["adj"] / df.groupby("code", sort=False)["adj"].shift(n) - 1
    df["in_universe"] = (df["n_days"] >= 20) & ~df["st_guess"] & df["ret"].notna()
    return df


def market_daily(df: pd.DataFrame) -> pd.DataFrame:
    u = df[df["in_universe"]].copy()
    code = df["code"]
    # 昨日涨停股今天的表现（E）
    df["zt_prev"] = df.groupby(code, sort=False)["zt"].shift(1).fillna(False).astype(bool)
    e = df[df["zt_prev"] & df["in_universe"]].groupby("date")["ret"].mean()

    grp = u.groupby("date")
    out = pd.DataFrame({
        "n": grp.size(),
        "ew_ret": grp["ret"].mean(),
        "med_r20": grp["r20"].median(),
        "above20": grp.apply(lambda x: (x["adj"] > x["ma20"])[x["ma20"].notna()].mean()),
        "above60": grp.apply(lambda x: (x["adj"] > x["ma60"])[x["ma60"].notna()].mean()),
        "above250": grp.apply(lambda x: (x["adj"] > x["ma250"])[x["ma250"].notna()].mean()),
        "nh_nl60": grp.apply(lambda x: ((x["adj"] >= x["hi60"]).sum() - (x["adj"] <= x["lo60"]).sum()) / max(1, x["hi60"].notna().sum())),
        "Z": grp["zt"].sum(),
        "D": grp["dt"].sum(),
        "touch": grp["zt_touch"].sum(),
        "H": grp["streak"].max(),
        "down9": grp.apply(lambda x: (x["ret"] <= -0.09).sum()),
        "D2": grp.apply(lambda x: (x["dt_streak"] >= 2).sum()),           # 连续两天以上跌停的家数
        "down_share": grp.apply(lambda x: (x["ret"] < 0).mean()),         # 下跌家数占比
        "amount": df.groupby("date")["amount"].sum(),                     # 全部 A 股的成交额
        "float_mv": (df["float_shares"] * df["close"]).groupby(df["date"]).sum(min_count=1),
    })
    out["B"] = (out["touch"] - out["Z"]) / out["touch"].replace(0, np.nan)
    out["E"] = e
    out["H5"] = out["H"].rolling(5, min_periods=1).max()
    out["PZ"] = out["Z"].rolling(250, min_periods=120).rank(pct=True)
    out["PV"] = out["amount"].rolling(250, min_periods=120).rank(pct=True)
    out["ew_index"] = (1 + out["ew_ret"].fillna(0)).cumprod()

    # 强势股延续：5 个交易日前近 20 日涨幅前 10% 的股票，这 5 天相对全市场等权的平均超额
    u = u[["code", "date", "r20", "r5"]].copy()
    u["r20_lag5"] = u.groupby("code", sort=False)["r20"].shift(5)
    u["top"] = u.groupby("date")["r20_lag5"].transform(lambda s: s >= s.quantile(0.9))
    ew5 = u.groupby("date")["r5"].mean()
    u["ex5"] = u["r5"] - u["date"].map(ew5)
    out["strong_follow"] = u[u["top"]].groupby("date")["ex5"].mean()
    # 前 5% 成交额个股的成交占比（拥挤度）
    a = df[df["in_universe"]][["date", "amount"]]
    out["top5_share"] = a.groupby("date")["amount"].apply(lambda s: s.nlargest(max(1, int(len(s) * 0.05))).sum() / s.sum())
    return out.sort_index()


def main():
    log("读取个股日线…")
    df = load_stocks()
    log(f"{len(df):,} 行，{df['code'].nunique()} 只；计算涨跌停、均线…")
    df = stock_flags(df)
    cols = ["code", "date", "ret", "adj", "amount", "float_shares", "zt", "zt_touch", "dt", "streak", "st_guess",
            "in_universe", "ma20", "r5", "r20", "hi20", "n_days"]
    df[cols].to_parquet(CACHE / "stock_flags.parquet", index=False)
    log("计算每天的全市场统计…")
    m = market_daily(df)
    m.to_parquet(CACHE / "market_daily.parquet")
    log(f"完成：{len(m)} 天，{m.index.min():%Y-%m-%d} 至 {m.index.max():%Y-%m-%d}")


if __name__ == "__main__":
    sys.exit(main())
