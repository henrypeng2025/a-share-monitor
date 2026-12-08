"""第 3 步：按判定规则 v0.5 把每天的状态算出来（情绪周期、赚钱效应、大势、市场状态、顶底信号）。

输入：data/cache/market_daily.parquet、misc_index_csindex.parquet、misc_margin_*.parquet
输出：data/cache/states_daily.parquet

这一版还没有：主线（第 2 节，要申万成分，下一步做）、政策事件（第 8 节，表还在整理），
所以顶部的 T5（监管降温）、T6（主线退潮）、T7（稳市资金撤出）和政策底先不算，结果里会写明。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"


def read_index(code: str) -> pd.Series:
    df = pd.read_parquet(CACHE / "misc_index_csindex.parquet")
    df = df[df["index"].astype(str) == code]
    s = pd.Series(pd.to_numeric(df["收盘"], errors="coerce").values, index=pd.to_datetime(df["日期"]))
    return s[~s.index.duplicated()].sort_index().dropna()


def read_margin() -> pd.DataFrame:
    """沪深合计的融资余额、融资买入额（元）。金十的历史 + 交易所补最近。"""
    parts = []
    for name in ("margin_sh_jin10", "margin_sz_jin10"):
        p = CACHE / f"misc_{name}.parquet"
        if p.exists():
            x = pd.read_parquet(p)
            x = pd.DataFrame({"date": pd.to_datetime(x["日期"]), "bal": pd.to_numeric(x["融资余额"], errors="coerce"),
                              "buy": pd.to_numeric(x["融资买入额"], errors="coerce"), "mkt": name[7:9]})
            parts.append(x)
    p = CACHE / "misc_margin_sh_sse.parquet"
    if p.exists():
        x = pd.read_parquet(p)
        x = pd.DataFrame({"date": pd.to_datetime(x["信用交易日期"].astype(str)), "bal": pd.to_numeric(x["融资余额"], errors="coerce"),
                          "buy": pd.to_numeric(x["融资买入额"], errors="coerce"), "mkt": "sh"})
        parts.append(x)
    p = CACHE / "misc_margin_sz_szse.parquet"
    if p.exists():
        x = pd.read_parquet(p)
        x = pd.DataFrame({"date": pd.to_datetime(x["日期"].astype(str)), "bal": pd.to_numeric(x["融资余额"], errors="coerce"),
                          "buy": pd.to_numeric(x["融资买入额"], errors="coerce"), "mkt": "sz"})
        parts.append(x)
    if not parts:
        return pd.DataFrame()
    # 各来源单位不一（元、万元、亿元）：按量级统一成元。两市融资余额是万亿元级，单市也在千亿元以上
    fixed = []
    for x in parts:
        x = x.dropna()
        med = x["bal"].median()
        k = 1.0
        for cand in (1.0, 1e4, 1e8):
            if 1e10 <= med * cand <= 5e13:
                k = cand
                break
        x[["bal", "buy"]] = x[["bal", "buy"]] * k
        fixed.append(x)
    m = pd.concat(fixed).dropna().drop_duplicates(["date", "mkt"], keep="last")
    m = m.pivot_table(index="date", columns="mkt", values=["bal", "buy"], aggfunc="last").ffill(limit=3)
    out = pd.DataFrame({"bal": m["bal"].sum(axis=1, min_count=2), "buy": m["buy"].sum(axis=1, min_count=2)})
    return out.dropna()


def emotion(m: pd.DataFrame) -> pd.Series:
    """第 4 节：按退潮、高潮、冰点、发酵、修复的顺序检查，都不满足保持前一阶段。"""
    st, prev, hist = [], None, []
    Z5 = m["Z"].shift(5)
    for i, (d, r) in enumerate(m.iterrows()):
        recent = hist[-10:]
        cond = None
        if any(x in ("发酵", "高潮") for x in recent) and (r["H"] <= r["H5"] / 2 or r["E"] <= -0.02) and r["B"] >= 0.40:
            cond = "退潮"
        elif r["PZ"] >= 0.85 and r["PV"] >= 0.80 and r["H"] >= 6:
            cond = "高潮"
        elif r["PZ"] <= 0.20 and (r["D"] >= 20 or r["E"] <= -0.02) and r["H"] <= 3:
            cond = "冰点"
        elif 0.50 <= r["PZ"] <= 0.85 and r["H"] >= 4 and r["E"] >= 0.01:
            cond = "发酵"
        elif prev in ("冰点", "退潮") and r["E"] >= 0 and r["Z"] > (Z5.iloc[i] if pd.notna(Z5.iloc[i]) else np.inf):
            cond = "修复"
        cur = cond or prev
        st.append(cur)
        hist.append(cur)
        prev = cur
    return pd.Series(st, index=m.index)


def money_effect(m: pd.DataFrame) -> pd.Series:
    """第 3 节：四项投票。"""
    votes = pd.DataFrame(index=m.index)
    votes["a"] = np.select([m["med_r20"] > 0.03, m["med_r20"] < -0.03], [1, -1], 0)
    votes["b"] = np.select([m["above20"] > 0.60, m["above20"] < 0.35], [1, -1], 0)
    votes["c"] = np.select([m["nh_nl60"] > 0.05, m["nh_nl60"] < -0.05], [1, -1], 0)
    votes["d"] = np.select([m["strong_follow"] > 0.005, m["strong_follow"] < -0.015], [1, -1], 0)
    pos, neg = (votes == 1).sum(axis=1), (votes == -1).sum(axis=1)
    return pd.Series(np.select([(pos >= 3) & (neg == 0), neg >= 2], ["顺风", "逆风"], "一般"), index=m.index)


def background(idx: pd.Series, m: pd.DataFrame) -> pd.Series:
    """第 7 节大势背景（不含政策和汇率修正，这一版没有政策分）。"""
    ma60 = idx.rolling(60).mean()
    up = (idx > ma60) & (ma60 > ma60.shift(10)) & (m["above60"].reindex(idx.index) > 0.50)
    dn = (idx < ma60) & (ma60 < ma60.shift(10)) & (m["above60"].reindex(idx.index) < 0.40)
    return pd.Series(np.select([up, dn], ["顺风", "逆风"], "中性"), index=idx.index)


def market_state(idx: pd.Series, m: pd.DataFrame) -> pd.Series:
    """第 7 节市场状态：每天重判，新状态连续 5 天成立才切换。"""
    ma = idx.rolling(250).mean()
    a250 = m["above250"].reindex(idx.index)
    raw = pd.Series(np.select([(idx > ma) & (ma > ma.shift(20)) & (a250 > 0.5),
                               (idx < ma) & (ma < ma.shift(20)) & (a250 < 0.4)], ["上升", "下降"], "震荡"), index=idx.index)
    out, cur, run, cand = [], "震荡", 0, None
    for v in raw:
        if v == cur:
            run, cand = 0, None
        elif v == cand:
            run += 1
            if run >= 5:
                cur, run, cand = v, 0, None
        else:
            cand, run = v, 1
        out.append(cur)
    return pd.Series(out, index=idx.index)


def tops(idx: pd.Series, m: pd.DataFrame, mg: pd.DataFrame) -> pd.DataFrame:
    """第 5 节波段顶部 T1–T4（T5–T7 这一版没有）。"""
    t = pd.DataFrame(index=idx.index)
    near = idx >= idx.rolling(60).max() * 0.97
    amt5 = m["amount"].reindex(idx.index).rolling(5).mean()
    t["T1"] = near & (amt5 <= amt5.rolling(60).max() * 0.80)
    a20 = m["above20"].reindex(idx.index)
    t["T2"] = near & (a20 <= a20.shift(20) - 0.15)
    if len(mg):
        share = (mg["buy"] / m["amount"].reindex(mg.index)).rolling(5).mean().reindex(idx.index)
        bal = mg["bal"].reindex(idx.index)
        t["T3"] = (share <= share.rolling(60).max() - 0.015) & (bal < bal.shift(10))
    else:
        t["T3"] = False
    ts = m["top5_share"].reindex(idx.index).rolling(5).mean()
    t["T4"] = ts >= ts.rolling(250, min_periods=120).quantile(0.9)
    n = t[["T1", "T2", "T3", "T4"]].fillna(False).sum(axis=1)
    # 过热背景：融资余额 / 流通市值 和 换手率（成交额 / 流通市值）都在 5 年 80% 分位以上（流通市值由个股算）
    hot = pd.Series(False, index=idx.index)
    if "float_mv" in m.columns and len(mg):
        lev = (mg["bal"].reindex(idx.index) / m["float_mv"].reindex(idx.index))
        turn = (m["amount"] / m["float_mv"]).reindex(idx.index).rolling(20).mean()
        hot = (lev >= lev.rolling(1220, min_periods=500).quantile(0.8)) & (turn >= turn.rolling(1220, min_periods=500).quantile(0.8))
    raw = np.select([n >= 3, (n >= 1) | hot], ["顶部信号", "风险积累"], "正常")
    t["top_raw"] = raw
    # 信号消失 5 个交易日后才降档
    lvl = {"正常": 0, "风险积累": 1, "顶部信号": 2}
    names = {v: k for k, v in lvl.items()}
    out, cur, calm = [], 0, 0
    for v in raw:
        x = lvl[v]
        if x >= cur:
            cur, calm = x, 0
        else:
            calm += 1
            if calm >= 5:
                cur, calm = x, 0
        out.append(names[cur])
    t["top"] = out
    t["n_top"] = n
    return t


def bottoms(idx: pd.Series, m: pd.DataFrame, mg: pd.DataFrame, i1000: pd.Series, i2000: pd.Series) -> pd.DataFrame:
    """第 5 节波段底部：恐慌 P、确认 C、市场底、小盘底（政策底这一版没有）。"""
    b = pd.DataFrame(index=idx.index)
    dd = idx / idx.rolling(250, min_periods=60).max() - 1
    a20 = m["above20"].reindex(idx.index)
    amt = m["amount"].reindex(idx.index)
    trig = (m["D"].reindex(idx.index) >= 300) | (amt <= amt.rolling(60).min()) | (a20 < 0.10)
    b["P"] = (dd <= -0.15) & (trig.rolling(10, min_periods=1).max() > 0)
    ma60 = idx.rolling(60).mean()
    amt5, amt20 = amt.rolling(5).mean(), amt.rolling(20).mean()
    c1 = (idx > ma60) & (amt5 > amt20 * 1.2)
    c2 = (a20 > 0.60) & (a20.rolling(20).min() < 0.15)
    c3 = pd.Series(False, index=idx.index)        # 新主线：这一版没有
    if len(mg):
        bal = mg["bal"].reindex(idx.index)
        c4 = (bal > bal.shift(10)) & (bal.shift(10) < bal.shift(30))
    else:
        c4 = pd.Series(False, index=idx.index)
    b["C"] = (c1.astype(int) + c2.astype(int) + c3.astype(int) + c4.astype(int).fillna(0)) >= 2
    b["market_bottom"] = b["P"].rolling(60, min_periods=1).max().astype(bool) & b["C"]
    # 小盘底：中证1000、中证2000 都站回 60 日线且放量（用全市场成交额代替），同时宽度扩散
    sm = pd.Series(False, index=idx.index)
    if len(i1000) and len(i2000):
        x1, x2 = i1000.reindex(idx.index), i2000.reindex(idx.index)
        sm = (x1 > x1.rolling(60).mean()) & (x2 > x2.rolling(60).mean()) & (amt5 > amt20 * 1.2) & c2
    b["small_bottom"] = sm
    b["drawdown"] = dd
    return b


def main():
    m = pd.read_parquet(CACHE / "market_daily.parquet")
    idx = read_index("000985")
    idx = idx[idx.index.isin(m.index)]
    mg = read_margin()
    st = pd.DataFrame(index=idx.index)
    mm = m.reindex(idx.index)
    st["emotion"] = emotion(mm)
    st["money"] = money_effect(mm)
    st["background"] = background(idx, mm)
    st["market_state"] = market_state(idx, mm)
    st = st.join(tops(idx, mm, mg)).join(bottoms(idx, mm, mg, read_index("000852"), read_index("932000")))
    st["index"] = idx
    st["ew_index"] = mm["ew_index"]
    st.to_parquet(CACHE / "states_daily.parquet")
    print(st.tail(3).T, flush=True)


if __name__ == "__main__":
    sys.exit(main())
