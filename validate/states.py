"""第 3 步：按判定规则 v0.5 把每天的状态算出来（情绪周期、赚钱效应、大势、市场状态、顶底信号）。

输入：data/cache/market_daily.parquet、misc_index_csindex.parquet、misc_margin_*.parquet
输出：data/cache/states_daily.parquet

政策事件来自 data/manual/policy_events.csv（第 8 节，初版）；稳市资金来自上交所 ETF 份额（深市没有历史）。
主线结果来自 mainline.py（要先运行），用于顶部 T6 和底部“新主线”条件。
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
    s = pd.Series(pd.to_numeric(df["收盘"], errors="coerce").values, index=pd.to_datetime(df["日期"].astype(str).str.slice(0, 10), format="mixed", errors="coerce"))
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
        x = pd.DataFrame({"date": pd.to_datetime(x["信用交易日期"].astype(str).str.slice(0, 10), format="mixed", errors="coerce"), "bal": pd.to_numeric(x["融资余额"], errors="coerce"),
                          "buy": pd.to_numeric(x["融资买入额"], errors="coerce"), "mkt": "sh"})
        parts.append(x)
    p = CACHE / "misc_margin_sz_szse.parquet"
    if p.exists():
        x = pd.read_parquet(p)
        x = pd.DataFrame({"date": pd.to_datetime(x["日期"].astype(str).str.slice(0, 10), format="mixed", errors="coerce"), "bal": pd.to_numeric(x["融资余额"], errors="coerce"),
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


def policy_events() -> pd.DataFrame:
    p = ROOT / "data" / "manual" / "policy_events.csv"
    if not p.exists():
        return pd.DataFrame(columns=["date", "score", "cooling"])
    e = pd.read_csv(p)
    e["date"] = pd.to_datetime(e["date"])
    return e


def etf_groups(idx: pd.Series) -> pd.DataFrame:
    """上交所宽基 ETF 按四组算净申购比例：只比较前后两天都存在的基金（新基金上市、清盘不算申购赎回），
    比例 = 份额变化之和 ÷ 起点份额之和。返回列：大盘_5、大盘_10、小盘_5 等。"""
    p = CACHE / "misc_etf_sse_shares.parquet"
    if not p.exists():
        return pd.DataFrame(index=idx.index)
    e = pd.read_parquet(p)
    e["date"] = pd.to_datetime(e["统计日期"].astype(str).str.slice(0, 10), format="mixed", errors="coerce")
    e["shares"] = pd.to_numeric(e["基金份额"], errors="coerce")
    e["code"] = e["基金代码"].astype(str)
    name = e["基金简称"].astype(str)
    e["grp"] = np.select([name.str.contains("上证50|沪深300|300ETF|^50ETF|180ETF"),
                          name.str.contains("中证500|500ETF"),
                          name.str.contains("中证1000|1000ETF|中证2000|2000ETF"),
                          name.str.contains("科创50|科创板50|创业板")], ["大盘", "中盘", "小盘", "成长"], "")
    e = e[e["grp"] != ""].dropna(subset=["date", "shares"])
    grp_of = e.sort_values("date").groupby("code")["grp"].last()
    S = e.pivot_table(index="date", columns="code", values="shares", aggfunc="last").sort_index()
    out = pd.DataFrame(index=S.index)
    for k in (5, 10):
        prev = S.shift(k)
        both = S.notna() & prev.notna()
        delta = (S - prev).where(both)
        base = prev.where(both)
        for g in ("大盘", "中盘", "小盘", "成长"):
            cols = [c for c in S.columns if grp_of.get(c) == g]
            if cols:
                out[f"{g}_{k}"] = delta[cols].sum(axis=1, min_count=1) / base[cols].sum(axis=1, min_count=1)
    return out.reindex(idx.index)


EMO_DEFAULT = {"tc_B": 0.40, "ice_PZ": 0.20, "ice_H": 3, "ice_D": 20, "fer_E": 0.01, "fer_H": 4}


def mainline_signals(idx: pd.Series) -> pd.DataFrame:
    """从主线结果（mainline.py）算顶部 T6 和底部“新主线”条件。
    T6：当前主线中过半处在分歧或退潮，且近 10 个交易日没有新主线进入启动。
    新主线：近 10 个交易日有新主线出现（成为主线的第 1 天）。"""
    p = CACHE / "mainline_daily.parquet"
    out = pd.DataFrame({"T6": False, "new_main": False}, index=idx.index)
    if not p.exists():
        return out
    ml = pd.read_parquet(p, columns=["date", "is_main", "stage", "days_main"])
    ml = ml[ml["is_main"].fillna(False)]
    if ml.empty:
        return out
    n = ml.groupby("date").size()
    weak = ml[ml["stage"].isin(["分歧", "退潮"])].groupby("date").size()
    born = ml[ml["days_main"] == 1].groupby("date").size()
    n, weak = n.reindex(idx.index).fillna(0), weak.reindex(idx.index).fillna(0)
    born10 = born.reindex(idx.index).fillna(0).rolling(10, min_periods=1).sum()
    out["T6"] = (n > 0) & (weak > n / 2) & (born10 == 0)
    out["new_main"] = born10 > 0
    return out


def emotion_params() -> dict:
    """判定规则第 4 节的阈值。按频率校准过的值存在 data/manual/emotion_params.json（只看各阶段出现的频率，不看涨跌）。"""
    p = ROOT / "data" / "manual" / "emotion_params.json"
    out = dict(EMO_DEFAULT)
    if p.exists():
        import json
        out.update({k: v for k, v in json.loads(p.read_text(encoding="utf-8")).get("params", {}).items() if k in out})
    return out


def emotion(m: pd.DataFrame, prm: dict | None = None) -> pd.Series:
    """第 4 节：按退潮、高潮、冰点、发酵、修复的顺序检查，都不满足保持前一阶段。"""
    q = dict(EMO_DEFAULT)
    q.update(prm or {})
    st, prev, hist = [], None, []
    Z5 = m["Z"].shift(5).values
    cols = ["H", "H5", "E", "B", "PZ", "PV", "D", "Z"]
    arr = m[cols].to_numpy(dtype=float)
    for i in range(len(arr)):
        H, H5, E, B, PZ, PV, D, Z = arr[i]
        recent = hist[-10:]
        cond = None
        if any(x in ("发酵", "高潮") for x in recent) and (H <= H5 / 2 or E <= -0.02) and B >= q["tc_B"]:
            cond = "退潮"
        elif PZ >= 0.85 and PV >= 0.80 and H >= 6:
            cond = "高潮"
        elif PZ <= q["ice_PZ"] and (D >= q["ice_D"] or E <= -0.02) and H <= q["ice_H"]:
            cond = "冰点"
        elif 0.50 <= PZ <= 0.85 and H >= q["fer_H"] and E >= q["fer_E"]:
            cond = "发酵"
        elif prev in ("冰点", "退潮") and E >= 0 and Z > (Z5[i] if not np.isnan(Z5[i]) else np.inf):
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
    """第 7 节大势背景的基础判定（政策和汇率修正在 background_adjust 里做）。"""
    ma60 = idx.rolling(60).mean()
    up = (idx > ma60) & (ma60 > ma60.shift(10)) & (m["above60"].reindex(idx.index) > 0.50)
    dn = (idx < ma60) & (ma60 < ma60.shift(10)) & (m["above60"].reindex(idx.index) < 0.40)
    return pd.Series(np.select([up, dn], ["顺风", "逆风"], "中性"), index=idx.index)


def read_cnh() -> pd.Series:
    """离岸人民币（美元兑人民币）收盘，新浪日线，缓存 misc_cnh_sina。数值上升 = 人民币贬值。"""
    p = CACHE / "misc_cnh_sina.parquet"
    if not p.exists():
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    x = pd.read_parquet(p)
    s = pd.Series(pd.to_numeric(x["close"], errors="coerce").values,
                  index=pd.to_datetime(x["date"].astype(str).str.slice(0, 10), format="mixed", errors="coerce"))
    s = s[s.index.notna()].dropna().sort_index()
    return s[~s.index.duplicated(keep="last")]


def policy_decayed(index: pd.DatetimeIndex, ev: pd.DataFrame, half: int = 20, window: int = 60) -> pd.Series:
    """政策事件分按交易日衰减后的累计：事件后 t 个交易日贡献 = 分数 × 0.5^(t/half)，只算近 window 个交易日内的事件。
    非交易日公布的事件从下一个交易日算起（t = 0）。"""
    out = np.zeros(len(index))
    if ev is None or not len(ev):
        return pd.Series(out, index=index)
    for d, sc in zip(pd.to_datetime(ev["date"]), pd.to_numeric(ev["score"], errors="coerce")):
        if pd.isna(sc) or sc == 0:
            continue
        i = index.searchsorted(d)
        if i >= len(index):
            continue
        t = np.arange(min(window, len(index) - i))
        out[i:i + len(t)] += sc * 0.5 ** (t / half)
    return pd.Series(out, index=index)


def background_adjust(bg: pd.Series, idx: pd.Series, ev: pd.DataFrame, cnh: pd.Series) -> pd.DataFrame:
    """第 7 节修正：政策事件分 60 日累计（衰减后）不高于 −3，或离岸人民币 60 个交易日贬值超过 3%，顺风降为中性。
    只改顺风→中性，不动逆风和中性。离岸人民币当天没有就用最近一个值（最多往前 3 天）。"""
    pol = policy_decayed(idx.index, ev)
    c = cnh.reindex(idx.index, method="ffill", limit=3) if len(cnh) else pd.Series(np.nan, index=idx.index)
    dep = c / c.shift(60) - 1
    why = pd.Series("", index=idx.index, dtype=object)
    why[pol <= -3] = "政策事件分 60 日累计（衰减后）不高于 −3"
    cnh_bad = dep > 0.03
    why[cnh_bad & (why == "")] = "离岸人民币 60 个交易日贬值超过 3%"
    why[cnh_bad & (pol <= -3)] = "政策事件分 60 日累计不高于 −3，且离岸人民币 60 个交易日贬值超过 3%"
    hit = (bg == "顺风") & (why != "")
    return pd.DataFrame({"background": bg.where(~hit, "中性"), "background_raw": bg,
                         "background_why": why.where(hit, ""), "bg_policy60": pol, "bg_cnh60": dep}, index=idx.index)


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


def tops(idx: pd.Series, m: pd.DataFrame, mg: pd.DataFrame, ev: pd.DataFrame | None = None,
         ms: pd.DataFrame | None = None) -> pd.DataFrame:
    """第 5 节波段顶部 T1–T6（T7 只提示不计数）。"""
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
    t["T5"] = False
    if ev is not None and len(ev):
        cool = pd.Series(0, index=idx.index)
        for d in ev.loc[ev["cooling"] == 1, "date"]:
            pos = idx.index.searchsorted(d)
            if pos < len(idx):
                cool.iloc[pos: pos + 20] = 1
        t["T5"] = cool.astype(bool)
    t["T6"] = ms["T6"] if ms is not None else False
    n = t[["T1", "T2", "T3", "T4", "T5", "T6"]].fillna(False).sum(axis=1)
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


def bottoms(idx: pd.Series, m: pd.DataFrame, mg: pd.DataFrame, i1000: pd.Series, i2000: pd.Series,
            ev: pd.DataFrame | None = None, etf: pd.DataFrame | None = None, ms: pd.DataFrame | None = None) -> pd.DataFrame:
    """第 5 节波段底部：恐慌 P、确认 C、政策底、市场底、小盘底、二次探底，以及稳市资金托底。"""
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
    # “有新主线”一项按主线规则几乎每天成立，起不到确认作用，2026-12-09 用户同意去掉（判定规则 v0.7）
    if len(mg):
        # 融资余额第二天才公布：当天没有就用最近一个已公布的值（最多往前 3 天），和摘要里显示的第三项一致。
        # 2026-12-10 前这里不往前补，实盘里最新一天这一项永远不成立，阶段和摘要显示对不上。
        bal = mg["bal"].reindex(idx.index, method="ffill", limit=3)
        c4 = (bal > bal.shift(10)) & (bal.shift(10) < bal.shift(30))
    else:
        c4 = pd.Series(False, index=idx.index)
    b["C"] = (c1.astype(int) + c2.astype(int) + c4.astype(int).fillna(0)) >= 2
    b["market_bottom"] = b["P"].rolling(60, min_periods=1).max().astype(bool) & b["C"]
    # 小盘底：中证1000、中证2000 都站回 60 日线且放量（用全市场成交额代替），同时宽度扩散
    sm = pd.Series(False, index=idx.index)
    if len(i1000) and len(i2000):
        x1, x2 = i1000.reindex(idx.index), i2000.reindex(idx.index)
        sm = (x1 > x1.rolling(60).mean()) & (x2 > x2.rolling(60).mean()) & (amt5 > amt20 * 1.2) & c2
    b["small_bottom"] = sm
    # 中证 2000 / 1000 当天没有数时这一项判断不了（2026-12-12 起单独标出来，不当成“未确认”）
    b["small_bottom_known"] = (i1000.reindex(idx.index).notna() & i2000.reindex(idx.index).notna()) if len(i1000) and len(i2000) else False
    b["drawdown"] = dd

    # 稳市资金：指数当天跌超 1% 或 5 天跌超 3%，同时某组上交所 ETF 近 5 日净申购比例
    # 高于该组自己过去 250 个交易日的 99% 分位（2026-12-09 由固定的 2% 改为按频率定，判定规则 v0.8）
    r1, r5 = idx.pct_change(), idx.pct_change(5)
    weak = (r1 < -0.01) | (r5 < -0.03)
    for gname, col in (("大盘", "prop_large"), ("小盘", "prop_small")):
        if etf is not None and f"{gname}_5" in etf.columns:
            x = etf[f"{gname}_5"]
            thr = x.rolling(250, min_periods=120).quantile(0.99).shift(1)
            b[col] = weak & (x > thr) & (x > 0)
        else:
            b[col] = False
    if etf is not None and "大盘_10" in etf.columns:
        b["T7"] = (idx / idx.shift(20) - 1 > 0.10) & (etf["大盘_10"] <= -0.05)
    else:
        b["T7"] = False

    # 政策底：恐慌 P 之后 60 个交易日内，第一次 +2 政策事件、稳市资金公开增持或托底成立；60 天内不重复认定
    plus2 = pd.Series(False, index=idx.index)
    if ev is not None and len(ev):
        for d in ev.loc[ev["score"] >= 2, "date"]:
            pos = idx.index.searchsorted(d)
            if pos < len(idx):
                plus2.iloc[pos] = True
    trigger = plus2 | b["prop_large"] | b["prop_small"]
    p_recent = b["P"].rolling(60, min_periods=1).max().astype(bool)
    pol = pd.Series(False, index=idx.index)
    pre_low = pd.Series(np.nan, index=idx.index)
    second = pd.Series(False, index=idx.index)
    last = -10**9
    vals = idx.values
    for i in range(len(idx)):
        if trigger.iloc[i] and p_recent.iloc[i] and i - last >= 60:
            pol.iloc[i] = True
            last = i
            low = vals[max(0, i - 20): i + 1].min()
            pre_low.iloc[i: i + 60] = low
    second = idx < pre_low
    b["policy_bottom"] = pol
    b["policy_pre_low"] = pre_low
    b["second_dip"] = second
    stage = np.where(b["market_bottom"], "市场底确认",
                     np.where(pre_low.notna(), "政策底已现", np.where(p_recent, "恐慌已现", "未见底")))
    b["bottom_stage"] = stage
    return b


def main():
    m = pd.read_parquet(CACHE / "market_daily.parquet")
    idx = read_index("000985")
    idx = idx[idx.index.isin(m.index)]
    mg = read_margin()
    st = pd.DataFrame(index=idx.index)
    mm = m.reindex(idx.index)
    st["emotion"] = emotion(mm, emotion_params())
    st["money"] = money_effect(mm)
    ev = policy_events()
    st = st.join(background_adjust(background(idx, mm), idx, ev, read_cnh()))
    st["market_state"] = market_state(idx, mm)
    etf = etf_groups(idx)
    ms = mainline_signals(idx)
    st = st.join(tops(idx, mm, mg, ev, ms)).join(bottoms(idx, mm, mg, read_index("000852"), read_index("932000"), ev, etf, ms))
    st["index"] = idx
    st["ew_index"] = mm["ew_index"]
    st.to_parquet(CACHE / "states_daily.parquet")
    print(st.tail(3).T, flush=True)


if __name__ == "__main__":
    sys.exit(main())
