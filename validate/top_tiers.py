"""第 3 步补充：顶部按用户的卖法做成两档（用户 2026-12-09 同意）。

用户的卖法：“卖在人声鼎沸处”，分仓卖——到阶段高点先卖一部分，趋势要坏再卖一部分。
所以顶部不再预测哪天见顶，改为两档提示：第一档“人声鼎沸”（涨着就报），第二档“趋势转坏”。
规则、假设和过关标准写在 PRE_REGISTERED 里，跑之前写定，只跑一次。
这是顶部的第三次设计（前两次：事前预警 T1–T7、见顶确认），结论里会写明。
输出：results/validation/top_tiers.md、top_tiers.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from states import CACHE, ROOT, read_index, read_margin  # noqa: E402

RNG = np.random.default_rng(2026120917)
N_PERM = 1000
H0, H1 = pd.Timestamp("2010-01-01"), pd.Timestamp("2015-12-31")
MAIN0 = pd.Timestamp("2016-01-01")
W1, W5 = 250, 1250          # 近一年、近五年（交易日）
HORIZON, BAR = 20, 0.05     # 之后 20 个交易日内，先跌 5% 还是先涨 5%

PRE_REGISTERED = """## 规则、假设和过关标准（跑之前写定，2026-12-09）

这是顶部的第三次设计：第一次是事前预警（T1–T7），第二次是“见顶确认”，都没过关。试得越多，碰巧过关的可能越大，结论要打折看。

### 第一档：人声鼎沸（涨着就报，不等拐头）

**大盘热度**：下面六项各自算它在近 250 个交易日里的分位（至少 120 天的数据），取平均：
1. 换手率：两市成交额 ÷ 流通市值，5 日均值；
2. 融资买入额占两市成交额的比例，5 日均值（2010 年 3 月两融开通前没有，就用其余五项）；
3. 涨停家数，5 日均值；
4. 最高连板高度，近 5 日最高；
5. 站上 20 日线的个股比例；
6. 中证全指高出 60 日线的幅度。

热度 ≥ 0.90 报第一档；连续成立的日子算一段，以第一天计。同样六项换成近 1250 个交易日的分位、平均 ≥ 0.95 时加注“大级别过热”（只描述）。

**主线热度**：当天是主线的申万二级行业，下面五项各自在本行业近 250 个交易日里的分位取平均：成交占比（5 日均值）、20 日涨幅、涨停或创 20 日新高的个股比例（5 日均值）、站上 20 日线的个股比例、行业指数高出 60 日线的幅度。≥ 0.90 报该主线的第一档。

**检验（用途是“先卖一部分”，所以问卖了之后是先给你更低的价，还是先涨上去）**：
从报警那天收盘算起，之后 20 个交易日里，是先跌到 −5% 还是先涨到 +5%（20 天里两边都没碰到的不计）。
这个比较不受波动大小影响：没有预示作用时，先跌的比例应该和平时差不多。
- **H1 大盘**：每段第一天“先跌”的比例，比全部交易日的这个比例高 15 个百分点以上；信号整段随机错开 1000 次，同样高或更高的不超过 5%。主样本 2016 年至今要达标，2010–2015 年方向一致（高于该段平时）。
- **H2 主线**：每段第一天“先跌”的比例，比同一天随机抽一个行业高 15 个百分点以上；随机抽 1000 次，同样高或更高的不超过 5%。同样 2016 年至今达标、2010–2015 年方向一致。
  （2016 年以后“强度前 5 的行业之后跑输”已经看过，主线热度和强度有重叠，H2 在 2016 年以后的结果要打折看。）
- 只报告：之后 20 天的涨跌中位数，报警后最多又涨了多少（卖早的代价）。

### 第二档：趋势转坏

中证全指连续 3 个交易日收在 60 日线下方，且比近 120 个交易日的最高收盘低 5% 以上，且站上 20 日线的个股不到 40%。
报出后不重复报，直到中证全指连续 5 个交易日站回 60 日线，或者市场底确认。

**检验（风险控制的标准）**：把 2010 年以来中证全指从高点跌 20% 以上的每一轮大跌找出来（高点到低点，中间没有 20% 以上的反弹）。
第二档的报警日如果落在“高点”到“第一次跌满 10%”之间，算“及时报出”。
- **H3**：2010 年至今，及时报出的比例 ≥ 70%；把报警日整段随机错开 1000 次，同样高或更高的不超过 5%。
- 只报告：假警报（报出后 60 个交易日内，中证全指没有再比报警日低 5% 以上）一年几次，假警报之后 60 天平均涨了多少（少赚多少）。
- 描述：每轮大跌之前 60 个交易日内有没有出现过第一档（人声鼎沸）。
"""


def pct_rank(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w, min_periods=min(120, w)).rank(pct=True)


def first_passage(level: np.ndarray, h: int = HORIZON, bar: float = BAR) -> np.ndarray:
    """1 = 先跌到 −bar；0 = 先涨到 +bar；NaN = h 天内都没碰到或数据不够。"""
    n = len(level)
    out = np.full(n, np.nan)
    for i in range(n - 1):
        seg = level[i + 1: i + 1 + h] / level[i] - 1
        if len(seg) == 0 or np.isnan(level[i]):
            continue
        dn = np.where(seg <= -bar)[0]
        up = np.where(seg >= bar)[0]
        if len(dn) == 0 and len(up) == 0:
            continue
        if len(dn) and (len(up) == 0 or dn[0] < up[0]):
            out[i] = 1.0
        else:
            out[i] = 0.0
    return out


def first_days(flag: pd.Series) -> pd.Series:
    f = flag.fillna(False).astype(bool)
    return f & ~f.shift(1, fill_value=False)


def shift_test(first: pd.Series, outcome: pd.Series, lo, hi, need: float) -> dict:
    fd = first[(first.index >= lo) & (first.index <= hi)]
    oc = outcome.reindex(fd.index)
    ok = oc.notna()
    base = float(oc[ok].mean())
    sel = fd & ok
    n = int(sel.sum())
    if n == 0:
        return {"n": 0, "base": round(base, 3), "pass": False}
    hit = float(oc[sel].mean())
    arr_f, arr_o, arr_ok = fd.values, oc.values, ok.values
    cnt = 0
    for _ in range(N_PERM):
        k = int(RNG.integers(60, max(61, len(arr_f) - 60)))
        s = np.roll(arr_f, k) & arr_ok
        if s.sum() and np.nanmean(arr_o[s]) >= hit:
            cnt += 1
    p = cnt / N_PERM
    return {"n": n, "hit": round(hit, 3), "base": round(base, 3), "p": p, "pass": bool(hit >= base + need and p <= 0.05),
            "dates": [f"{d:%Y-%m-%d}" for d in fd.index[sel]]}


def market_heat(idx: pd.Series, m: pd.DataFrame, mg: pd.DataFrame) -> pd.DataFrame:
    amt = m["amount"]
    x = pd.DataFrame(index=idx.index)
    x["turn"] = (amt / m["float_mv"]).rolling(5).mean()
    if len(mg):
        # 融资买入额第二天才公布：最新一天没有数时用最近一个已算出的 5 日均值（最多往前 3 天，2026-12-26 起）。
        # 之前实盘最新一天这一项是空的，热度只按其余 5 项平均，和第二天补齐后的数能差 0.07 左右。历史每天都有数，不受影响。
        x["mbuy"] = (mg["buy"].reindex(idx.index) / amt).rolling(5).mean().ffill(limit=3)
    x["zt"] = m["Z"].rolling(5).mean()
    x["h5"] = m["H"].rolling(5).max()
    x["a20"] = m["above20"]
    x["dev60"] = idx / idx.rolling(60).mean() - 1
    out = pd.DataFrame(index=idx.index)
    out["heat"] = pd.concat({c: pct_rank(x[c], W1) for c in x.columns}, axis=1).mean(axis=1, skipna=True)
    out["heat5y"] = pd.concat({c: pct_rank(x[c], W5) for c in x.columns}, axis=1).mean(axis=1, skipna=True)
    out["tier1"] = out["heat"] >= 0.90
    out["big_hot"] = out["heat5y"] >= 0.95
    return out


def mainline_heat() -> pd.DataFrame:
    ml = pd.read_parquet(CACHE / "mainline_daily.parquet",
                        columns=["date", "l2", "level", "amt_share5", "r20", "zt_or_hi", "above20", "is_main"])
    ml = ml.sort_values(["l2", "date"]).reset_index(drop=True)
    g = ml.groupby("l2")
    ml["zt5"] = g["zt_or_hi"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    ml["dev60"] = ml["level"] / g["level"].transform(lambda s: s.rolling(60, min_periods=40).mean()) - 1
    parts = []
    for c in ("amt_share5", "r20", "zt5", "above20", "dev60"):
        parts.append(g[c].transform(lambda s: pct_rank(s, W1)))
    ml["heat"] = pd.concat(parts, axis=1).mean(axis=1, skipna=True)
    ml["fp"] = np.nan
    for _, ix in ml.groupby("l2").groups.items():
        ml.loc[ix, "fp"] = first_passage(ml.loc[ix, "level"].to_numpy(dtype=float))
    ml["alert"] = ml["is_main"].fillna(False).astype(bool) & (ml["heat"] >= 0.90)
    prev = ml.groupby("l2")["alert"].shift(1, fill_value=False).astype(bool)
    ml["first"] = ml["alert"] & ~prev
    return ml


def h2_test(ml: pd.DataFrame, lo, hi) -> dict:
    d = ml[(ml["date"] >= lo) & (ml["date"] <= hi) & ml["fp"].notna()]
    al = d[d["first"]]
    if al.empty:
        return {"n": 0, "pass": False}
    hit = float(al["fp"].mean())
    by_day = {k: v["fp"].to_numpy() for k, v in d.groupby("date")}
    days = al["date"].tolist()
    base = float(np.mean([by_day[x].mean() for x in days]))
    cnt = 0
    for _ in range(N_PERM):
        draw = np.mean([by_day[x][RNG.integers(len(by_day[x]))] for x in days])
        cnt += draw >= hit
    p = cnt / N_PERM
    return {"n": int(len(al)), "hit": round(hit, 3), "base_same_day": round(base, 3), "p": p,
            "pass": bool(hit >= base + 0.15 and p <= 0.05)}


def big_declines(idx: pd.Series, thr: float = 0.20) -> list[dict]:
    """20% 的之字形：高点之后跌 20% 以上算一轮，直到从低点反弹 20% 以上才开始找下一轮。"""
    v, dates = idx.values, idx.index
    out, mode = [], "up"
    pk_i, tr_i = 0, 0
    for i in range(1, len(v)):
        if mode == "up":
            if v[i] > v[pk_i]:
                pk_i = i
            elif v[i] <= v[pk_i] * (1 - thr):
                mode, tr_i = "down", i
        else:
            if v[i] < v[tr_i]:
                tr_i = i
            elif v[i] >= v[tr_i] * (1 + thr):
                out.append((pk_i, tr_i))
                mode, pk_i = "up", i
    if mode == "down":
        out.append((pk_i, tr_i))
    res = []
    for p_i, t_i in out:
        seg = v[p_i: t_i + 1] / v[p_i] - 1
        d10 = p_i + int(np.argmax(seg <= -0.10))
        res.append({"peak": dates[p_i], "d10": dates[d10], "trough": dates[t_i], "depth": float(v[t_i] / v[p_i] - 1)})
    return res


def tier2(idx: pd.Series, m: pd.DataFrame, mb: pd.Series) -> pd.Series:
    ma60 = idx.rolling(60).mean()
    below3 = (idx < ma60).rolling(3).sum() == 3
    dd120 = idx / idx.rolling(120, min_periods=60).max() - 1
    cond = below3 & (dd120 <= -0.05) & (m["above20"] < 0.40)
    above5 = (idx > ma60).rolling(5).sum() == 5
    sig = pd.Series(False, index=idx.index)
    armed = True
    for i, d in enumerate(idx.index):
        if not armed and (above5.iloc[i] or bool(mb.iloc[i])):
            armed = True
        if armed and cond.iloc[i]:
            sig.iloc[i] = True
            armed = False
    return sig


def catch_rate(sig: pd.Series, decl: list[dict]) -> float:
    if not decl:
        return np.nan
    hits = [bool(sig[(sig.index >= e["peak"]) & (sig.index <= e["d10"])].any()) for e in decl]
    return float(np.mean(hits))


def main():
    m = pd.read_parquet(CACHE / "market_daily.parquet")
    idx = read_index("000985")
    idx = idx[idx.index.isin(m.index)]
    idx = idx[idx.index >= "2009-01-01"]
    mm = m.reindex(idx.index)
    mg = read_margin()
    st = pd.read_parquet(CACHE / "states_daily.parquet")
    mb = st["market_bottom"].reindex(idx.index).fillna(False)
    end = idx.index.max()

    # 第一档：大盘
    hm = market_heat(idx, mm, mg)
    fp = pd.Series(first_passage(idx.to_numpy(dtype=float)), index=idx.index)
    f1 = first_days(hm["tier1"])
    h1_main = shift_test(f1, fp, MAIN0, end, 0.15)
    h1_held = shift_test(f1, fp, H0, H1, 0.15)
    h1_pass = bool(h1_main["pass"] and h1_held.get("n", 0) > 0 and h1_held["hit"] > h1_held["base"])
    r20 = idx.shift(-20) / idx - 1
    up_max = pd.Series([np.nanmax(idx.values[i + 1: i + 21] / idx.values[i] - 1) if i + 1 < len(idx) else np.nan
                        for i in range(len(idx))], index=idx.index)
    t1_days = idx.index[f1 & (idx.index >= H0)]
    t1_list = [{"date": f"{d:%Y-%m-%d}", "heat": round(float(hm.at[d, "heat"]), 2), "big": bool(hm.at[d, "big_hot"]),
                "fp": None if pd.isna(fp[d]) else int(fp[d]),
                "r20": None if pd.isna(r20[d]) else round(float(r20[d]), 3),
                "up_max20": None if pd.isna(up_max[d]) else round(float(up_max[d]), 3)} for d in t1_days]

    # 第一档：主线
    ml = mainline_heat()
    h2_main, h2_held = h2_test(ml, MAIN0, end), h2_test(ml, H0, H1)
    h2_pass = bool(h2_main["pass"] and h2_held.get("n", 0) > 0 and h2_held["hit"] > h2_held["base_same_day"])

    # 第二档
    sig = tier2(idx, mm, mb)
    decl = [e for e in big_declines(idx[idx.index >= H0])]
    obs = catch_rate(sig, decl)
    cnt = 0
    arr = sig.values
    for _ in range(N_PERM):
        k = int(RNG.integers(60, len(arr) - 60))
        cnt += catch_rate(pd.Series(np.roll(arr, k), index=sig.index), decl) >= obs
    h3_p = cnt / N_PERM
    h3_pass = bool(obs >= 0.70 and h3_p <= 0.05)
    s_days = sig.index[sig & (sig.index >= H0)]
    lo60 = pd.Series([np.nanmin(idx.values[i + 1: i + 61] / idx.values[i] - 1) if i + 1 < len(idx) else np.nan
                      for i in range(len(idx))], index=idx.index)
    r60 = idx.shift(-60) / idx - 1
    t2_list = []
    for d in s_days:
        full = idx.index.get_loc(d) + 60 < len(idx)
        false_alarm = bool(full and lo60[d] > -0.05)
        t2_list.append({"date": f"{d:%Y-%m-%d}", "dd120": round(float(idx[d] / idx[:d].tail(120).max() - 1), 3),
                        "further_low60": None if pd.isna(lo60[d]) else round(float(lo60[d]), 3),
                        "r60": None if pd.isna(r60[d]) else round(float(r60[d]), 3), "false_alarm": false_alarm})
    years = (end - H0).days / 365.25
    fa = [x for x in t2_list if x["false_alarm"]]
    for e in decl:
        e["caught"] = bool(sig[(sig.index >= e["peak"]) & (sig.index <= e["d10"])].any())
        pk = hm.index.get_loc(e["peak"])
        e["tier1_before"] = bool(hm["tier1"].iloc[max(0, pk - 60): pk + 1].any())
        sd = sig.index[sig & (sig.index >= e["peak"]) & (sig.index <= e["trough"])]
        e["first_signal"] = f"{sd[0]:%Y-%m-%d}" if len(sd) else None
        e["dd_at_signal"] = round(float(idx[sd[0]] / idx[e["peak"]] - 1), 3) if len(sd) else None

    rep = {"H1": {"main_2016_now": h1_main, "held_2010_2015": h1_held, "pass": h1_pass},
           "H2": {"main_2016_now": h2_main, "held_2010_2015": h2_held, "pass": h2_pass},
           "H3": {"catch": obs, "p": h3_p, "pass": h3_pass, "n_declines": len(decl),
                  "false_alarms": len(fa), "false_per_year": round(len(fa) / years, 2),
                  "false_mean_r60": round(float(np.nanmean([x["r60"] for x in fa if x["r60"] is not None])), 3) if fa else None},
           "tier1_days_share": round(float(hm["tier1"][hm.index >= H0].mean()), 3),
           "tier1": t1_list, "tier2": t2_list,
           "declines": [{**e, "peak": f"{e['peak']:%Y-%m-%d}", "d10": f"{e['d10']:%Y-%m-%d}", "trough": f"{e['trough']:%Y-%m-%d}",
                         "depth": round(e["depth"], 3)} for e in decl]}

    pc = lambda x: "" if x is None else f"{x:.0%}"
    sp = lambda x: "" if x is None else f"{x:+.1%}"
    def row(lbl, v, base_key="base"):
        if v.get("n", 0) == 0:
            return f"| {lbl} | 0 |  |  |  |"
        return f"| {lbl} | {v['n']} | {v['hit']:.0%} | {v[base_key]:.0%} | {v['p']:.3f} |"
    L = ["# 第 3 步补充：顶部两档（人声鼎沸 / 趋势转坏）的检验", "", PRE_REGISTERED, "## 结果", "",
         "### 第一档：人声鼎沸", "",
         f"大盘热度 ≥ 0.90 的交易日占 {rep['tier1_days_share']:.0%}（2010 年至今）。", "",
         "| 检验 | 段数 | 之后先跌 5% 的比例 | 平时（或同日随机行业） | 随机检验 p |", "|---|---|---|---|---|",
         row("H1 大盘，2016 至今（判定）", h1_main), row("H1 大盘，2010–2015（看方向）", h1_held),
         row("H2 主线，2016 至今（判定）", h2_main, "base_same_day"), row("H2 主线，2010–2015（看方向）", h2_held, "base_same_day"),
         "", f"H1 结论：{'**过关**' if h1_pass else '不过关'}；H2 结论：{'**过关**' if h2_pass else '不过关'}", "",
         "大盘第一档每段第一天：", "", "| 日期 | 热度 | 大级别过热 | 之后先跌 5%？ | 之后 20 日涨跌 | 之后 20 日内最多再涨 |", "|---|---|---|---|---|---|"]
    for x in t1_list:
        L.append(f"| {x['date']} | {x['heat']} | {'是' if x['big'] else ''} | {'' if x['fp'] is None else ('先跌' if x['fp'] else '先涨')} | {sp(x['r20'])} | {sp(x['up_max20'])} |")
    L += ["", "### 第二档：趋势转坏", "",
          f"2010 年以来跌 20% 以上的大跌 {len(decl)} 轮；及时报出（跌满 10% 之前）的比例 {pc(obs)}，随机检验 p = {h3_p:.3f}。"
          f"H3 结论：{'**过关**' if h3_pass else '不过关'}", "",
          f"假警报 {len(fa)} 次，平均每年 {rep['H3']['false_per_year']} 次；假警报之后 60 天平均涨跌 {sp(rep['H3']['false_mean_r60'])}。", "",
          "| 大跌高点 | 低点 | 跌幅 | 第二档第一次报出 | 报出时已跌 | 及时 | 高点前 60 个交易日内有第一档 |", "|---|---|---|---|---|---|---|"]
    for e in rep["declines"]:
        L.append(f"| {e['peak']} | {e['trough']} | {e['depth']:.0%} | {e['first_signal'] or '没报'} | {sp(e['dd_at_signal'])} | "
                 f"{'是' if e['caught'] else '否'} | {'是' if e['tier1_before'] else '否'} |")
    L += ["", "第二档每次报出：", "", "| 日期 | 报出时距 120 日高点 | 之后 60 日内最低 | 之后 60 日涨跌 | 假警报 |", "|---|---|---|---|---|"]
    for x in t2_list:
        L.append(f"| {x['date']} | {sp(x['dd120'])} | {sp(x['further_low60'])} | {sp(x['r60'])} | {'是' if x['false_alarm'] else ''} |")
    out = ROOT / "results" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "top_tiers.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "top_tiers.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
