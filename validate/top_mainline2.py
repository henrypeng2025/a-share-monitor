"""顶部提示第一档·主线过热：加“涨了一大段”条件后检验一次（用户 2026-12-09 同意）。

原因：原口径只看主线热度（和本行业自己过去一年比），弱市里一个小反弹也会报；2016 年以来报过 796 段，
2026-12-09 报的白酒Ⅱ 20 日只涨了 2.7%。这和用户要的“阶段到了最热的时候才报”对不上。
规则、假设和过关标准写在 PRE_REGISTERED 里，跑之前写定，只跑一次。
输出：results/validation/top_mainline2.md、top_mainline2.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import top_tiers as TT  # noqa: E402
from states import ROOT  # noqa: E402

TT.RNG = np.random.default_rng(2026120921)
RALLY_WIN, RALLY_MIN = 60, 0.20
ALT = (0.15, 0.25, 0.30)          # 只描述，不判定

PRE_REGISTERED = """## 规则、假设和过关标准（跑之前写定，2026-12-09）

这是第一档·主线过热的第二个口径。顶部已经试过四次设计（事前预警 T1–T7、见顶确认、两档、本次），试得越多，碰巧过关的可能越大，结论要打折看。

### 新口径

第一档·主线过热 = 下面三条同时成立：
1. 当天是主线（判定规则第 2 节）；
2. 主线热度 ≥ 0.90（五项在本行业近 250 个交易日里的分位取平均，和原口径相同）；
3. **涨了一大段**：行业指数（成分股等权）比近 60 个交易日的最低收盘高 20% 以上。

只满足 1、2 两条的，主线表里标“偏热”，不进顶部提示。连续成立的日子算一段，以第一天计。
20% 是事先定的一个整数，不按结果挑；15%、25%、30% 只列出来看，不用来判定。

### 检验（和原口径的 H2 相同）

从每段第一天收盘算起，之后 20 个交易日里，行业指数先跌到 −5% 还是先涨到 +5%（两边都没碰到的不计）。
- **H2b**：每段第一天“先跌”的比例，比同一天随机抽一个行业高 15 个百分点以上；随机抽 1000 次，同样高或更高的不超过 5%。
  2016 年至今要达标，2010–2015 年方向一致（高于同日随机行业）。
- 只报告：每年几段；之后 20 天涨跌中位数；之后 20 天内最多再涨多少（卖早的代价）；
  之后 60 天内有没有比报警日低 5% 以上的价格（卖一部分之后，有没有更低的价接回来），和同一天随机行业比。
- 和原口径（只看 1、2 两条）的同样数字放在一起比较。
"""


def fwd_max(s: pd.Series, h: int) -> pd.Series:
    """之后 h 个交易日（不含当天）的最高值；窗口不满的记 NaN。"""
    t = s.shift(-1)
    return t[::-1].rolling(h, min_periods=h).max()[::-1]


def fwd_min(s: pd.Series, h: int) -> pd.Series:
    t = s.shift(-1)
    return t[::-1].rolling(h, min_periods=h).min()[::-1]


def add_cols(ml: pd.DataFrame) -> pd.DataFrame:
    ml = ml.sort_values(["l2", "date"]).reset_index(drop=True)
    g = ml.groupby("l2")["level"]
    ml["lo60"] = g.transform(lambda s: s.rolling(RALLY_WIN, min_periods=40).min())
    ml["rally60"] = ml["level"] / ml["lo60"] - 1
    ml["r20_fwd"] = g.shift(-20) / ml["level"] - 1
    ml["up20"] = g.transform(lambda s: fwd_max(s, 20)) / ml["level"] - 1
    ml["dn60"] = g.transform(lambda s: fwd_min(s, 60)) / ml["level"] - 1
    ml["lower5_60"] = (ml["dn60"] <= -0.05).where(ml["dn60"].notna())
    return ml


def with_rule(ml: pd.DataFrame, thr: float | None) -> pd.DataFrame:
    x = ml.copy()
    base = x["is_main"].fillna(False).astype(bool) & (x["heat"] >= 0.90)
    x["alert"] = base if thr is None else base & (x["rally60"] >= thr)
    prev = x.groupby("l2")["alert"].shift(1, fill_value=False).astype(bool)
    x["first"] = x["alert"] & ~prev
    return x


def describe(x: pd.DataFrame, lo, hi) -> dict:
    d = x[(x["date"] >= lo) & (x["date"] <= hi)]
    al = d[d["first"]]
    years = max((hi - lo).days / 365.25, 0.1)
    if al.empty:
        return {"n": 0, "per_year": 0.0}
    same_day = d[d["date"].isin(al["date"])].groupby("date")["lower5_60"].mean()
    return {"n": int(len(al)), "per_year": round(len(al) / years, 1),
            "r20_median": round(float(al["r20_fwd"].median()), 3),
            "up20_median": round(float(al["up20"].median()), 3),
            "lower5_60": round(float(al["lower5_60"].mean()), 3),
            "lower5_60_same_day": round(float(al["date"].map(same_day).mean()), 3)}


def main():
    ml = add_cols(TT.mainline_heat())
    end = ml["date"].max()
    lo_all, main0, h0, h1 = pd.Timestamp("2010-01-01"), TT.MAIN0, TT.H0, TT.H1

    new = with_rule(ml, RALLY_MIN)
    old = with_rule(ml, None)
    h2b_main, h2b_held = TT.h2_test(new, main0, end), TT.h2_test(new, h0, h1)
    h2b_pass = bool(h2b_main["pass"] and h2b_held.get("n", 0) > 0 and h2b_held["hit"] > h2b_held["base_same_day"])

    desc = {"新口径（≥20%）": {"2016 至今": describe(new, main0, end), "2010–2015": describe(new, h0, h1)},
            "原口径（只看热度）": {"2016 至今": describe(old, main0, end), "2010–2015": describe(old, h0, h1)}}
    alt = {}
    for t in ALT:
        a = with_rule(ml, t)
        alt[f"{t:.0%}"] = {"2016 至今": describe(a, main0, end), "2010–2015": describe(a, h0, h1)}

    # 最近两年每段第一天（新口径）
    l2n = {}
    p = ROOT / "data" / "manual" / "sw_l2_names.csv"
    if p.exists():
        nm = pd.read_csv(p, dtype=str)
        l2n = dict(zip(nm["l2"], nm["name"]))
    recent = new[new["first"] & (new["date"] >= end - pd.Timedelta(days=730))].sort_values("date")
    rec_list = [{"date": f"{r.date:%Y-%m-%d}", "name": l2n.get(r.l2, r.l2), "heat": round(float(r.heat), 2),
                 "rally60": round(float(r.rally60), 3),
                 "fp": None if pd.isna(r.fp) else int(r.fp),
                 "r20": None if pd.isna(r.r20_fwd) else round(float(r.r20_fwd), 3),
                 "up20": None if pd.isna(r.up20) else round(float(r.up20), 3)} for r in recent.itertuples()]
    share_hot_rally = float((ml.loc[ml["is_main"].fillna(False).astype(bool) & (ml["heat"] >= 0.9), "rally60"] >= RALLY_MIN).mean())

    rep = {"rule": {"rally_window": RALLY_WIN, "rally_min": RALLY_MIN},
           "H2b": {"main_2016_now": h2b_main, "held_2010_2015": h2b_held, "pass": h2b_pass},
           "describe": desc, "alternatives_not_judged": alt,
           "share_of_hot_mainline_days_with_rally": round(share_hot_rally, 3),
           "recent_two_years": rec_list}

    pc = lambda x: "—" if x is None else f"{x:.0%}"
    sp = lambda x: "—" if x is None else f"{x:+.1%}"
    def trow(lbl, v):
        if v.get("n", 0) == 0:
            return f"| {lbl} | 0 | | | |"
        return f"| {lbl} | {v['n']} | {v['hit']:.0%} | {v['base_same_day']:.0%} | {v['p']:.3f} |"
    def drow(lbl, v):
        if v.get("n", 0) == 0:
            return f"| {lbl} | 0 | 0 | | | | |"
        return (f"| {lbl} | {v['n']} | {v['per_year']} | {sp(v['r20_median'])} | {sp(v['up20_median'])} | "
                f"{pc(v['lower5_60'])} | {pc(v['lower5_60_same_day'])} |")
    L = ["# 顶部提示第一档·主线过热：加“涨了一大段”条件后的检验", "", PRE_REGISTERED, "## 结果", "",
         f"主线热度 ≥ 0.90 的日子里，同时比近 60 日低点高 20% 以上的占 {share_hot_rally:.0%}。", "",
         "| 检验 | 段数 | 之后先跌 5% 的比例 | 同日随机行业 | 随机检验 p |", "|---|---|---|---|---|",
         trow("H2b 新口径，2016 至今（判定）", h2b_main), trow("H2b 新口径，2010–2015（看方向）", h2b_held), "",
         f"H2b 结论：{'**过关**' if h2b_pass else '不过关'}", "",
         "### 和原口径比（只描述）", "",
         "| 口径与时段 | 段数 | 每年 | 之后 20 日涨跌中位数 | 之后 20 日内最多再涨（中位数） | 之后 60 日内有比报警日低 5% 的价 | 同日随机行业 |",
         "|---|---|---|---|---|---|---|"]
    for k, v in desc.items():
        for per, x in v.items():
            L.append(drow(f"{k}，{per}", x))
    L += ["", "其他门槛（只列出来看，不用来判定）：", "",
          "| 门槛与时段 | 段数 | 每年 | 之后 20 日涨跌中位数 | 之后 20 日内最多再涨（中位数） | 之后 60 日内有比报警日低 5% 的价 | 同日随机行业 |",
          "|---|---|---|---|---|---|---|"]
    for k, v in alt.items():
        for per, x in v.items():
            L.append(drow(f"{k}，{per}", x))
    L += ["", "最近两年新口径每段第一天：", "", "| 日期 | 行业 | 热度 | 比 60 日低点高 | 之后先跌 5%？ | 之后 20 日涨跌 | 之后 20 日内最多再涨 |",
          "|---|---|---|---|---|---|---|"]
    for x in rec_list:
        L.append(f"| {x['date']} | {x['name']} | {x['heat']} | {sp(x['rally60'])} | "
                 f"{'' if x['fp'] is None else ('先跌' if x['fp'] else '先涨')} | {sp(x['r20'])} | {sp(x['up20'])} |")
    out = ROOT / "results" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "top_mainline2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "top_mainline2.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
