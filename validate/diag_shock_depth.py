"""冲击事件评估、下跌深度判断：出方案之前先数一数样本（2026-12-09）。

只数次数和列事实，不看任何“信号之后怎样”的对比：
  1. 冲击日：几种定义各有多少天、多少段，落在什么背景里；
  2. 下跌的轮次：2010 年以来中证全指从高点跌 10% 以上的有多少轮，各跌到多深、多久见底
     （这是历史事实表，报告里以后也照这个表写“历史对照”）。
规则和过关标准等用户看过方案后再写定、再检验。
输出：results/validation/diag_shock_depth.md、diag_shock_depth.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from states import CACHE, ROOT, read_index  # noqa: E402
import top_tiers as TT  # noqa: E402

H0 = pd.Timestamp("2010-01-01")
MAIN0 = pd.Timestamp("2016-01-01")


def episodes(flag: pd.Series, gap: int = 10) -> pd.Series:
    """连着出现的算一段：前 gap 个交易日里没有出现过的那一天算一段的第一天。"""
    f = flag.fillna(False).astype(bool)
    prev = f.shift(1, fill_value=False).rolling(gap, min_periods=1).max().astype(bool)
    return f & ~prev


def rounds(idx: pd.Series, down: float = 0.10, up: float = 0.20) -> list[dict]:
    """下跌的轮次：从高点跌 down 以上算一轮；从低点反弹 up 以上，或者涨过这一轮的高点，这一轮才算结束。"""
    v, dates = idx.values, idx.index
    out, mode = [], "up"
    pk, tr = 0, 0
    for i in range(1, len(v)):
        if mode == "up":
            if v[i] > v[pk]:
                pk = i
            elif v[i] <= v[pk] * (1 - down):
                mode, tr = "down", i
        else:
            if v[i] < v[tr]:
                tr = i
            elif v[i] >= v[tr] * (1 + up) or v[i] > v[pk]:
                out.append((pk, tr, True))
                mode, pk = "up", i
    if mode == "down":
        out.append((pk, tr, False))
    res = []
    for p, t, done in out:
        seg = v[p: t + 1] / v[p] - 1
        row = {"peak": dates[p], "trough": dates[t], "depth": float(v[t] / v[p] - 1), "days": int(t - p), "finished": done}
        for x in (0.10, 0.15, 0.20, 0.25, 0.30):
            hit = np.flatnonzero(seg <= -x)
            row[f"d{int(x * 100)}"] = int(p + hit[0]) if len(hit) else None
        row["_p"], row["_t"] = p, t
        res.append(row)
    return res


def main():
    m = pd.read_parquet(CACHE / "market_daily.parquet")
    idx = read_index("000985")
    idx = idx[idx.index.isin(m.index)]
    mm = m.reindex(idx.index)
    st = pd.read_parquet(CACHE / "states_daily.parquet").reindex(idx.index)
    ret = idx.pct_change()
    r3 = idx / idx.shift(3) - 1
    ma60 = idx.rolling(60).mean()
    dd250 = idx / idx.rolling(250, min_periods=60).max() - 1
    t2 = TT.tier2(idx, mm, st["market_bottom"].fillna(False))
    # 趋势转坏是否生效中（报出后到解除之间）
    above5 = (idx > ma60).rolling(5).sum() == 5
    active, on = [], False
    for i in range(len(idx)):
        if on and (above5.iloc[i] or bool(st["market_bottom"].fillna(False).iloc[i])):
            on = False
        if t2.iloc[i]:
            on = True
        active.append(on)
    active = pd.Series(active, index=idx.index)

    defs = {
        "A 中证全指单日跌 3% 以上": ret <= -0.03,
        "B 中证全指单日跌 2.5% 以上": ret <= -0.025,
        "C 跌停 200 家以上": mm["D"] >= 200,
        "D 中证全指 3 个交易日累计跌 6% 以上": r3 <= -0.06,
    }
    defs["E 冲击日（A、C、D 任一条）"] = defs["A 中证全指单日跌 3% 以上"] | defs["C 跌停 200 家以上"] | defs["D 中证全指 3 个交易日累计跌 6% 以上"]
    span = idx.index >= H0
    yrs = (idx.index.max() - H0).days / 365.25
    L = ["# 冲击事件评估、下跌深度判断：出方案前的样本统计（只数次数，不看之后怎样）", "",
         f"数据：中证全指，{H0:%Y-%m-%d} 到 {idx.index.max():%Y-%m-%d}，共 {int(span.sum())} 个交易日。", "",
         "## 一、冲击日有多少", "",
         "“一段”= 前 10 个交易日里没有出现过冲击日的那一天。", "",
         "| 定义 | 天数 | 段数 | 平均每年几段 | 2010–2015 段数 | 2016 至今 段数 |", "|---|---|---|---|---|---|"]
    rep = {"shock_defs": {}, "through": f"{idx.index.max():%Y-%m-%d}"}
    for k, f in defs.items():
        f = f & span
        ep = episodes(f)
        a, b = int(ep[ep.index < MAIN0].sum()), int(ep[ep.index >= MAIN0].sum())
        L.append(f"| {k} | {int(f.sum())} | {int(ep.sum())} | {ep.sum() / yrs:.1f} | {a} | {b} |")
        rep["shock_defs"][k] = {"days": int(f.sum()), "episodes": int(ep.sum()), "ep_2010_2015": a, "ep_2016_now": b}

    E = defs["E 冲击日（A、C、D 任一条）"] & span
    ep = episodes(E)
    prev_state = st["market_state"].shift(1)
    prev_above = (idx > ma60).shift(1, fill_value=False)
    prev_active = active.shift(1, fill_value=False)
    prev_dd = dd250.shift(1)
    d = pd.DataFrame({"ep": ep, "state": prev_state, "above60": prev_above, "t2": prev_active, "dd": prev_dd})[ep]
    L += ["", "## 二、冲击发生时的背景（按 E 的每段第一天，看前一个交易日）", "",
          "| 背景 | 段数 |", "|---|---|"]
    ctx = {}
    for s in ("上升", "震荡", "下降"):
        ctx[f"市场状态 {s}"] = int((d["state"] == s).sum())
    ctx["在 60 日线上方"] = int(d["above60"].sum())
    ctx["在 60 日线下方"] = int((~d["above60"]).sum())
    ctx["趋势转坏已生效"] = int(d["t2"].sum())
    ctx["趋势转坏未生效"] = int((~d["t2"]).sum())
    ctx["离一年高点不到 5%"] = int((d["dd"] > -0.05).sum())
    ctx["离一年高点 5%–15%"] = int(((d["dd"] <= -0.05) & (d["dd"] > -0.15)).sum())
    ctx["离一年高点 15% 以上"] = int((d["dd"] <= -0.15).sum())
    for k, v in ctx.items():
        L.append(f"| {k} | {v} |")
    rep["context"] = ctx
    by_year = d.groupby(d.index.year).size()
    L += ["", "各年段数：" + "、".join(f"{y} 年 {n}" for y, n in by_year.items()), "",
          "每段第一天：" + "、".join(f"{x:%Y-%m-%d}" for x in d.index), ""]
    rep["episode_dates"] = [f"{x:%Y-%m-%d}" for x in d.index]

    # 下跌的轮次
    ix = idx[idx.index >= H0]
    rs = rounds(ix)
    v = ix.values
    L += ["## 三、下跌的轮次（历史事实）", "",
          "一轮 = 从高点跌 10% 以上；从低点反弹 20% 以上，或涨过这一轮的高点，才算结束。", "",
          "| 高点 | 低点 | 跌幅 | 高点到低点的交易日 | 跌满 10% 的日子 | 跌满 20% 的日子 | 结束了吗 |", "|---|---|---|---|---|---|---|"]
    dt = lambda i: "" if i is None else f"{ix.index[i]:%Y-%m-%d}"
    for r in rs:
        L.append(f"| {r['peak']:%Y-%m-%d} | {r['trough']:%Y-%m-%d} | {r['depth']:.0%} | {r['days']} | {dt(r['d10'])} | {dt(r['d20'])} | {'是' if r['finished'] else '还在这一轮里'} |")
    L += ["", "跌到某个幅度以后，历史上最终跌到哪里（只算已经结束的轮次）：", "",
          "| 已经跌了 | 轮数 | 最终跌幅中位数 | 最浅 | 最深 | 之后又跌的中位数 | 到最低点还要多少个交易日（中位数） | 最终跌满 20% 的轮数 | 最终跌满 30% 的轮数 |",
          "|---|---|---|---|---|---|---|---|---|"]
    fin = [r for r in rs if r["finished"]]
    tab = {}
    for x in (10, 15, 20, 25, 30):
        g = [r for r in fin if r[f"d{x}"] is not None]
        if not g:
            continue
        depth = np.array([r["depth"] for r in g])
        more = np.array([v[r["_t"]] / v[r[f"d{x}"]] - 1 for r in g])
        days = np.array([r["_t"] - r[f"d{x}"] for r in g])
        tab[x] = {"n": len(g), "median": float(np.median(depth)), "min": float(depth.max()), "max": float(depth.min()),
                  "more_median": float(np.median(more)), "days_median": float(np.median(days)),
                  "to20": int((depth <= -0.20).sum()), "to30": int((depth <= -0.30).sum())}
        t = tab[x]
        L.append(f"| {x}% | {t['n']} | {t['median']:.0%} | {t['min']:.0%} | {t['max']:.0%} | {t['more_median']:.0%} | {t['days_median']:.0f} | {t['to20']} | {t['to30']} |")
    rep["rounds"] = [{k: (f"{val:%Y-%m-%d}" if isinstance(val, pd.Timestamp) else val) for k, val in r.items() if not k.startswith("_")} for r in rs]
    rep["reach_table"] = tab
    cur = [r for r in rs if not r["finished"]]
    if cur:
        c = cur[-1]
        L += ["", f"现在这一轮：高点 {c['peak']:%Y-%m-%d}，到目前最低 {c['trough']:%Y-%m-%d}（{c['depth']:.0%}），"
              f"最新收盘比高点 {v[-1] / v[c['_p']] - 1:.0%}。"]
    out = ROOT / "results" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "diag_shock_depth.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "diag_shock_depth.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
