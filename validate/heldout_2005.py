"""2005–2009 年样本外检验：市场底、顶部第二档“趋势转坏”（用户 2026-12-11 同意）。

这段历史在定规则时完全没有用过（第 3 步的数据从 2009 年开始，2009 年只是预热），是一次全新的样本外检验。
规则直接调用每天报告用的同一份代码（states.bottoms、top_tiers.tier2），一个数字都不改。
假设和过关标准写在 PRE_REGISTERED 里，跑之前写定，只跑一次；结果出来后不改规则、不改标准。
输入：data/cache2005/（history/download_2005.py 下载的，只在 Actions 缓存里）
输出：results/validation/heldout_2005.md、heldout_2005.json（只有统计数字）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import questions as q  # noqa: E402
from panel import load_stocks, market_daily, stock_flags  # noqa: E402
from states import bottoms  # noqa: E402
from top_tiers import big_declines, catch_rate, tier2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE5 = ROOT / "data" / "cache2005"
OUT = ROOT / "results" / "validation"
RNG = np.random.default_rng(2026121105)
N_PERM = 1000
LO, HI = pd.Timestamp("2005-04-01"), pd.Timestamp("2009-12-31")     # 判定窗口（之前是 60 日均线的预热）
WARM_PEAK = pd.Timestamp("2005-07-01")                                # 早于这天的大跌高点，规则还没预热好，不计入判定

PRE_REGISTERED = """## 规则、假设和过关标准（跑之前写定，2026-12-11）

**为什么检验这段**：2005–2009 年在定规则时完全没有用过，是全新的样本外数据，包括 2005 年、2008 年两个大底和 2007–2008 年的大跌。
规则调用每天报告用的同一份代码，一个数字都不改；结果出来后不改规则、不改标准；只跑一次。

**和现行规则的两处客观差别（数据所限，不是改规则）**：
- 融资融券 2010-03-31 才开通，市场底确认的三项里“融资余额先降后升”这一项在 2010 年以前永远不成立，
  所以这段的市场底要“站回 60 日线且放量”和“宽度从 15% 以下升到 60% 以上”两项都满足，比现行规则严。
- 恐慌条件里“跌停 300 家以上”是绝对数。2005–2009 年 A 股只有 1300–1600 只（现在 5000 多只），300 家跌停相对更难达到；按规则原样用，不改。

**窗口**：信号只看 2005-04-01 至 2009-12-31（之前是均线预热）；之后的涨跌用中证全指算到 2010 年 6 月。
指数用中证全指（000985），个股宽度、跌停家数、成交额用 2010 年以前上市的全部股票（含已退市的）。

### H-B05 市场底
每段市场底确认的第一天，之后 60 个交易日中证全指上涨的比例，和窗口内全部交易日的基础比例比。
**过关**：比基础比例高 15 个百分点以上，且把信号整段随机错开 1000 次、比例同样高或更高的不超过 5%（和第 3 步同一方法）。
20 日只作参考。另外列出每段确认之后 20、60 个交易日的涨跌和 60 日内的最大回撤，以及 2005 年、2008 年两个大底附近有没有确认。

### H-T05 顶部第二档“趋势转坏”
用和第 3 步相同的“20% 之字形”找出中证全指跌 20% 以上的每一轮大跌（高点到低点，中间没有 20% 以上的反弹）。
计入判定的：高点不早于 2005-07-01（预热），而且第一次跌满 10% 的那天不晚于 2009-12-31（整段“及时”窗口都在这段新数据里；
跨进 2010 年的那一轮已经算在第 3 步的样本里，只列出、不计入）。
第二档的报出日落在“高点”到“第一次跌满 10%”之间，算“及时报出”。
**过关**：及时报出的比例 ≥ 70%，且把报出日整段随机错开 1000 次、同样高或更高的不超过 5%（和第 3 步 H3 同一标准）。
大跌轮数可能只有几轮，随机检验很难达到 5%；照实报告，不因此放宽。
只报告：假警报（报出后 60 个交易日内，中证全指没有再比报出日低 5% 以上）一年几次、之后 60 天平均涨跌；每轮大跌报出时已跌多少。
"""


def window(s: pd.Series, lo=LO, hi=HI) -> pd.Series:
    return s[(s.index >= lo) & (s.index <= hi)]


def read_index5(code: str) -> pd.Series:
    df = pd.read_parquet(CACHE5 / "misc_index_csindex.parquet")
    df = df[df["index"].astype(str) == code]
    s = pd.Series(pd.to_numeric(df["收盘"], errors="coerce").values,
                  index=pd.to_datetime(df["日期"].astype(str).str.slice(0, 10), errors="coerce"))
    s = s[~s.index.duplicated()].sort_index().dropna()
    return s[s.index.dayofweek < 5]


def main():
    q.RNG = RNG
    print("读取个股日线…", flush=True)
    df = stock_flags(load_stocks(CACHE5 / "stocks.parquet"))
    m = market_daily(df)
    idx_all = read_index5("000985")
    idx = idx_all[idx_all.index.isin(m.index) & (idx_all.index <= HI)]
    mm = m.reindex(idx.index)
    no_margin = pd.DataFrame({"bal": pd.Series(dtype=float)})
    b = bottoms(idx, mm, no_margin, pd.Series(dtype=float), pd.Series(dtype=float))

    f60 = q.fwd(idx_all, 60).reindex(idx.index)
    f20 = q.fwd(idx_all, 20).reindex(idx.index)
    dd60 = q.fwd_maxdd(idx_all, 60).reindex(idx.index)
    up60, up20 = (f60 > 0).where(f60.notna()), (f20 > 0).where(f20.notna())

    # H-B05
    mb = b["market_bottom"].fillna(False).astype(bool)
    hb60 = q.event_test(window(mb), window(up60), "diff")
    hb20 = q.event_test(window(mb), window(up20), "diff")
    first_mb = mb & ~mb.shift(1, fill_value=False)
    mb_list = [{"date": f"{d:%Y-%m-%d}", "dd250": round(float(b.at[d, "drawdown"]), 3),
                "r20": None if pd.isna(f20[d]) else round(float(f20[d]), 3),
                "r60": None if pd.isna(f60[d]) else round(float(f60[d]), 3),
                "maxdd60": None if pd.isna(dd60[d]) else round(float(dd60[d]), 3)}
               for d in idx.index[first_mb & (idx.index >= LO)]]
    p_first = b["P"] & ~b["P"].shift(1, fill_value=False)
    comp = {"P_segments": int(window(p_first).sum()), "P_days": int(window(b["P"]).sum()),
            "C_days": int(window(b["C"]).sum()), "market_bottom_days": int(window(mb).sum()),
            "limit_down_300_days": int(window(mm["D"] >= 300).sum()),
            "above20_below_10pct_days": int(window(mm["above20"] < 0.10).sum())}

    # H-T05
    sig = tier2(idx, mm, mb)
    decl_all = big_declines(idx_all[idx_all.index >= "2005-01-01"])
    judged = [e for e in decl_all if e["peak"] >= WARM_PEAK and e["d10"] <= HI]
    others = [e for e in decl_all if e not in judged and e["peak"] <= HI]
    sig_w = window(sig, idx.index.min(), HI)
    obs = catch_rate(sig_w, judged)
    cnt = 0
    arr = sig_w.values
    if judged:
        for _ in range(N_PERM):
            k = int(RNG.integers(60, len(arr) - 60))
            cnt += catch_rate(pd.Series(np.roll(arr, k), index=sig_w.index), judged) >= obs
    ht_p = cnt / N_PERM if judged else None
    ht_pass = bool(judged and obs >= 0.70 and ht_p <= 0.05)
    lo60 = q.fwd_maxdd(idx_all, 60).reindex(idx.index)
    s_days = idx.index[sig & (idx.index >= LO)]
    t2 = []
    for d in s_days:
        full = not pd.isna(lo60[d])
        t2.append({"date": f"{d:%Y-%m-%d}", "dd120": round(float(idx[d] / idx[:d].tail(120).max() - 1), 3),
                   "further_low60": None if pd.isna(lo60[d]) else round(float(lo60[d]), 3),
                   "r60": None if pd.isna(f60[d]) else round(float(f60[d]), 3),
                   "false_alarm": bool(full and lo60[d] > -0.05)})
    fa = [x for x in t2 if x["false_alarm"]]
    years = (HI - LO).days / 365.25

    def decl_row(e):
        sd = sig.index[sig & (sig.index >= e["peak"]) & (sig.index <= e["trough"])]
        return {"peak": f"{e['peak']:%Y-%m-%d}", "d10": f"{e['d10']:%Y-%m-%d}", "trough": f"{e['trough']:%Y-%m-%d}",
                "depth": round(float(e["depth"]), 3),
                "caught": bool(sig[(sig.index >= e["peak"]) & (sig.index <= e["d10"])].any()),
                "first_signal": f"{sd[0]:%Y-%m-%d}" if len(sd) else None,
                "dd_at_signal": round(float(idx[sd[0]] / idx_all[e["peak"]] - 1), 3) if len(sd) else None}

    rep = {"H_B05": {"up60": hb60, "up20": hb20, "pass": bool(hb60["pass"]), "list": mb_list, "components": comp},
           "H_T05": {"n_judged": len(judged), "catch": None if not judged else round(obs, 3), "p": ht_p, "pass": ht_pass,
                     "declines": [decl_row(e) for e in judged], "not_judged": [decl_row(e) for e in others],
                     "signals": t2, "false_alarms": len(fa), "false_per_year": round(len(fa) / years, 2),
                     "false_mean_r60": round(float(np.nanmean([x["r60"] for x in fa if x["r60"] is not None])), 3) if fa else None},
           "panel": {"days": int(len(idx)), "stocks_avg": round(float(mm["n"].mean())),
                     "from": f"{idx.index.min():%Y-%m-%d}", "to": f"{idx.index.max():%Y-%m-%d}"}}

    pc = lambda x: "" if x is None else f"{x:.0%}"
    sp = lambda x: "" if x is None else f"{x:+.1%}"

    def trow(lbl, v):
        if v.get("n", 0) == 0:
            return f"| {lbl} | 0 |  | {v.get('base', 0):.0%} |  | 没出现过 |"
        return f"| {lbl} | {v['n']} | {v['hit']:.0%} | {v['base']:.0%} | {v['p']:.3f} | {'过关' if v['pass'] else '不过关'} |"

    L = ["# 2005–2009 年样本外检验：市场底、趋势转坏", "", PRE_REGISTERED, "## 结果", "",
         f"样本：{rep['panel']['from']} 至 {rep['panel']['to']}，{rep['panel']['days']} 个交易日，平均每天 {rep['panel']['stocks_avg']} 只股票计入宽度。", "",
         "### H-B05 市场底", "", "| 项目 | 段数 | 命中比例 | 基础比例 | 随机检验 p | 结论 |", "|---|---|---|---|---|---|",
         trow("**60 日后上涨（判定）**", hb60), trow("20 日后上涨（参考）", hb20), "",
         f"H-B05 结论：{'**过关**' if rep['H_B05']['pass'] else '不过关'}", "",
         f"组成部分（窗口内）：恐慌 {comp['P_segments']} 段 {comp['P_days']} 天；确认条件成立 {comp['C_days']} 天；"
         f"跌停 ≥ 300 家 {comp['limit_down_300_days']} 天；站上 20 日线不到 10% {comp['above20_below_10pct_days']} 天。", "",
         "| 市场底确认 | 当时距 250 日高点 | 之后 20 日 | 之后 60 日 | 60 日内最大回撤 |", "|---|---|---|---|---|"]
    for x in mb_list:
        L.append(f"| {x['date']} | {sp(x['dd250'])} | {sp(x['r20'])} | {sp(x['r60'])} | {sp(x['maxdd60'])} |")
    if not mb_list:
        L.append("| 没有出现 |  |  |  |  |")
    ht = rep["H_T05"]
    L += ["", "### H-T05 趋势转坏", "",
          f"计入判定的大跌 {ht['n_judged']} 轮；及时报出的比例 {pc(ht['catch'])}，随机检验 p = {ht['p'] if ht['p'] is not None else '—'}。"
          f"H-T05 结论：{'**过关**' if ht['pass'] else '不过关'}", "",
          f"假警报 {ht['false_alarms']} 次，平均每年 {ht['false_per_year']} 次；假警报之后 60 天平均涨跌 {sp(ht['false_mean_r60'])}。", "",
          "| 大跌高点 | 跌满 10% | 低点 | 跌幅 | 第一次报出 | 报出时已跌 | 及时 | 计入判定 |", "|---|---|---|---|---|---|---|---|"]
    for e, j in [(e, "是") for e in ht["declines"]] + [(e, "否") for e in ht["not_judged"]]:
        L.append(f"| {e['peak']} | {e['d10']} | {e['trough']} | {e['depth']:.0%} | {e['first_signal'] or '没报'} | "
                 f"{sp(e['dd_at_signal'])} | {'是' if e['caught'] else '否'} | {j} |")
    L += ["", "第二档每次报出：", "", "| 日期 | 报出时距 120 日高点 | 之后 60 日内最低 | 之后 60 日涨跌 | 假警报 |", "|---|---|---|---|---|"]
    for x in t2:
        L.append(f"| {x['date']} | {sp(x['dd120'])} | {sp(x['further_low60'])} | {sp(x['r60'])} | {'是' if x['false_alarm'] else ''} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "heldout_2005.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "heldout_2005.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
