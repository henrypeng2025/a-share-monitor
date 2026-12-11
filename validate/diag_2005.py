"""2005–2009 年检验的补充说明（只描述，不是检验，不改任何结论）。

1. 趋势转坏每次报出后什么时候解除、为什么解除，也就是提示实际挂着的时间段。
   用来回答：2008 年 5–11 月那轮大跌“没报”，是不是因为 1 月 30 日报出的提示一直没解除。
2. 2008 年 9 月至 2009 年 4 月，市场底几个条件各自第一次成立的日子：为什么 2008 年 11 月的大底到 2009 年 3 月才确认。
输出：results/validation/diag_2005.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heldout_2005 import CACHE5, HI, OUT, read_index5  # noqa: E402
from panel import load_stocks, market_daily, stock_flags  # noqa: E402
from states import bottoms  # noqa: E402


def main():
    m = market_daily(stock_flags(load_stocks(CACHE5 / "stocks.parquet")))
    idx_all = read_index5("000985")
    idx = idx_all[idx_all.index.isin(m.index) & (idx_all.index <= HI)]
    mm = m.reindex(idx.index)
    b = bottoms(idx, mm, pd.DataFrame({"bal": pd.Series(dtype=float)}), pd.Series(dtype=float), pd.Series(dtype=float))
    mb = b["market_bottom"].fillna(False).astype(bool)

    # 1. 趋势转坏挂着的时间段（和 daily/digest.py 的 tier2_state 同一逻辑）
    ma60 = idx.rolling(60).mean()
    below3 = (idx < ma60).rolling(3).sum() == 3
    dd120 = idx / idx.rolling(120, min_periods=60).max() - 1
    cond = below3 & (dd120 <= -0.05) & (mm["above20"] < 0.40)
    above5 = (idx > ma60).rolling(5).sum() == 5
    armed, spans, start = True, [], None
    for i, d in enumerate(idx.index):
        if not armed and (above5.iloc[i] or bool(mb.iloc[i])):
            spans.append((start, d, "市场底确认" if bool(mb.iloc[i]) else "连续 5 天站回 60 日线"))
            armed = True
        if armed and cond.iloc[i]:
            armed, start = False, d
    if not armed:
        spans.append((start, None, "到 2009 年底还没解除"))
    L = ["# 2005–2009 年检验的补充说明（只描述，不改结论）", "", "## 趋势转坏提示挂着的时间段", "",
         "| 报出 | 解除 | 解除原因 | 挂了多少个交易日 | 期间中证全指涨跌 |", "|---|---|---|---|---|"]
    for s, e, why in spans:
        e2 = e if e is not None else idx.index[-1]
        n = int(((idx.index >= s) & (idx.index <= e2)).sum())
        L.append(f"| {s:%Y-%m-%d} | {'' if e is None else f'{e:%Y-%m-%d}'} | {why} | {n} | {idx[e2] / idx[s] - 1:+.1%} |")

    # 2. 2008-09 至 2009-04 市场底各条件第一次成立的日子
    w = (idx.index >= "2008-09-01") & (idx.index <= "2009-04-30")
    amt = mm["amount"]
    a20 = mm["above20"]
    c1 = (idx > ma60) & (amt.rolling(5).mean() > amt.rolling(20).mean() * 1.2)
    c2 = (a20 > 0.60) & (a20.rolling(20).min() < 0.15)
    p60 = b["P"].rolling(60, min_periods=1).max().astype(bool)
    low_d = idx[w].idxmin()
    items = [("中证全指这段的最低收盘", [low_d]),
             ("恐慌条件成立（距 250 日高点跌 15% 以上，且近 10 天有跌停 ≥ 300 家、成交额 60 日新低或站上 20 日线 < 10%）", idx.index[w & b["P"]]),
             ("站上 60 日线（不看量）", idx.index[w & (idx > ma60)]),
             ("站上 60 日线且放量（确认第 1 项）", idx.index[w & c1]),
             ("宽度 20 天内从 15% 以下升到 60% 以上（确认第 2 项）", idx.index[w & c2]),
             ("两项同一天成立", idx.index[w & c1 & c2]),
             ("两项同一天成立且近 60 天有恐慌（= 市场底确认）", idx.index[w & c1 & c2 & p60])]
    L += ["", "## 2008 年大底：市场底各条件第一次成立的日子（2008-09 至 2009-04）", "",
          "| 条件 | 第一次成立 | 这段里成立的天数 |", "|---|---|---|"]
    for name, days in items:
        L.append(f"| {name} | {days[0]:%Y-%m-%d} | {len(days)} |" if len(days) else f"| {name} | 没有 | 0 |")
    c2_days = idx.index[w & c2]
    if len(c2_days):
        L += ["", "宽度第 2 项成立的那些天，指数在不在 60 日线上方：" +
              "，".join(f"{d:%m-%d} {'在' if idx[d] > ma60[d] else '不在'}（距 60 日线 {idx[d] / ma60[d] - 1:+.1%}）" for d in c2_days[:12])]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diag_2005.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
