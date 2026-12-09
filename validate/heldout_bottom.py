"""第 3 步：市场底的样本外检验（2010–2015），以及“新主线”这一项的诊断。

背景：第一版检验时“新主线”还没接上，市场底 60 日过关（22 段）。按规则接上之后变成 34 段、不过关。
“新主线”在 2016 年以后几乎天天成立，等于白送一项确认。这里先看它的频率，
再把“不含新主线”的市场底放到 2010–2015 年这段没用来下结论的历史上检验一次。
假设和标准写在 PRE_REGISTERED 里，跑之前写定，只跑一次。
输出：results/validation/heldout_bottom.md、heldout_bottom.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import questions as q  # noqa: E402
from states import (CACHE, ROOT, bottoms, etf_groups, mainline_signals, policy_events,  # noqa: E402
                    read_index, read_margin)

H0, H1 = pd.Timestamp("2010-01-01"), pd.Timestamp("2015-12-31")
REF0 = pd.Timestamp("2016-01-01")

PRE_REGISTERED = """## 假设和过关标准（跑之前写定，2026-12-09）

- **B1 市场底（确认 C 不含“新主线”）**：确认 C 改为其余三项（站回 60 日线且放量、宽度从 15% 以下升到 60% 以上、融资余额先降后升）中至少两项，其他条件不变。
  样本 2010-01-01 至 2015-12-31。每段市场底的第一天之后 60 个交易日中证全指上涨的比例，
  过关：比全部交易日的基础比例高 15 个百分点以上，而且把信号整段随机错开 1000 次、比例同样高或更高的不超过 5%（和问题 3 同一个方法）。20 日只作参考。
- 含“新主线”的版本在 2010–2015 年的同样统计只报告，不判定。
- 诊断：“新主线”（近 10 个交易日有行业新成为主线）成立的天数比例。
- 规则里市场底的第二条路径（二次探底不破政策底前低后站回 20 日线并放量）这一版没有实现，两个版本都一样。
"""


def run_variant(idx, m, mg, ev, etf, ms):
    return bottoms(idx, m, mg, read_index("000852"), read_index("932000"), ev, etf, ms)


def window(s: pd.Series, lo, hi) -> pd.Series:
    return s[(s.index >= lo) & (s.index <= hi)]


def main():
    m = pd.read_parquet(CACHE / "market_daily.parquet")
    idx = read_index("000985")
    idx = idx[idx.index.isin(m.index)]
    mm = m.reindex(idx.index)
    mg, ev, etf = read_margin(), policy_events(), etf_groups(idx)
    ms = mainline_signals(idx)
    without = run_variant(idx, mm, mg, ev, etf, None)
    with_c3 = run_variant(idx, mm, mg, ev, etf, ms)
    up60 = (q.fwd(idx, 60) > 0).where(q.fwd(idx, 60).notna())
    up20 = (q.fwd(idx, 20) > 0).where(q.fwd(idx, 20).notna())

    def test(b, lo, hi):
        return {"60日": q.event_test(window(b["market_bottom"], lo, hi), window(up60, lo, hi), "diff"),
                "20日": q.event_test(window(b["market_bottom"], lo, hi), window(up20, lo, hi), "diff")}

    nm = ms["new_main"]
    rep = {
        "new_main_share_2010_2015": round(float(window(nm, H0, H1).mean()), 3),
        "new_main_share_2016_now": round(float(nm[nm.index >= REF0].mean()), 3),
        "B1_without_2010_2015": test(without, H0, H1),
        "with_2010_2015": test(with_c3, H0, H1),
        "without_2016_now": test(without, REF0, idx.index.max()),
        "with_2016_now": test(with_c3, REF0, idx.index.max()),
    }
    b1 = rep["B1_without_2010_2015"]["60日"]

    def row(name, v):
        if v.get("n", 0) == 0:
            return f"| {name} | 0 |  | {v.get('base', 0):.0%} |  | 没出现过 |"
        return f"| {name} | {v['n']} | {v['hit']:.0%} | {v['base']:.0%} | {v['p']:.3f} | {'过关' if v['pass'] else '不过关'} |"

    L = ["# 第 3 步：市场底的样本外检验（2010–2015）", "", PRE_REGISTERED, "## 诊断：“新主线”有多常见", "",
         f"成立的交易日比例：2010–2015 年 {rep['new_main_share_2010_2015']:.0%}，2016 年至今 {rep['new_main_share_2016_now']:.0%}。", "",
         "## 结果", "", "| 版本和样本 | 段数 | 命中比例 | 基础比例 | 随机检验 p | 结论 |", "|---|---|---|---|---|---|",
         row("**B1 不含新主线，2010–2015，60 日（判定）**", b1),
         row("不含新主线，2010–2015，20 日（参考）", rep["B1_without_2010_2015"]["20日"]),
         row("含新主线，2010–2015，60 日（只报告）", rep["with_2010_2015"]["60日"]),
         row("含新主线，2010–2015，20 日（只报告）", rep["with_2010_2015"]["20日"]),
         row("不含新主线，2016 至今，60 日（对照，已看过）", rep["without_2016_now"]["60日"]),
         row("含新主线，2016 至今，60 日（对照）", rep["with_2016_now"]["60日"]),
         "", "B1 结论：" + ("**过关**" if b1.get("pass") else "不过关"), "",
         "各版本出现的日期（每段第一天）：", ""]
    for k in ("B1_without_2010_2015", "with_2010_2015"):
        d = rep[k]["60日"].get("dates", [])
        L.append(f"- {k}：{', '.join(d) if d else '无'}")
    out = ROOT / "results" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "heldout_bottom.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "heldout_bottom.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
