"""第 3 步补充：波段顶部改为“见顶确认”（市场底的镜像），检验一次（用户 2026-12-09 同意）。

原来的顶部信号想在见顶之前预警，检验里 13 次全部落空。新规则不预警，等指数掉头、条件满足后才确认。
假设和过关标准写在 PRE_REGISTERED 里，跑之前写定，只跑一次。
输出：results/validation/top_confirm.md、top_confirm.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import questions as q  # noqa: E402
from states import CACHE, ROOT, read_index, read_margin  # noqa: E402

MAIN0 = pd.Timestamp("2016-01-01")
H0, H1 = pd.Timestamp("2010-01-01"), pd.Timestamp("2015-12-31")

PRE_REGISTERED = """## 规则、假设和过关标准（跑之前写定，2026-12-09）

**过热背景 O**：中证全指比近 250 个交易日的最低收盘高 20% 以上，且近 10 个交易日内至少出现一项：
单日涨停 ≥ 300 家；两市成交额创 60 个交易日新高；站上 20 日线的个股超过 90%。（恐慌 P 的镜像）

**转弱确认 W**：下列至少两项（市场底确认 C 的镜像）：
1. 中证全指收在 60 日线下方，且 5 日均成交额高于 20 日均成交额 20%；
2. 站上 20 日线的个股比例在 20 个交易日内从 85% 以上降到 40% 以下；
3. 融资余额近 10 个交易日减少、此前 20 个交易日增加。

**见顶确认**：过热背景 O 在过去 60 个交易日内成立过，且转弱确认 W 成立。连续成立的日子算一段，以第一天计。

**检验**：每段见顶确认的第一天之后 60 个交易日，中证全指下跌的比例。
过关：主样本 2016 年至今，比全部交易日的基础比例高 15 个百分点以上，且信号整段随机错开 1000 次、比例同样高或更高的不超过 5%；
同时 2010–2015 年的下跌比例也高于该段的基础比例（方向一致）。
20 日下跌比例、60 日内最大回撤达到 10% 的比例只报告，不判定。每段之后的最大回撤列表作“下跌深度”的描述。
"""


def build(idx: pd.Series, m: pd.DataFrame, mg: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame(index=idx.index)
    rally = idx / idx.rolling(250, min_periods=60).min() - 1
    a20 = m["above20"].reindex(idx.index)
    amt = m["amount"].reindex(idx.index)
    hot = (m["Z"].reindex(idx.index) >= 300) | (amt >= amt.rolling(60).max()) | (a20 > 0.90)
    t["O"] = (rally >= 0.20) & (hot.rolling(10, min_periods=1).max() > 0)
    ma60 = idx.rolling(60).mean()
    amt5, amt20 = amt.rolling(5).mean(), amt.rolling(20).mean()
    w1 = (idx < ma60) & (amt5 > amt20 * 1.2)
    w2 = (a20 < 0.40) & (a20.rolling(20).max() > 0.85)
    if len(mg):
        bal = mg["bal"].reindex(idx.index)
        w3 = (bal < bal.shift(10)) & (bal.shift(10) > bal.shift(30))
    else:
        w3 = pd.Series(False, index=idx.index)
    t["W"] = (w1.astype(int) + w2.astype(int) + w3.fillna(False).astype(int)) >= 2
    t["top_confirm"] = t["O"].rolling(60, min_periods=1).max().astype(bool) & t["W"]
    return t


def max_dd_after(idx: pd.Series, h: int = 60) -> pd.Series:
    v = idx.values
    out = np.full(len(v), np.nan)
    for i in range(len(v) - 1):
        seg = v[i + 1: i + 1 + h]
        if len(seg):
            out[i] = seg.min() / v[i] - 1
    return pd.Series(out, index=idx.index)


def win(s, lo, hi):
    return s[(s.index >= lo) & (s.index <= hi)]


def main():
    m = pd.read_parquet(CACHE / "market_daily.parquet")
    idx = read_index("000985")
    idx = idx[idx.index.isin(m.index)]
    t = build(idx, m.reindex(idx.index), read_margin())
    f60, f20 = q.fwd(idx, 60), q.fwd(idx, 20)
    down60 = (f60 < 0).where(f60.notna())
    down20 = (f20 < 0).where(f20.notna())
    mdd = max_dd_after(idx, 60)
    dd10 = (mdd <= -0.10).where(f60.notna())
    end = idx.index.max()
    rep = {}
    for name, lo, hi in (("main_2016_now", MAIN0, end), ("held_2010_2015", H0, H1)):
        sig = win(t["top_confirm"], lo, hi)
        rep[name] = {"60日下跌": q.event_test(sig, win(down60, lo, hi), "diff"),
                     "20日下跌": q.event_test(sig, win(down20, lo, hi), "diff"),
                     "60日内回撤10%": q.event_test(sig, win(dd10, lo, hi), "diff")}
    mainr, held = rep["main_2016_now"]["60日下跌"], rep["held_2010_2015"]["60日下跌"]
    same_dir = bool(held.get("n", 0) > 0 and held["hit"] > held["base"])
    passed = bool(mainr.get("pass") and same_dir)
    rep["passed"] = passed
    first = t["top_confirm"] & ~t["top_confirm"].shift(1, fill_value=False)
    eps = []
    for d in idx.index[first & (idx.index >= H0)]:
        eps.append({"date": f"{d:%Y-%m-%d}", "max_dd_60": None if pd.isna(mdd[d]) else round(float(mdd[d]), 3),
                    "ret_60": None if pd.isna(f60[d]) else round(float(f60[d]), 3)})
    rep["episodes"] = eps
    rep["share_days_O"] = round(float(win(t["O"], H0, end).mean()), 3)
    rep["share_days_W"] = round(float(win(t["W"], H0, end).mean()), 3)

    def row(label, v):
        if v.get("n", 0) == 0:
            return f"| {label} | 0 |  | {v.get('base', 0):.0%} |  | 没出现过 |"
        return f"| {label} | {v['n']} | {v['hit']:.0%} | {v['base']:.0%} | {v['p']:.3f} | {'达标' if v['pass'] else '不达标'} |"
    L = ["# 第 3 步补充：波段“见顶确认”的检验", "", PRE_REGISTERED, "## 结果", "",
         f"过热背景 O 成立的交易日占 {rep['share_days_O']:.0%}，转弱确认 W 占 {rep['share_days_W']:.0%}（2010 年至今）。", "",
         "| 样本和结果 | 段数 | 命中比例 | 基础比例 | 随机检验 p | 和标准比 |", "|---|---|---|---|---|---|",
         row("**2016 至今，60 日后下跌（判定）**", mainr),
         row("2016 至今，20 日后下跌（参考）", rep["main_2016_now"]["20日下跌"]),
         row("2016 至今，60 日内回撤 10%（参考）", rep["main_2016_now"]["60日内回撤10%"]),
         row("**2010–2015，60 日后下跌（看方向）**", held),
         row("2010–2015，20 日后下跌（参考）", rep["held_2010_2015"]["20日下跌"]),
         row("2010–2015，60 日内回撤 10%（参考）", rep["held_2010_2015"]["60日内回撤10%"]),
         "", f"2010–2015 方向一致：{'是' if same_dir else '否'}", "",
         "结论：" + ("**过关**" if passed else "不过关"), "",
         "## 每段见顶确认之后（下跌深度）", "", "| 第一天 | 之后 60 日内最大回撤 | 60 日后涨跌 |", "|---|---|---|"]
    fmt = lambda x, f: "" if x is None else format(x, f)
    for e in eps:
        L.append(f"| {e['date']} | {fmt(e['max_dd_60'], '.1%')} | {fmt(e['ret_60'], '+.1%')} |")
    out = ROOT / "results" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "top_confirm.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "top_confirm.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
