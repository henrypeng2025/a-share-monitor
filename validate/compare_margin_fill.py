"""补齐深市两融前后，市场底和趋势转坏的历史有没有变（2026-12-26）。规则和及格线都不改，只换数据。

输入：data/cache/states_before.parquet（补之前）、states_daily.parquet（补之后）、data/slow/margin_fill.json、
      data/slow/digest_before.json、digest_after.json（同一天的盘后摘要各算一遍）
输出：results/validation/margin_fill_20261226.md、.json（只有统计结果）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import questions as q  # noqa: E402
import top_tiers as TT  # noqa: E402
from states import CACHE, ROOT, read_index  # noqa: E402

SLOW = ROOT / "data" / "slow"
H0, H1, REF0 = pd.Timestamp("2010-01-01"), pd.Timestamp("2015-12-31"), pd.Timestamp("2016-01-01")
D = lambda d: f"{d:%Y-%m-%d}"


def record(mb: pd.Series, idx: pd.Series) -> dict:
    """和 heldout_bottom.py 同一个算法；每次用同一个随机种子，前后可比。"""
    r60 = q.fwd(idx, 60)
    up = (r60 > 0).where(r60.notna())
    out = {}
    for lbl, lo, hi in (("2010–2015", H0, H1), ("2016 至今", REF0, idx.index.max())):
        q.RNG = np.random.default_rng(20261226)
        w = lambda s: s[(s.index >= lo) & (s.index <= hi)]
        t = q.event_test(w(mb), w(up), "diff")
        t["wins"] = int(round(t["hit"] * t["n"])) if t.get("n") else 0
        out[lbl] = t
    first = mb & ~mb.shift(1, fill_value=False)
    out["first_all"] = [D(d) for d in mb.index[first & (mb.index >= H0)]]
    return out


def t2_record(sig: pd.Series, idx: pd.Series) -> dict:
    v = idx.to_numpy(dtype=float)
    days = [d for d in sig.index[sig] if d >= H0]
    fa, r = 0, []
    for d in days:
        i = idx.index.get_loc(d)
        if i + 60 < len(v) and v[i + 1: i + 61].min() / v[i] - 1 > -0.05:
            fa += 1
            r.append(v[i + 60] / v[i] - 1)
    decl = TT.big_declines(idx[idx.index >= H0])
    dd, early = [], 0
    for e in decl:
        s = [d for d in days if e["peak"] <= d <= e["trough"]]
        if s:
            dd.append(float(idx[s[0]] / idx[e["peak"]] - 1))
            early += s[0] <= e["d10"]
    years = (idx.index.max() - H0).days / 365.25
    return {"days": [D(d) for d in days], "false_alarms": fa, "false_per_year": round(fa / years, 2), "false_mean_r60": round(float(np.mean(r)), 3) if r else None,
            "declines": len(decl), "declines_alerted": len(dd), "alerted_before_10pct": int(early), "median_dd_at_alert": round(float(np.median(dd)), 3) if dd else None}


def flat(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{pre}.{k}" if pre else str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{pre}[{i}]")
    else:
        yield pre, o


def main():
    m = pd.read_parquet(CACHE / "market_daily.parquet")
    idx = read_index("000985")
    idx = idx[idx.index.isin(m.index)]
    a, b = pd.read_parquet(CACHE / "states_before.parquet"), pd.read_parquet(CACHE / "states_daily.parquet")
    fill = json.loads((SLOW / "margin_fill.json").read_text(encoding="utf-8"))
    ma, mb = (x["market_bottom"].reindex(idx.index).fillna(False).astype(bool) for x in (a, b))
    ra, rb = record(ma, idx), record(mb, idx)
    r60 = q.fwd(idx, 60)
    add = [d for d in rb["first_all"] if d not in ra["first_all"]]
    gone = [d for d in ra["first_all"] if d not in rb["first_all"]]
    info = lambda ds: [{"date": d, "r60": None if pd.isna(r60[pd.Timestamp(d)]) else round(float(r60[pd.Timestamp(d)]), 3)} for d in ds]

    ix9 = idx[idx.index >= "2009-01-01"]
    mm = m.reindex(ix9.index)
    ta = t2_record(TT.tier2(ix9, mm, ma.reindex(ix9.index)), ix9)
    tb = t2_record(TT.tier2(ix9, mm, mb.reindex(ix9.index)), ix9)
    sa, sb = a["bottom_stage"].reindex(idx.index), b["bottom_stage"].reindex(idx.index)
    diff = sa.index[(sa != sb) & sa.notna() & sb.notna()]
    recent = idx.index[-60:]
    other = [c for c in a.columns if c in b.columns and c not in ("bottom_stage", "market_bottom", "C") and not a[c].astype(str).equals(b[c].astype(str))]

    dig = {}
    pa, pb = SLOW / "digest_before.json", SLOW / "digest_after.json"
    if pa.exists() and pb.exists():
        x, y = dict(flat(json.loads(pa.read_text(encoding="utf-8")))), dict(flat(json.loads(pb.read_text(encoding="utf-8"))))
        dig = {k: [x.get(k), y.get(k)] for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k) and "written" not in k and "run_beijing" not in k and "generated" not in k}

    rep = {"fill": fill, "before": ra, "after": rb, "added": info(add), "removed": info(gone),
           "tier2_before": ta, "tier2_after": tb, "tier2_added": [d for d in tb["days"] if d not in ta["days"]], "tier2_removed": [d for d in ta["days"] if d not in tb["days"]],
           "stage_days_changed": len(diff), "stage_changed": [{"date": D(d), "before": sa[d], "after": sb[d]} for d in diff],
           "recent60_changed": [D(d) for d in recent if d in set(diff)], "other_columns_changed": other,
           "check_days": {d: [sa.get(pd.Timestamp(d)), sb.get(pd.Timestamp(d))] for d in ("2026-12-10", "2026-12-18", D(idx.index.max()))},
           "digest_changed": dig}
    pc = lambda v: "" if v is None else f"{v:.0%}"
    L = ["# 补齐深市两融之后，市场底的历史战绩有没有变（2026-12-26）", "",
         "只换数据，规则和及格线都不改。原始数据不进仓库。", "", "## 补了多少", "",
         f"- 2010-03-31 至 {fill['through']} 共 {fill['calendar_days']:,} 个交易日，深市缺 {fill['missing_sz']} 天，从深交所官网补上 {fill['filled_sz']} 天，没取到 {len(fill['failed_sz'])} 天{'：' + '、'.join(fill['failed_sz']) if fill['failed_sz'] else ''}；沪市缺 {len(fill['missing_sh'])} 天。",
         f"- 缺的日子：{'；'.join(fill['missing_sz_runs'])}",
         f"- 口径核对：抽 {fill['unit_check_days']} 天金十已有的日子，深交所的数全部一致。另外核对了 {fill['odd_checked']} 天前后跳变大的，改正 {len(fill['corrected_sz'])} 天{'：' + '、'.join(x['date'] + '（原来的数是官网的 ' + format(x['ratio_old_to_official'], '.0%') + '）' for x in fill['corrected_sz']) if fill['corrected_sz'] else ''}。补完以后 2012 年以来单日变化最大 {fill['max_daily_change_since_2012']:.1%}。", "",
         "## 市场底", "", "| 样本 | 补之前 | 补之后 |", "|---|---|---|"]
    for k in ("2010–2015", "2016 至今"):
        f = lambda t: f"{t['n']} 段，{t['wins']} 段上涨（{pc(t['hit'])}），平时 {pc(t['base'])}，p = {t['p']:.3f}，{'过关' if t['pass'] else '不过关'}"
        L.append(f"| {k}，60 个交易日 | {f(ra[k])} | {f(rb[k])} |")
    fm = lambda xs: "、".join(f"{x['date']}（之后 60 日 {'还没满' if x['r60'] is None else format(x['r60'], '+.1%')}）" for x in xs) or "无"
    L += ["", f"- 多出来的：{fm(rep['added'])}", f"- 少掉的：{fm(rep['removed'])}", f"- 底部阶段有变化的交易日：{len(diff)} 天；最近 60 个交易日里：{len(rep['recent60_changed'])} 天", ""]
    L += [f"- {d}：补之前“{v[0]}”，补之后“{v[1]}”" for d, v in rep["check_days"].items()]
    L += ["", "## 趋势转坏（会随市场底确认解除，所以一起核对）", "", "| | 补之前 | 补之后 |", "|---|---|---|",
          f"| 2010 年以来报出 | {len(ta['days'])} 次 | {len(tb['days'])} 次 |",
          f"| 假警报 | {ta['false_alarms']} 次，每年 {ta['false_per_year']} 次，之后 60 日平均 {ta['false_mean_r60']:+.1%} | {tb['false_alarms']} 次，每年 {tb['false_per_year']} 次，之后 60 日平均 {tb['false_mean_r60']:+.1%} |",
          f"| 20% 以上的大跌里报出过 | {ta['declines_alerted']}/{ta['declines']} 轮，跌满 10% 前 {ta['alerted_before_10pct']} 轮，报出时跌幅中位数 {ta['median_dd_at_alert']:.1%} | {tb['declines_alerted']}/{tb['declines']} 轮，跌满 10% 前 {tb['alerted_before_10pct']} 轮，报出时跌幅中位数 {tb['median_dd_at_alert']:.1%} |",
          "", f"- 多出来的：{'、'.join(rep['tier2_added']) or '无'}", f"- 少掉的：{'、'.join(rep['tier2_removed']) or '无'}", "",
          "## 最近一天的盘后摘要", "", f"同一天各算一遍，有 {len(dig)} 项不同" + ("：" if dig else "。")]
    L += [f"- {k}：{v[0]} → {v[1]}" for k, v in list(dig.items())[:40]]
    L += ["", f"其他受影响的状态列：{'、'.join(other) or '无'}", "", "## 底部阶段变化的日子", "", "| 日期 | 补之前 | 补之后 |", "|---|---|---|"]
    L += [f"| {x['date']} | {x['before']} | {x['after']} |" for x in rep["stage_changed"]]
    out = ROOT / "results" / "validation"
    (out / "margin_fill_20261226.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "margin_fill_20261226.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
