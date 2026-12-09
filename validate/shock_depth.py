"""下跌加深确认、冲击后的两条规律：规则和过关标准先写定，各检验一次（用户 2026-12-09 同意方案）。

出方案前只数过样本（diag_shock_depth.py：跌 10% 以上的 20 轮、冲击日 59 段），没有看过任何“信号之后怎样”的对比。
规则、假设和过关标准写在 PRE_REGISTERED 里，跑之前写定，只跑一次。
输出：results/validation/shock_depth.md、shock_depth.json（json 里的 history 一段给每天的摘要用）
"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from states import CACHE, ROOT, policy_events, read_index, read_margin  # noqa: E402
import top_tiers as TT  # noqa: E402

H0 = pd.Timestamp("2010-01-01")
MAIN0 = pd.Timestamp("2016-01-01")

PRE_REGISTERED = """## 规则、假设和过关标准（跑之前写定，2026-12-09）

顶部和下跌方向已经试过四次设计，这是第五次。试得越多，碰巧过关的可能越大，结论要打折看。
样本都很小（下跌 19 轮、冲击 59 段），过关了也只是提示。

### 公用定义

- **一轮下跌**：中证全指从高点跌 10% 以上算一轮；从低点反弹 20% 以上，或涨过这一轮的高点，这一轮才算结束。只用 2010 年以来的数据。
- **冲击日**：中证全指单日跌 3% 以上，或跌停 200 家以上，或 3 个交易日累计跌 6% 以上。前 10 个交易日里没有冲击日的那一天算“一段”的第一天。

### 一、下跌加深确认

**规则**（同一天全部满足才成立）：
1. 在一轮下跌里，收盘比这一轮的高点低 10% 以上；
2. 中证全指收在 60 日线下方；
3. 当天市场底不成立；
4. 下面三条至少一条：
   - a 内部走坏：中证全指在 250 日线下方，250 日线比 20 个交易日前低，站上 250 日线的个股不到 30%；
   - b 去杠杆：融资余额比 20 个交易日前少 5% 以上；
   - c 急跌：比近 15 个交易日的最高收盘低 8% 以上，且近 15 个交易日里出现过冲击日。

一轮里第一次成立的那天算“报出”。只有在跌满 15% 之前报出才算“及时”（这一轮从没跌满 15% 的，轮内任何一天报出都算）。
解除：市场底确认，或连续 10 个交易日收在 60 日线上方。

**检验**：已结束的轮次（19 轮），每轮看有没有及时报出，以及最终有没有跌满 20%。
- **H-D1**：及时报出的轮次里最终跌满 20% 的比例，比没有及时报出的高 40 个百分点以上；费希尔精确检验（把“报出 / 没报出”随机分给各轮，同样好或更好的概率）不超过 5%；
  高点在 2016 年以前和以后的两段，方向都一致（某一段里有一组为空时，那一段不作要求，照实写明）。
- 只报告：报出时已经跌了多少、之后又跌多少；误报（报出了但最终没跌满 20%）几轮、误报之后 60 个交易日的涨跌；漏报（跌满 20% 但没有及时报出）几轮；三条确认各出现几次。

### 二、冲击之后的两条规律

**冲击的位置**：冲击那天的前一个交易日，中证全指比近 250 个交易日最高收盘低不到 15% 的算“早段”，15% 以上的算“晚段”。

- **H-S1 早段的冲击更容易继续跌**：从冲击日（每段第一天）收盘算起，之后 20 个交易日里先跌 5% 还是先涨 5%（两边都没碰到的不计）。
  早段“先跌”的比例比晚段高 20 个百分点以上；费希尔精确检验不超过 5%；2010–2015 年和 2016 年至今两段方向都一致。
- **H-S2 很快收复一半的，之后少破位**：冲击跌幅 = 冲击日收盘比“前一个交易日和三个交易日前两个收盘里较高的那个”低多少。
  冲击日之后 3 个交易日内，有一天收盘收复了这段跌幅的一半，算“很快收复”。
  结果从第 3 个交易日的收盘算起：之后 20 个交易日里先跌 5% 还是先涨 5%（两边都没碰到的不计）。
  没有很快收复的“先跌”比例，比很快收复的高 20 个百分点以上；费希尔精确检验不超过 5%；两段方向都一致。
  （原来想比“之后有没有跌破冲击日的收盘”。跑真实数据之前，先用没有任何规律的随机数据试了这套检验：那个比法有一半的随机数据也会“过关”，
  因为很快收复的本来就离冲击日收盘更远，天然占便宜。所以改成现在这个比法，它在随机数据上碰巧过关的只有约 2%。
  “跌破冲击日收盘”的比例照样报告，但只当事实，不用来判定。H-D1、H-S1 在随机数据上碰巧过关的约 3%；
  H-D1 的差距在随机数据上也有约 16 个百分点，所以门槛定在 40 个百分点。）
- 只报告（给报告里的“历史对照”用）：早段、晚段的冲击之后 5、20、60 个交易日的涨跌中位数，20 个交易日内收盘跌破冲击日收盘的比例；
  冲击之后 10 个交易日内出现 +2 政策事件的段数（政策事件表是事后整理的，只供参考）。
"""


def fisher_p(a: int, b: int, c: int, d: int) -> float:
    """2×2 表：第一组命中 a、未中 b，第二组命中 c、未中 d。返回“第一组命中数 ≥ a”的概率（单侧）。"""
    n1, n2, k = a + b, c + d, a + c
    n = n1 + n2
    if n1 == 0 or n2 == 0:
        return float("nan")
    tot = comb(n, n1)
    return float(sum(comb(k, x) * comb(n - k, n1 - x) for x in range(a, min(k, n1) + 1)) / tot)


def episodes(flag: pd.Series, gap: int = 10) -> pd.Series:
    f = flag.fillna(False).astype(bool)
    prev = f.shift(1, fill_value=False).rolling(gap, min_periods=1).max().astype(bool)
    return f & ~prev


def rounds(idx: pd.Series, down: float = 0.10, up: float = 0.20) -> list[dict]:
    """一轮下跌：从高点跌 down 以上；从低点反弹 up 以上，或涨过这一轮的高点，才算结束。位置都是 idx 里的序号。"""
    v = idx.values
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
                out.append({"p": pk, "t": tr, "e": i, "finished": True})
                mode, pk = "up", i
    if mode == "down":
        out.append({"p": pk, "t": tr, "e": len(v) - 1, "finished": False})
    for r in out:
        seg = v[r["p"]: r["t"] + 1] / v[r["p"]] - 1
        r["depth"] = float(v[r["t"]] / v[r["p"]] - 1)
        for x in (10, 15, 20, 25, 30):
            hit = np.flatnonzero(seg <= -x / 100)
            r[f"d{x}"] = int(r["p"] + hit[0]) if len(hit) else None
    return out


def shock_flags(idx: pd.Series, limit_down: pd.Series) -> pd.Series:
    ret = idx.pct_change()
    r3 = idx / idx.shift(3) - 1
    return (ret <= -0.03) | (limit_down.reindex(idx.index) >= 200) | (r3 <= -0.06)


def deepen_parts(idx: pd.Series, above250: pd.Series, bal: pd.Series, shock: pd.Series) -> pd.DataFrame:
    """下跌加深确认的三条确认项（逐日）。"""
    ma250 = idx.rolling(250).mean()
    a = (idx < ma250) & (ma250 < ma250.shift(20)) & (above250.reindex(idx.index) < 0.30)
    b = (bal / bal.shift(20) - 1) <= -0.05
    c = ((idx / idx.rolling(15).max() - 1) <= -0.08) & (shock.rolling(15, min_periods=1).max() > 0)
    return pd.DataFrame({"a": a.fillna(False), "b": b.fillna(False), "c": c.fillna(False)})


def split(df: pd.DataFrame, grp: str, hit: str) -> dict:
    g1, g0 = df[df[grp]], df[~df[grp]]
    a, b = int(g1[hit].sum()), int((~g1[hit]).sum())
    c, d = int(g0[hit].sum()), int((~g0[hit]).sum())
    r1 = a / (a + b) if a + b else float("nan")
    r0 = c / (c + d) if c + d else float("nan")
    return {"n1": a + b, "hit1": a, "rate1": r1, "n0": c + d, "hit0": c, "rate0": r0,
            "diff": r1 - r0 if (a + b and c + d) else float("nan"), "p": fisher_p(a, b, c, d)}


def judge(df: pd.DataFrame, grp: str, hit: str, when: str, need: float) -> dict:
    """整体要达标，2016 年前后两段方向一致（某段有一组为空时不作要求）。"""
    allr = split(df, grp, hit)
    early = split(df[df[when] < MAIN0], grp, hit)
    late = split(df[df[when] >= MAIN0], grp, hit)
    def dir_ok(x):
        return True if np.isnan(x["diff"]) else bool(x["diff"] > 0)
    ok = bool((not np.isnan(allr["diff"])) and allr["diff"] >= need and allr["p"] <= 0.05 and dir_ok(early) and dir_ok(late))
    return {"all": allr, "y2010_2015": early, "y2016_now": late, "pass": ok}


def compute(idx: pd.Series, limit_down: pd.Series, above250: pd.Series, bal: pd.Series, mb: pd.Series, plus2: list) -> dict:
    """全部计算。idx 是中证全指收盘；其余按 idx 的日期对齐。"""
    ma60 = idx.rolling(60).mean()
    shock = shock_flags(idx, limit_down)
    parts = deepen_parts(idx, above250, bal, shock)
    anyc = parts.any(axis=1)
    # ---------------- 一、下跌加深确认
    span = idx.index >= H0
    ix = idx[span]
    off = int(np.flatnonzero(span)[0])            # ix 的序号 + off = idx 的序号
    v = idx.values
    rows = []
    for r in rounds(ix):
        p, t, e = r["p"] + off, r["t"] + off, r["e"] + off
        d15 = None if r["d15"] is None else r["d15"] + off
        sig = None
        for j in range(p + 1, e + 1):
            depth = v[j] / v[p] - 1
            if depth <= -0.10 and v[j] < ma60.iloc[j] and not mb.iloc[j] and anyc.iloc[j]:
                sig = j
                break
        timely = sig is not None and (d15 is None or sig < d15)
        row = {"peak": idx.index[p], "trough": idx.index[t], "depth": r["depth"], "finished": r["finished"],
               "deep": bool(r["depth"] <= -0.20), "signal": None if sig is None else idx.index[sig], "timely": bool(timely),
               "depth_at_signal": None if sig is None else float(v[sig] / v[p] - 1),
               "more_after_signal": None if sig is None else float(v[t] / v[sig] - 1) if sig <= t else 0.0,
               "r60_after_signal": None if (sig is None or sig + 60 >= len(v)) else float(v[sig + 60] / v[sig] - 1),
               "which": "" if sig is None else "".join(k for k in "abc" if parts[k].iloc[sig])}
        rows.append(row)
    R = pd.DataFrame(rows)
    fin = R[R["finished"]].copy()
    hd1 = judge(fin, "timely", "deep", "peak", 0.40)
    tm = fin[fin["timely"]]
    false_alarm = tm[~tm["deep"]]
    missed = fin[fin["deep"] & ~fin["timely"]]
    d_info = {"rounds": int(len(fin)), "deep": int(fin["deep"].sum()), "timely": int(len(tm)),
              "depth_at_signal_median": float(tm["depth_at_signal"].median()) if len(tm) else None,
              "more_after_signal_median_deep": float(tm[tm["deep"]]["more_after_signal"].median()) if tm["deep"].any() else None,
              "false_alarms": int(len(false_alarm)),
              "false_r60_median": float(false_alarm["r60_after_signal"].median()) if len(false_alarm) else None,
              "missed": int(len(missed)),
              "which_counts": {k: int(tm["which"].str.contains(k).sum()) for k in "abc"}}

    # ---------------- 二、冲击
    ep = episodes(shock & span)
    dd250 = idx / idx.rolling(250, min_periods=60).max() - 1
    fp = pd.Series(TT.first_passage(idx.to_numpy(dtype=float)), index=idx.index)
    srows = []
    n = len(v)
    for d in idx.index[ep]:
        i = idx.index.get_loc(d)
        c1 = v[i]
        ref = max(v[i - 1], v[i - 3])
        drop = ref - c1
        rec = None
        if drop > 0 and i + 3 < n:
            rec = bool(v[i + 1: i + 4].max() >= c1 + 0.5 * drop)
        broke = bool(v[i + 4: i + 24].min() < c1) if i + 23 < n else None
        low20 = bool(v[i + 1: i + 21].min() < c1) if i + 20 < n else None
        fwd = lambda k: float(v[i + k] / c1 - 1) if i + k < n else None
        fp3 = fp.iloc[i + 3] if i + 3 < n else np.nan
        pol = any(0 <= idx.index.searchsorted(x) - i <= 10 for x in plus2)
        srows.append({"date": d, "early": bool(dd250.iloc[i - 1] > -0.15), "dd_before": float(dd250.iloc[i - 1]),
                      "fp": fp.iloc[i], "rec": rec, "broke": broke, "low20": low20,
                      "r5": fwd(5), "r20": fwd(20), "r60": fwd(60), "fp3": fp3, "policy10": bool(pol)})
    S = pd.DataFrame(srows)
    s1 = S[S["fp"].notna()].copy()
    s1["first_down"] = s1["fp"] == 1
    hs1 = judge(s1, "early", "first_down", "date", 0.20)
    s2b = S[S["rec"].notna() & S["fp3"].notna()].copy()
    s2b["not_rec"] = ~s2b["rec"].astype(bool)
    s2b["first_down3"] = s2b["fp3"] == 1
    hs2 = judge(s2b, "not_rec", "first_down3", "date", 0.20)
    s2 = S[S["rec"].notna() & S["broke"].notna()].copy()
    s2["not_rec"] = ~s2["rec"].astype(bool)
    s2["broke"] = s2["broke"].astype(bool)
    fp3_cmp = split(s2, "not_rec", "broke")             # 只报告：之后有没有跌破冲击日收盘（天然对“很快收复”有利）

    def hist(g: pd.DataFrame) -> dict:
        f = g[g["fp"].notna()]
        med = lambda c: None if g[c].dropna().empty else float(g[c].dropna().median())
        l20 = g["low20"].dropna()
        return {"n": int(len(g)), "first_down": int((f["fp"] == 1).sum()), "first_up": int((f["fp"] == 0).sum()),
                "neither": int(len(g) - len(f)), "r5_median": med("r5"), "r20_median": med("r20"), "r60_median": med("r60"),
                "broke_within20": None if l20.empty else float(l20.astype(bool).mean()),
                "policy_plus2_within10": int(g["policy10"].sum())}
    history = {"早段": hist(S[S["early"]]), "晚段": hist(S[~S["early"]]), "全部": hist(S),
               "through": f"{idx.index.max():%Y-%m-%d}", "episodes": int(len(S))}
    if len(s2):
        history["很快收复"] = {"n": int((~s2["not_rec"]).sum()), "broke": int(s2[~s2["not_rec"]]["broke"].sum())}
        history["没有很快收复"] = {"n": int(s2["not_rec"].sum()), "broke": int(s2[s2["not_rec"]]["broke"].sum())}

    return {"hd1": hd1, "d_info": d_info, "hs1": hs1, "hs2": hs2, "fp3_cmp": fp3_cmp, "history": history,
            "rows": rows, "srows": srows}


def main():
    m = pd.read_parquet(CACHE / "market_daily.parquet")
    idx = read_index("000985")
    idx = idx[idx.index.isin(m.index)]
    mm = m.reindex(idx.index)
    st = pd.read_parquet(CACHE / "states_daily.parquet").reindex(idx.index)
    mg = read_margin()
    bal = mg["bal"].reindex(idx.index, method="ffill", limit=3) if len(mg) else pd.Series(np.nan, index=idx.index)
    mb = st["market_bottom"].fillna(False).astype(bool)
    ev = policy_events()
    plus2 = sorted(ev.loc[ev["score"] >= 2, "date"].tolist()) if len(ev) else []
    out_ = compute(idx, mm["D"], mm["above250"], bal, mb, plus2)
    hd1, d_info, hs1, hs2, fp3_cmp, history, rows, srows = (out_[k] for k in ("hd1", "d_info", "hs1", "hs2", "fp3_cmp", "history", "rows", "srows"))
    rep = {"H_D1": hd1, "deepen": d_info, "H_S1": hs1, "H_S2": hs2, "S2_broke_report_only": fp3_cmp, "history": history,
           "rounds": [{k: (f"{x:%Y-%m-%d}" if isinstance(x, pd.Timestamp) else x) for k, x in r.items()} for r in rows],
           "shocks": [{k: (f"{x:%Y-%m-%d}" if isinstance(x, pd.Timestamp) else (None if (isinstance(x, float) and np.isnan(x)) else x))
                       for k, x in r.items()} for r in srows]}

    pc = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0%}"
    sp = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.1%}"
    def jrow(lbl, x):
        return f"| {lbl} | {x['n1']} | {x['hit1']} | {pc(x['rate1'])} | {x['n0']} | {x['hit0']} | {pc(x['rate0'])} | {'—' if np.isnan(x['p']) else format(x['p'], '.3f')} |"
    L = ["# 下跌加深确认、冲击之后的两条规律：检验", "", PRE_REGISTERED, "## 结果", "", "### 一、下跌加深确认（H-D1）", "",
         "| 样本 | 及时报出的轮数 | 其中最终跌满 20% | 比例 | 没及时报出的轮数 | 其中最终跌满 20% | 比例 | 精确检验 p |", "|---|---|---|---|---|---|---|---|",
         jrow("全部 19 轮（判定）", hd1["all"]), jrow("高点在 2016 年以前", hd1["y2010_2015"]), jrow("高点在 2016 年以后", hd1["y2016_now"]), "",
         f"H-D1 结论：{'**过关**' if hd1['pass'] else '不过关'}", "",
         f"及时报出 {d_info['timely']} 轮：报出时已跌中位数 {sp(d_info['depth_at_signal_median'])}；其中最终跌满 20% 的，报出后又跌中位数 {sp(d_info['more_after_signal_median_deep'])}。"
         f"误报 {d_info['false_alarms']} 轮，误报之后 60 个交易日涨跌中位数 {sp(d_info['false_r60_median'])}。漏报 {d_info['missed']} 轮。"
         f"三条确认在报出当天出现的次数：内部走坏 {d_info['which_counts']['a']}、去杠杆 {d_info['which_counts']['b']}、急跌 {d_info['which_counts']['c']}。", "",
         "| 高点 | 低点 | 最终跌幅 | 报出日 | 报出时已跌 | 哪几条 | 及时 | 报出后又跌 |", "|---|---|---|---|---|---|---|---|"]
    name = {"a": "内部走坏", "b": "去杠杆", "c": "急跌"}
    for r in rows:
        L.append(f"| {r['peak']:%Y-%m-%d} | {r['trough']:%Y-%m-%d}{'' if r['finished'] else '（未结束）'} | {r['depth']:.0%} | "
                 f"{'没报' if r['signal'] is None else format(r['signal'], '%Y-%m-%d')} | {sp(r['depth_at_signal'])} | "
                 f"{'、'.join(name[k] for k in r['which'])} | {'是' if r['timely'] else '否'} | {sp(r['more_after_signal'])} |")
    L += ["", "### 二、冲击之后（H-S1、H-S2）", "",
          "| 检验 | 第一组段数 | 其中发生 | 比例 | 第二组段数 | 其中发生 | 比例 | 精确检验 p |", "|---|---|---|---|---|---|---|---|",
          jrow("H-S1 早段（一）对晚段（二），发生 = 先跌 5%，全部", hs1["all"]),
          jrow("H-S1，2010–2015", hs1["y2010_2015"]), jrow("H-S1，2016 至今", hs1["y2016_now"]),
          jrow("H-S2 没有很快收复（一）对很快收复（二），发生 = 从第 3 个交易日收盘算起先跌 5%，全部", hs2["all"]),
          jrow("H-S2，2010–2015", hs2["y2010_2015"]), jrow("H-S2，2016 至今", hs2["y2016_now"]),
          jrow("只报告（天然对很快收复有利，不判定）：第 4–23 个交易日收盘跌破冲击日收盘，没有很快收复（一）对很快收复（二）", fp3_cmp), "",
          f"H-S1 结论：{'**过关**' if hs1['pass'] else '不过关'}；H-S2 结论：{'**过关**' if hs2['pass'] else '不过关'}", "",
          "历史对照（只描述）：", "",
          "| 位置 | 段数 | 之后 20 日先跌 5% | 先涨 5% | 都没碰到 | 5 日涨跌中位数 | 20 日 | 60 日 | 20 日内收盘跌破冲击日收盘 | 10 个交易日内有 +2 政策事件 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ("早段", "晚段", "全部"):
        h = history[k]
        L.append(f"| {k} | {h['n']} | {h['first_down']} | {h['first_up']} | {h['neither']} | {sp(h['r5_median'])} | {sp(h['r20_median'])} | "
                 f"{sp(h['r60_median'])} | {pc(h['broke_within20'])} | {h['policy_plus2_within10']} |")
    out = ROOT / "results" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "shock_depth.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "shock_depth.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
