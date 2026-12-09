"""第 3 步：检验说明书第 14 节的问题（这一版做问题 1、3、4；问题 2 主线、问题 5 稳市资金和政策底下一版做）。

过关标准在跑之前写定，写在报告开头，每个问题只跑一次，不为了结果好看改参数。
主样本 2016-01-01 至今，分两段：2016–2020、2021 至今。2010–2015 只作参考（不计入过关判断）。
随机检验用“整段平移”：把状态序列整体错开一个随机天数（至少 60 天），保留状态本身的持续性，
比逐日打乱更严格。各做 1000 次。

输出：results/validation/report.md 和 report.json（只有统计数字）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
OUT = ROOT / "results" / "validation"
RNG = np.random.default_rng(20261209)
N_PERM = 1000
MAIN0, SPLIT = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-01-01")

PRE_REGISTERED = """## 过关标准（跑之前写定）

- **问题 1 情绪阶段**：主检验看之后 5 个交易日全市场等权的平均涨跌（情绪周期是短线工具）。过关要同时满足：
  ① 全样本里平均涨跌最好和最差的两个阶段，在 2016–2020 和 2021 至今两段里，好坏方向都一致；
  ② 把阶段序列随机错开 1000 次，最好与最差阶段的差距能做到同样大或更大的，不超过 5%。
  10、20 日只作参考。各阶段出现频率先报告：任何一个阶段低于 5% 或高于 40%，说明阈值要按频率调整（只看频率、不看涨跌）。
- **问题 1 赚钱效应**：同样的两条，主检验看之后 20 个交易日（赚钱效应是波段工具）；5、10 日只作参考。
- **问题 2 主线**（申万二级行业；同花顺概念没有成分股，不检验）：主线在“主升”阶段时，该行业之后 10 个交易日相对全市场等权的超额平均为正；
  在“退潮”阶段时平均为负。过关要同时满足：① 两段历史里方向都对；② 每天在全部行业里随机抽同样多个行业当作“主升”（或“退潮”），
  抽 1000 次，平均超额能做到同样好（退潮：同样差）的不超过 5%。启动、分歧、二波只报告不判定。
- **问题 3 顶部**：顶部信号出现后（每段信号的第一天），中证全指 20 个交易日内最大回撤达到 10% 的比例，
  和 3 个月（63 个交易日）内达到 15% 的比例。过关：至少一项不低于全部交易日基础比例的 1.5 倍，且随机检验不超过 5%。
- **问题 3 底部**：市场底确认后（每段的第一天），中证全指 20、60 个交易日后上涨的比例。
  过关：两项都比全部交易日的基础比例高 15 个百分点以上，且随机检验不超过 5%。小盘底用中证 1000 同样检验。
- **问题 5 稳市资金和政策底**：只做描述统计，不设过关标准（样本只有几次）。
- **问题 4 相似情形**：情绪 × 赚钱效应 × 大势的组合，用 2016–2020 算出各组合之后 20 日的平均涨跌相对整体平均的偏离，
  对照 2021 至今同一组合的实际偏离。只比两段都至少有 20 天、8 段的组合。过关：至少三分之二的组合方向一致。
"""


def fwd(series: pd.Series, h: int) -> pd.Series:
    return series.shift(-h) / series - 1


def fwd_maxdd(series: pd.Series, h: int) -> pd.Series:
    """之后 h 个交易日内，相对今天收盘的最大回撤（负数）。"""
    v = series.values
    out = np.full(len(v), np.nan)
    for i in range(len(v) - 1):
        w = v[i + 1: i + 1 + h]
        if len(w) == h:
            out[i] = w.min() / v[i] - 1
    return pd.Series(out, index=series.index)


def episodes(mask: pd.Series) -> int:
    m = mask.astype(bool).values
    return int(((m[1:] & ~m[:-1]).sum()) + (1 if len(m) and m[0] else 0))


def shifted(labels: pd.Series) -> pd.Series:
    k = int(RNG.integers(60, max(61, len(labels) - 60)))
    return pd.Series(np.roll(labels.values, k), index=labels.index)


def state_test(labels: pd.Series, ret: pd.Series, min_days: int = 30) -> dict:
    df = pd.DataFrame({"s": labels, "r": ret}).dropna()
    def stats(d):
        g = d.groupby("s")["r"]
        t = pd.DataFrame({"mean": g.mean(), "up": g.apply(lambda x: (x > 0).mean()), "days": g.size()})
        return t[t["days"] >= min_days]
    full = stats(df)
    if len(full) < 2:
        return {"ok": False, "note": "可比的状态不足两个"}
    best, worst = full["mean"].idxmax(), full["mean"].idxmin()
    spread = full.loc[best, "mean"] - full.loc[worst, "mean"]
    halves = {}
    consistent = True
    for name, d in (("2016–2020", df[df.index < SPLIT]), ("2021 至今", df[df.index >= SPLIT])):
        s = stats(d)
        if best in s.index and worst in s.index:
            gap = s.loc[best, "mean"] - s.loc[worst, "mean"]
            halves[name] = round(float(gap), 4)
            consistent &= gap > 0
        else:
            halves[name] = None
            consistent = False
    cnt = 0
    for _ in range(N_PERM):
        sh = stats(pd.DataFrame({"s": shifted(df["s"]), "r": df["r"]}))
        if len(sh) >= 2 and sh["mean"].max() - sh["mean"].min() >= spread:
            cnt += 1
    p = cnt / N_PERM
    eps = {k: episodes(df["s"] == k) for k in full.index}
    table = {k: {"mean": round(float(v["mean"]), 4), "up": round(float(v["up"]), 3), "days": int(v["days"]),
                 "episodes": eps[k]} for k, v in full.iterrows()}
    return {"best": best, "worst": worst, "spread": round(float(spread), 4), "halves_gap": halves,
            "consistent": bool(consistent), "p": p, "pass": bool(consistent and p <= 0.05), "table": table}


def event_test(flag: pd.Series, outcome: pd.Series, kind: str) -> dict:
    """flag：每段信号的第一天；outcome：布尔结果（命中）。和全部交易日的基础比例比，随机检验用整段平移。"""
    df = pd.DataFrame({"f": flag.astype(bool), "o": outcome}).dropna()
    first = df["f"] & ~df["f"].shift(1, fill_value=False)
    n = int(first.sum())
    base = float(df["o"].mean())
    if n == 0:
        return {"n": 0, "base": round(base, 3), "pass": False, "note": "样本内没有出现过"}
    hit = float(df.loc[first, "o"].mean())
    cnt = 0
    for _ in range(N_PERM):
        fs = shifted(first)
        if fs.sum() and df.loc[fs.astype(bool), "o"].mean() >= hit:
            cnt += 1
    p = cnt / N_PERM
    ok = (hit >= 1.5 * base) if kind == "ratio" else (hit >= base + 0.15)
    return {"n": n, "hit": round(hit, 3), "base": round(base, 3), "p": p, "pass": bool(ok and p <= 0.05),
            "dates": [f"{d:%Y-%m-%d}" for d in df.index[first]]}


def q2_test() -> dict:
    p = CACHE / "mainline_daily.parquet"
    if not p.exists():
        return {"note": "主线数据没有生成"}
    ind = pd.read_parquet(p, columns=["date", "l2", "is_main", "stage", "ex10"])
    ind = ind[(ind["date"] >= MAIN0) & ind["ex10"].notna()]
    res = {}
    by_date = {d: g for d, g in ind.groupby("date")}
    for stage, sign in (("主升", 1), ("退潮", -1), ("启动", 1), ("二波", 1), ("分歧", 0)):
        sel = ind[ind["is_main"].fillna(False) & (ind["stage"] == stage)]
        if not len(sel):
            res[stage] = {"n": 0}
            continue
        obs = float(sel["ex10"].mean())
        halves = {"2016–2020": float(sel[sel["date"] < SPLIT]["ex10"].mean()) if (sel["date"] < SPLIT).any() else None,
                  "2021 至今": float(sel[sel["date"] >= SPLIT]["ex10"].mean()) if (sel["date"] >= SPLIT).any() else None}
        r = {"n": int(len(sel)), "days": int(sel["date"].nunique()), "mean_ex10": round(obs, 4),
             "pos_share": round(float((sel["ex10"] > 0).mean()), 3),
             "halves": {k: (round(v, 4) if v is not None else None) for k, v in halves.items()}}
        if sign != 0 and stage in ("主升", "退潮"):
            k_by_date = sel.groupby("date").size()
            arrs = [(by_date[d]["ex10"].values, int(k)) for d, k in k_by_date.items()]
            tot_k = sum(k for _, k in arrs)
            cnt = 0
            for _ in range(N_PERM):
                s_ = 0.0
                for a, k in arrs:
                    s_ += a[RNG.random(len(a)).argsort()[:k]].sum()
                m_ = s_ / tot_k
                cnt += (m_ >= obs) if sign > 0 else (m_ <= obs)
            p_ = cnt / N_PERM
            ok_dir = all(v is not None and (v > 0 if sign > 0 else v < 0) for v in halves.values())
            r.update(p=p_, consistent=bool(ok_dir), passed=bool(ok_dir and p_ <= 0.05))
        res[stage] = r
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    st = pd.read_parquet(CACHE / "states_daily.parquet")
    st = st[st.index >= MAIN0]
    ew = st["ew_index"]
    idx = st["index"]
    rep = {"sample": f"{st.index.min():%Y-%m-%d} 至 {st.index.max():%Y-%m-%d}", "days": len(st)}

    # 问题 1
    freq = st["emotion"].value_counts(normalize=True).round(3).to_dict()
    rep["q1_emotion_freq"] = freq
    rep["q1_emotion"] = {h: state_test(st["emotion"], fwd(ew, h)) for h in (5, 10, 20)}
    rep["q1_money"] = {h: state_test(st["money"], fwd(ew, h)) for h in (5, 10, 20)}

    # 问题 2
    rep["q2"] = q2_test()

    # 问题 3
    dd20, dd63 = fwd_maxdd(idx, 20), fwd_maxdd(idx, 63)
    rep["q3_top"] = {
        "顶部信号·20日回撤10%": event_test(st["top"] == "顶部信号", (dd20 <= -0.10).where(dd20.notna()), "ratio"),
        "顶部信号·3个月回撤15%": event_test(st["top"] == "顶部信号", (dd63 <= -0.15).where(dd63.notna()), "ratio"),
        "风险积累·20日回撤10%": event_test(st["top"] == "风险积累", (dd20 <= -0.10).where(dd20.notna()), "ratio"),
        "风险积累·3个月回撤15%": event_test(st["top"] == "风险积累", (dd63 <= -0.15).where(dd63.notna()), "ratio"),
    }
    i1000 = None
    try:
        from states import read_index
        i1000 = read_index("000852").reindex(st.index)
    except Exception:  # noqa: BLE001
        pass
    rep["q3_bottom"] = {
        "市场底·20日后上涨": event_test(st["market_bottom"], (fwd(idx, 20) > 0).where(fwd(idx, 20).notna()), "diff"),
        "市场底·60日后上涨": event_test(st["market_bottom"], (fwd(idx, 60) > 0).where(fwd(idx, 60).notna()), "diff"),
    }
    if i1000 is not None:
        rep["q3_bottom"]["小盘底·20日后中证1000上涨"] = event_test(st["small_bottom"], (fwd(i1000, 20) > 0).where(fwd(i1000, 20).notna()), "diff")
        rep["q3_bottom"]["小盘底·60日后中证1000上涨"] = event_test(st["small_bottom"], (fwd(i1000, 60) > 0).where(fwd(i1000, 60).notna()), "diff")
    rep["q3_panic_days"] = int(st["P"].sum())

    # 问题 5（描述统计）
    q5 = {"policy_bottoms": []}
    full_idx = st["index"]
    mb_days = st.index[st["market_bottom"].astype(bool)]
    for d in st.index[st["policy_bottom"].astype(bool)]:
        i = st.index.get_loc(d)
        nxt = [x for x in mb_days if x >= d]
        gap = (st.index.get_loc(nxt[0]) - i) if nxt else None
        w = full_idx.iloc[i: i + 61]
        sd = bool(st["second_dip"].iloc[i: i + 61].any())
        q5["policy_bottoms"].append({
            "date": f"{d:%Y-%m-%d}", "days_to_market_bottom": gap, "second_dip": sd,
            "max_drop_60d": round(float(w.min() / full_idx.iloc[i] - 1), 4),
            "ret20": round(float(fwd(full_idx, 20).iloc[i]), 4) if pd.notna(fwd(full_idx, 20).iloc[i]) else None,
            "ret60": round(float(fwd(full_idx, 60).iloc[i]), 4) if pd.notna(fwd(full_idx, 60).iloc[i]) else None})
    up20 = (fwd(full_idx, 20) > 0).where(fwd(full_idx, 20).notna())
    q5["prop_large"] = event_test(st["prop_large"], up20, "diff")
    if i1000 is not None:
        u1000 = (fwd(i1000, 20) > 0).where(fwd(i1000, 20).notna())
        q5["prop_small"] = event_test(st["prop_small"], u1000, "diff")
    dd20_5 = (dd20 <= -0.05).where(dd20.notna())
    q5["T7"] = event_test(st["T7"], dd20_5, "ratio")
    rep["q5"] = q5

    # 问题 4
    combo = st["emotion"].astype(str) + "·" + st["money"].astype(str) + "·" + st["background"].astype(str)
    r20 = fwd(ew, 20)
    rows = []
    for c in combo.unique():
        a = pd.DataFrame({"r": r20, "c": combo})
        h1, h2 = a[a.index < SPLIT], a[a.index >= SPLIT]
        x1, x2 = h1[h1["c"] == c]["r"].dropna(), h2[h2["c"] == c]["r"].dropna()
        e1, e2 = episodes(h1["c"] == c), episodes(h2["c"] == c)
        if len(x1) >= 20 and len(x2) >= 20 and e1 >= 8 and e2 >= 8:
            d1, d2 = x1.mean() - h1["r"].mean(), x2.mean() - h2["r"].mean()
            rows.append({"combo": c, "dev_2016_2020": round(float(d1), 4), "dev_2021_now": round(float(d2), 4),
                         "same": bool(np.sign(d1) == np.sign(d2)), "days": [len(x1), len(x2)]})
    agree = (sum(r["same"] for r in rows) / len(rows)) if rows else None
    rep["q4"] = {"eligible": len(rows), "agree_share": agree, "pass": bool(rows and agree >= 2 / 3), "rows": rows}

    # 报告
    L = ["# 第 3 步检验结果（第一版：问题 1–5）", "", f"样本：{rep['sample']}，{rep['days']} 个交易日。"
         "只有统计数字。规则按判定规则 v0.5；情绪阶段的阈值按频率校准过（见 emotion_calibration.md）；顶部 T6、底部“新主线”已接上主线结果；T7 只提示、不计入条数。", "",
         PRE_REGISTERED, "## 问题 1：情绪阶段", "",
         "出现频率：" + "，".join(f"{k} {v:.0%}" for k, v in freq.items()), ""]

    def state_block(title, res, main_h):
        out = [f"### {title}", ""]
        for h, r in res.items():
            if "table" not in r:
                out.append(f"- {h} 日：{r.get('note')}")
                continue
            tag = "（主检验）" if h == main_h else "（参考）"
            out.append(f"- **{h} 日{tag}**：最好 {r['best']}、最差 {r['worst']}，差 {r['spread']:.2%}；"
                       f"两段的差：{r['halves_gap']}；方向一致：{'是' if r['consistent'] else '否'}；随机检验 p = {r['p']:.3f}；"
                       f"{'**过关**' if r['pass'] else '不过关'}")
        r = res[main_h]
        if "table" in r:
            out += ["", f"| 状态 | 之后 {main_h} 日平均涨跌 | 上涨比例 | 天数 | 段数 |", "|---|---|---|---|---|"]
            out += [f"| {k} | {v['mean']:.2%} | {v['up']:.0%} | {v['days']} | {v['episodes']} |" for k, v in r["table"].items()]
        return out + [""]
    L += state_block("情绪阶段（全市场等权）", rep["q1_emotion"], 5)
    L += ["## 问题 1：赚钱效应", ""] + state_block("赚钱效应（全市场等权）", rep["q1_money"], 20)
    L += ["## 问题 2：主线（申万二级行业）", "", "| 阶段 | 主线·天数 | 之后 10 日平均超额 | 超额为正的比例 | 2016–2020 | 2021 至今 | 随机检验 p | 结论 |",
          "|---|---|---|---|---|---|---|---|"]
    for stg, v in rep["q2"].items():
        if not isinstance(v, dict) or not v.get("n"):
            L.append(f"| {stg} | 0 |  |  |  |  |  |  |")
            continue
        h = v["halves"]
        fmt = lambda x: "" if x is None else f"{x:+.2%}"
        concl = ("**过关**" if v.get("passed") else "不过关") if "passed" in v else "只报告"
        pv = f"{v['p']:.3f}" if "p" in v else ""
        L.append(f"| {stg} | {v['n']} | {v['mean_ex10']:+.2%} | {v['pos_share']:.0%} | {fmt(h['2016–2020'])} | {fmt(h['2021 至今'])} | {pv} | {concl} |")
    L += ["", "## 问题 3：顶和底", "", "| 检验 | 段数 | 命中比例 | 基础比例 | 随机检验 p | 结论 |", "|---|---|---|---|---|---|"]
    for k, v in {**rep["q3_top"], **rep["q3_bottom"]}.items():
        if v.get("n", 0) == 0:
            L.append(f"| {k} | 0 |  | {v.get('base', 0):.0%} |  | 没出现过 |")
        else:
            verdict = '**过关**' if v['pass'] else '不过关'
            if k in rep["q3_top"]:
                verdict += "（顶部信号已暂停，只记录）"
            L.append(f"| {k} | {v['n']} | {v['hit']:.0%} | {v['base']:.0%} | {v['p']:.3f} | {verdict} |")
    L += ["", "顶部信号按用户 2026-12-09 的决定先从报告里拿掉，等重新设计；这里的数字只记录接上 T6 之后的情况，不作结论。", "",
          "各信号出现的日期（每段第一天）：", ""]
    for k, v in {**rep["q3_top"], **rep["q3_bottom"]}.items():
        if v.get("dates"):
            L.append(f"- {k}：{', '.join(v['dates'][:40])}{' …' if len(v['dates']) > 40 else ''}")
    q5 = rep["q5"]
    L += ["", "## 问题 5：稳市资金和政策底（只作描述）", "",
          "政策事件表（data/manual/policy_events.csv）每条都有来源链接，是按判定规则第 8 节事后整理的。稳市资金只用上交所 ETF 份额（深市没有历史），名称里能认出跟踪指数的才计入。", "",
          "| 政策底日期 | 到市场底隔几天 | 60 天内二次探底 | 60 天内再跌最多 | 之后 20 日 | 之后 60 日 |", "|---|---|---|---|---|---|"]
    for r in q5["policy_bottoms"]:
        f = lambda x: "" if x is None else f"{x:+.1%}"
        L.append(f"| {r['date']} | {r['days_to_market_bottom'] if r['days_to_market_bottom'] is not None else '没确认'} | "
                 f"{'是' if r['second_dip'] else '否'} | {f(r['max_drop_60d'])} | {f(r['ret20'])} | {f(r['ret60'])} |")
    for k, label in (("prop_large", "大盘托底（之后 20 日中证全指上涨）"), ("prop_small", "小盘托底（之后 20 日中证1000上涨）"),
                     ("T7", "稳市资金疑似撤出（之后 20 日回撤 5%）")):
        v = q5.get(k)
        if v is None:
            continue
        if v.get("n", 0) == 0:
            L.append(f"- {label}：样本内没出现过")
        else:
            L.append(f"- {label}：{v['n']} 段，命中 {v['hit']:.0%}，基础比例 {v['base']:.0%}；日期 {', '.join(v['dates'][:20])}")
    q4 = rep["q4"]
    L += ["", "## 问题 4：相似情形的统计稳不稳", "",
          f"两段都够样本的组合 {q4['eligible']} 个，方向一致的比例 "
          f"{(q4['agree_share'] or 0):.0%}：{'**过关**' if q4['pass'] else '不过关'}", ""]
    if q4["rows"]:
        L += ["| 组合（情绪·赚钱效应·大势） | 2016–2020 偏离 | 2021 至今偏离 | 一致 |", "|---|---|---|---|"]
        L += [f"| {r['combo']} | {r['dev_2016_2020']:+.2%} | {r['dev_2021_now']:+.2%} | {'是' if r['same'] else '否'} |" for r in q4["rows"]]
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L[:60]), flush=True)


if __name__ == "__main__":
    sys.exit(main())
