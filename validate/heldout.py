"""第 3 步：按“反转”思路重新设计的两个检验，只用 2010–2015 年这段还没用来下结论的历史（用户 2026-12-09 同意）。

假设和过关标准写在 PRE_REGISTERED 里，跑之前写定，只跑一次。2016 年至今的同样统计只作对照（方向已经看过）。
输出：results/validation/heldout.md、heldout.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from states import CACHE, ROOT  # noqa: E402

RNG = np.random.default_rng(20261209)
N_PERM = 1000
H0, H1 = pd.Timestamp("2010-01-01"), pd.Timestamp("2015-12-31")
REF0 = pd.Timestamp("2016-01-01")

PRE_REGISTERED = """## 假设和过关标准（跑之前写定，2026-12-09）

第一版检验（2016 年至今）里，赚钱效应和主线的方向都和原设计相反，像是短期反转。
按用户同意的做法，把“反转”写成假设，只用 2010-01-01 至 2015-12-31 检验，每个只跑一次。

- **R1 赚钱效应反转**：赚钱效应按判定规则第 3 节原样计算（阈值不改）。比较“逆风”日和“顺风”日之后 20 个交易日全市场等权的平均涨跌。
  过关：逆风减顺风大于 0；而且把状态序列整段随机错开 1000 次，差值同样大或更大的不超过 5%。
- **R2 主线反转**：每天按第 2 节的强度给申万二级行业排名，取强度前 5 的行业，看它们之后 10 个交易日相对全市场等权的平均超额。
  过关：平均超额小于 0；而且每天随机抽 5 个行业、抽 1000 次，平均超额同样低或更低的不超过 5%。
  强度后 5 的行业之后 10 日的超额只报告，不判定。
  数据：自建的申万二级成分股指数如果在 2010–2013 年平均每天少于 50 个行业（成分股归属记录不够早），
  就改用申万公布的二级行业指数，强度只用三项（5 日涨幅、20 日涨幅、成交占比变化）。
- 2016 年至今的同样统计列在后面，只作对照，不参与判定。
"""


def fwd(s: pd.Series, h: int) -> pd.Series:
    return s.shift(-h) / s - 1


def r1(st: pd.DataFrame, lo, hi) -> dict:
    d = st[(st.index >= lo) & (st.index <= hi)]
    r = fwd(st["ew_index"], 20).reindex(d.index)
    df = pd.DataFrame({"s": d["money"], "r": r}).dropna()
    def stat(x):
        a, b = x.loc[x["s"] == "逆风", "r"], x.loc[x["s"] == "顺风", "r"]
        return (a.mean() - b.mean()) if len(a) and len(b) else np.nan
    obs = stat(df)
    out = {"obs": None if pd.isna(obs) else round(float(obs), 4),
           "days": {k: int((df["s"] == k).sum()) for k in ("逆风", "一般", "顺风")},
           "mean": {k: round(float(df.loc[df["s"] == k, "r"].mean()), 4) for k in ("逆风", "一般", "顺风") if (df["s"] == k).any()}}
    if pd.isna(obs):
        out.update(p=None, passed=False)
        return out
    cnt = 0
    for _ in range(N_PERM):
        k = int(RNG.integers(60, max(61, len(df) - 60)))
        sh = df.assign(s=np.roll(df["s"].values, k))
        v = stat(sh)
        cnt += bool(pd.notna(v) and v >= obs)
    p = cnt / N_PERM
    out.update(p=p, passed=bool(obs > 0 and p <= 0.05))
    return out


def industry_table() -> tuple[pd.DataFrame, str]:
    """返回 date、l2、strength、ex10；以及用的是哪种数据。"""
    ml = pd.read_parquet(CACHE / "mainline_daily.parquet", columns=["date", "l2", "strength", "ex10"])
    early = ml[(ml["date"] >= H0) & (ml["date"] < "2014-01-01")]
    per_day = early.groupby("date")["l2"].nunique().mean() if len(early) else 0
    if per_day >= 50:
        return ml, f"自建申万二级成分股指数（2010–2013 年平均每天 {per_day:.0f} 个行业）"
    sw = pd.read_parquet(CACHE / "misc_sw_index.parquet")
    sw = sw[sw["level"].astype(str) == "二级行业"].copy()
    sw["date"] = pd.to_datetime(sw["日期"], errors="coerce")
    sw["close"] = pd.to_numeric(sw["收盘"], errors="coerce")
    sw["amt"] = pd.to_numeric(sw["成交额"], errors="coerce")
    sw = sw.dropna(subset=["date", "close"]).drop_duplicates(["sw_code", "date"]).sort_values(["sw_code", "date"])
    g = sw.groupby("sw_code")
    sw["r5"] = sw["close"] / g["close"].shift(5) - 1
    sw["r20"] = sw["close"] / g["close"].shift(20) - 1
    sw["share"] = sw["amt"] / sw.groupby("date")["amt"].transform("sum")
    sw["share5"] = g["share"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    sw["d_share"] = sw["share5"] - sw.groupby("sw_code")["share5"].shift(20)
    for c in ("r5", "r20", "d_share"):
        sw[f"p_{c}"] = sw.groupby("date")[c].rank(pct=True)
    sw["strength"] = sw[["p_r5", "p_r20", "p_d_share"]].mean(axis=1)
    mk = pd.read_parquet(CACHE / "market_daily.parquet")["ew_index"]
    sw["ex10"] = (sw.groupby("sw_code")["close"].shift(-10) / sw["close"] - 1) - sw["date"].map(fwd(mk, 10))
    out = sw.rename(columns={"sw_code": "l2"})[["date", "l2", "strength", "ex10"]]
    return out, f"申万公布的二级行业指数（自建指数 2010–2013 年平均每天只有 {per_day:.0f} 个行业，按事先写定的规则改用）"


def r2(tab: pd.DataFrame, lo, hi) -> dict:
    d = tab[(tab["date"] >= lo) & (tab["date"] <= hi)].dropna(subset=["strength", "ex10"])
    d = d.assign(rk=d.groupby("date")["strength"].rank(ascending=False, method="first"),
                 rk_low=d.groupby("date")["strength"].rank(ascending=True, method="first"))
    top, bot = d[d["rk"] <= 5], d[d["rk_low"] <= 5]
    obs = float(top["ex10"].mean()) if len(top) else np.nan
    out = {"days": int(d["date"].nunique()), "industries_per_day": round(float(d.groupby("date").size().mean()), 1),
           "top5_mean_ex10": round(obs, 4) if pd.notna(obs) else None,
           "top5_neg_share": round(float((top["ex10"] < 0).mean()), 3) if len(top) else None,
           "bottom5_mean_ex10": round(float(bot["ex10"].mean()), 4) if len(bot) else None}
    if pd.isna(obs):
        out.update(p=None, passed=False)
        return out
    arrs = [g["ex10"].values for _, g in d.groupby("date") if len(g) >= 5]
    cnt = 0
    for _ in range(N_PERM):
        s_, n_ = 0.0, 0
        for a in arrs:
            s_ += a[RNG.random(len(a)).argsort()[:5]].sum()
            n_ += 5
        cnt += (s_ / n_) <= obs
    p = cnt / N_PERM
    out.update(p=p, passed=bool(obs < 0 and p <= 0.05))
    return out


def main():
    st = pd.read_parquet(CACHE / "states_daily.parquet")
    tab, src = industry_table()
    rep = {"R1_2010_2015": r1(st, H0, H1), "R1_2016_now": r1(st, REF0, st.index.max()),
           "R2_source": src, "R2_2010_2015": r2(tab, H0, H1), "R2_2016_now": r2(tab, REF0, tab["date"].max())}
    a, b = rep["R1_2010_2015"], rep["R2_2010_2015"]
    pct = lambda x: "" if x is None else f"{x:+.2%}"
    L = ["# 第 3 步：反转假设的样本外检验（2010–2015）", "", PRE_REGISTERED, "## 结果", "",
         "| 检验 | 统计量 | 随机检验 p | 结论 |", "|---|---|---|---|",
         f"| R1 赚钱效应反转（逆风 − 顺风，之后 20 日） | {pct(a['obs'])} | {a['p'] if a['p'] is not None else ''} | {'**过关**' if a['passed'] else '不过关'} |",
         f"| R2 主线反转（强度前 5，之后 10 日超额） | {pct(b['top5_mean_ex10'])} | {b['p'] if b['p'] is not None else ''} | {'**过关**' if b['passed'] else '不过关'} |",
         "", f"R1 各状态天数（2010–2015）：{a['days']}；之后 20 日平均：{ {k: pct(v) for k, v in a['mean'].items()} }",
         f"R2 数据：{src}；平均每天 {b['industries_per_day']} 个行业；强度前 5 之后 10 日超额为负的比例 {b['top5_neg_share']}；"
         f"强度后 5 之后 10 日平均超额 {pct(b['bottom5_mean_ex10'])}（只报告）", "",
         "## 对照：2016 年至今（方向已经看过，不参与判定）", "",
         f"- R1：逆风 − 顺风 {pct(rep['R1_2016_now']['obs'])}，p = {rep['R1_2016_now']['p']}",
         f"- R2：强度前 5 之后 10 日超额 {pct(rep['R2_2016_now']['top5_mean_ex10'])}，p = {rep['R2_2016_now']['p']}；"
         f"强度后 5 {pct(rep['R2_2016_now']['bottom5_mean_ex10'])}"]
    out = ROOT / "results" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "heldout.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "heldout.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
