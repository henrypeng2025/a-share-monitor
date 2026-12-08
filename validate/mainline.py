"""第 3 步问题 2：主线（按判定规则 v0.5 第 2 节，用申万二级行业）。

申万二级行业的指数用成分股自己算：每天成分股（按当时的行业归属，非 ST、上市满 20 天）的等权平均涨跌。
同花顺概念没有成分股，这里不检验，结果里写明。

输入：data/cache/stock_flags.parquet、misc_sw_member_hist.parquet、market_daily.parquet
输出：data/cache/mainline_daily.parquet（每天每个行业一行：强度、是否主线、阶段、之后 10 日超额）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"


def membership() -> pd.DataFrame:
    m = pd.read_parquet(CACHE / "misc_sw_member_hist.parquet")
    m = m.rename(columns={"symbol": "code"})
    m["code"] = m["code"].astype(str).str.extract(r"(\d{6})")[0]
    m["start_date"] = pd.to_datetime(m["start_date"], errors="coerce")
    m["l2"] = m["industry_code"].astype(str).str[:4]
    return m.dropna(subset=["code", "start_date"]).sort_values("start_date")[["code", "start_date", "l2"]]


def industry_panel(fl: pd.DataFrame, mem: pd.DataFrame) -> pd.DataFrame:
    fl = fl[fl["in_universe"]].sort_values("date")
    fl = pd.merge_asof(fl, mem, left_on="date", right_on="start_date", by="code", direction="backward")
    fl = fl.dropna(subset=["l2"])
    fl["ma10"] = fl.sort_values(["code", "date"]).groupby("code")["adj"].transform(lambda s: s.rolling(10, min_periods=10).mean())
    fl["zt_or_hi"] = (fl["zt"] | (fl["adj"] >= fl["hi20"])).astype(float)
    fl["above20"] = (fl["adj"] > fl["ma20"]).astype(float)
    fl["up"] = (fl["ret"] > 0).astype(float)
    g = fl.groupby(["date", "l2"])
    ind = pd.DataFrame({
        "ret": g["ret"].mean(), "amount": g["amount"].sum(), "n": g.size(),
        "zt_or_hi": g["zt_or_hi"].mean(), "above20": g["above20"].mean(), "up_share": g["up"].mean(),
    }).reset_index()
    # 龙头：连板最高（≥3）的；没有就取近 20 日涨幅最大的
    fl["lead_key"] = np.where(fl["streak"] >= 3, 10 + fl["streak"], fl["r20"].fillna(-9))
    idx = fl.groupby(["date", "l2"])["lead_key"].idxmax()
    lead = fl.loc[idx, ["date", "l2", "ret", "adj", "ma10", "streak", "code"]].rename(
        columns={"ret": "lead_ret", "adj": "lead_adj", "ma10": "lead_ma10", "streak": "lead_streak", "code": "lead_code"})
    ind = ind.merge(lead, on=["date", "l2"], how="left")
    ind = ind[ind["n"] >= 10]                                   # 成分股少于 10 只的不算
    ind = ind.sort_values(["l2", "date"])
    ind["level"] = ind.groupby("l2")["ret"].transform(lambda s: (1 + s.fillna(0)).cumprod())
    tot = ind.groupby("date")["amount"].transform("sum")
    ind["amt_share"] = ind["amount"] / tot
    ind["amt_share5"] = ind.groupby("l2")["amt_share"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    gg = ind.groupby("l2")
    ind["r5"] = ind["level"] / gg["level"].shift(5) - 1
    ind["r20"] = ind["level"] / gg["level"].shift(20) - 1
    ind["zt_hi5"] = gg["zt_or_hi"].transform(lambda s: s.rolling(5, min_periods=3).max())
    ind["d_share"] = ind["amt_share5"] - gg["amt_share5"].shift(20)
    ind["ma10"] = gg["level"].transform(lambda s: s.rolling(10, min_periods=10).mean())
    ind["amt5avg"] = gg["amount"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    # 强度：四项在当天全部行业中的排名百分位取平均
    for c in ("r5", "r20", "zt_hi5", "d_share"):
        ind[f"p_{c}"] = ind.groupby("date")[c].rank(pct=True)
    ind["strength"] = ind[["p_r5", "p_r20", "p_zt_hi5", "p_d_share"]].mean(axis=1)
    ind["rank"] = ind.groupby("date")["strength"].rank(ascending=False, method="first")
    ind["r5_rank"] = ind.groupby("date")["r5"].rank(ascending=False, method="first")
    return ind


def main_lines(ind: pd.DataFrame) -> pd.DataFrame:
    """认定与移出、阶段判定（第 2 节）。逐个行业按时间走一遍。"""
    out = []
    dates = sorted(ind["date"].unique())
    piv = {c: ind.pivot(index="date", columns="l2", values=c) for c in
           ("rank", "r5_rank", "level", "ma10", "amt_share5", "amount", "amt5avg", "ret", "up_share", "above20",
            "lead_ret", "lead_adj", "lead_ma10", "lead_streak")}
    rank = piv["rank"]
    for l2 in rank.columns:
        is_main, in5, out10 = False, 0, 0
        days_main, stage, start_i, peak_share, round_high, div_day = 0, None, None, 0.0, -np.inf, None
        below_ma = 0
        for i, d in enumerate(dates):
            r = rank.at[d, l2] if d in rank.index else np.nan
            if pd.isna(r):
                continue
            in5 = in5 + 1 if r <= 5 else 0
            out10 = out10 + 1 if r > 10 else 0
            if not is_main and in5 >= 3:
                is_main, days_main, start_i, stage = True, 0, max(0, i - 20), "启动"
                peak_share = float(np.nanmax(piv["amt_share5"][l2].iloc[start_i: i + 1].values))
                round_high = float(np.nanmax(piv["level"][l2].iloc[start_i: i + 1].values))
                div_day = None
            elif is_main and out10 >= 3:
                is_main, stage = False, None
            if not is_main:
                out.append((d, l2, False, None, days_main))
                continue
            days_main += 1
            lv, ma10 = piv["level"].at[d, l2], piv["ma10"].at[d, l2]
            sh = piv["amt_share5"].at[d, l2]
            peak_share = max(peak_share, sh if pd.notna(sh) else 0)
            new_high = lv > round_high
            round_high = max(round_high, lv)
            below_ma = below_ma + 1 if (pd.notna(ma10) and lv < ma10) else 0
            lr, la, lm, ls = (piv[c].at[d, l2] for c in ("lead_ret", "lead_adj", "lead_ma10", "lead_streak"))
            prev_ls = piv["lead_streak"][l2].iloc[i - 1] if i > 0 else 0
            amt, a5, rt, ups = piv["amount"].at[d, l2], piv["amt5avg"].at[d, l2], piv["ret"].at[d, l2], piv["up_share"].at[d, l2]
            ab20 = piv["above20"].at[d, l2]
            r5r = piv["r5_rank"].at[d, l2]
            hi5 = bool(np.nanmax(piv["level"][l2].iloc[max(0, i - 4): i + 1].values) >= round_high - 1e-12)
            if (below_ma >= 2 and pd.notna(sh) and sh <= 0.7 * peak_share) or \
               (pd.notna(la) and pd.notna(lm) and la < lm and r5r > 10):
                stage = "退潮"
            elif (pd.notna(lr) and lr < -0.05) or (prev_ls >= 2 and (ls or 0) == 0) or \
                 (pd.notna(a5) and amt >= 1.3 * a5 and rt < 0.01) or (lv >= 0.95 * round_high and ups < 0.5):
                stage, div_day = "分歧", i
            elif div_day is not None and i - div_day <= 10 and new_high:
                stage = "二波"
            elif days_main > 5 and pd.notna(ma10) and lv > ma10 and hi5 and ab20 >= 0.6:
                stage = "主升"
            elif days_main <= 5:
                stage = "启动"
            out.append((d, l2, True, stage, days_main))
    res = pd.DataFrame(out, columns=["date", "l2", "is_main", "stage", "days_main"])
    # 同时最多 5 条：超出时保留强度高的
    res = res.merge(ind[["date", "l2", "strength"]], on=["date", "l2"], how="left")
    keep = res[res["is_main"]].sort_values(["date", "strength"], ascending=[True, False]).groupby("date").head(5)
    res["is_main"] = False
    res.loc[keep.index, "is_main"] = True
    res.loc[~res["is_main"], "stage"] = None
    return res


def main():
    fl = pd.read_parquet(CACHE / "stock_flags.parquet")
    mem = membership()
    ind = industry_panel(fl, mem)
    ml = main_lines(ind)
    ind = ind.merge(ml[["date", "l2", "is_main", "stage", "days_main"]], on=["date", "l2"], how="left")
    # 之后 10 个交易日相对全市场等权的超额
    mk = pd.read_parquet(CACHE / "market_daily.parquet")["ew_index"]
    ew10 = (mk.shift(-10) / mk - 1)
    ind = ind.sort_values(["l2", "date"])
    ind["fwd10"] = ind.groupby("l2")["level"].shift(-10) / ind["level"] - 1
    ind["ex10"] = ind["fwd10"] - ind["date"].map(ew10)
    ind.to_parquet(CACHE / "mainline_daily.parquet", index=False)
    print(ind[ind["is_main"].fillna(False)].groupby("stage").size(), flush=True)


if __name__ == "__main__":
    sys.exit(main())
