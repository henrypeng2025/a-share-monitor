"""顶部第五次设计：给“趋势转坏”分轻重，以及主线过热之后怎么卖（用户 2026-12-22 同意测）。

规则、假设和及格线写在 PRE_REGISTERED 里，跑之前写定并先提交，只跑一次。
输入：data/cache/（每天管线的历史数据，只读）、data/slow/（history/download_slow.py 取的慢指标）
输出：results/validation/top5.md、top5.json（只有统计结果，没有原始行情）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import top_mainline2 as M2  # noqa: E402
import top_tiers as TT  # noqa: E402
from mainline import membership  # noqa: E402
from states import CACHE, ROOT, read_index, read_margin  # noqa: E402

SLOW = ROOT / "data" / "slow"
RNG = np.random.default_rng(20261222)
N_SIM = 2000
H0, H1, MAIN0 = TT.H0, TT.H1, TT.MAIN0

# A 分轻重
W5, MIN5 = 1250, 500
HEAVY = 0.50
A_GAP, A_P, A_FIRST = 0.20, 0.05, 0.60
# B 怎么卖
MAX_HOLD = 60
GAP_DAYS = 20
B_GAIN, B_P = 0.010, 0.05 / 3
RULES = {"跌破10日线": ("ma", 10), "跌破20日线": ("ma", 20), "从最高回落8%": ("trail", 0.08)}

PRE_REGISTERED = """## 规则、假设和及格线（跑之前写定，2026-12-22）

这是顶部的第五次设计。前四次（事前预警 T1–T7、见顶确认、两档提示、主线过热加涨幅条件）都没达到事先定的标准。
试得越多，碰巧过关的可能越大，结论要打折看；这次就算过关，也要先记实盘账，不直接改判断。

跑之前已经知道的：第二档“趋势转坏”历史上每次报出的日子和之后的涨跌（results/validation/top_tiers.md），以及主线过热之后
20 天、60 天的整体涨跌。跑之前没看过的：这些日子的慢指标是高是低，各种卖法的结果。
只看过慢指标的行数和日期范围（results/probe/slow_*.md）；看过以后只改了一处：市盈率是月度的，补上月中怎么推算。

### 检验 A：给“趋势转坏”分轻重

想法：同样是破位，市场又贵、融资盘又重、大股东减持又多的时候，更可能真的跌下去；市场便宜的时候，更可能是假警报。
只分轻重，不取消提示。

**慢指标**，三项都用报出日的前一个交易日为止已经公布的数，各自算在近 1250 个交易日（约 5 年，至少 500 天）里的分位，越高越危险：
1. 股票比国债贵不贵：沪深 300 的盈利收益率（1 ÷ 滚动市盈率）减 10 年期国债收益率，方向反过来（越低越贵，分越高）；
   免费来源的市盈率只有每月末的数，月中按沪深 300 的涨跌从上一个月末推算；
2. 融资盘重不重：两市融资余额 ÷ 流通市值；
3. 大股东减持多不多：近 20 个交易日公告过减持的公司家数 ÷ 当天有交易的公司家数。

**轻重分** = 有数据的几项取平均，至少要有两项，不够两项的不分级、不进检验。
**分 ≥ 0.50 标“重”，低于 0.50 标“轻”**。0.50 是分位的正中间，不按结果挑；0.40、0.60 和单独每一项只列出来看，不判定。

**真假的口径**和以前一样：报出后 60 个交易日内，中证全指比报出日再跌 5% 以上算“真”，否则算“假警报”。60 天还没满的不算。

**及格线（四条都要满足）**
1. 2010 年至今，“重”的里面真的比例，比“轻”的高 20 个百分点以上；
2. 把轻重分整段随机错开，差距同样大或更大的不超过 5%；
3. 2010–2015 年、2016 年至今两段，都是“重”的真的比例更高；
4. 2010 年以来每轮 20% 以上的大跌，第一次报出时标“重”的不少于 60%（不能把真的大跌标成“轻”）。

### 检验 B：主线过热之后怎么卖

想法：不猜哪天见顶，只比较过热提示之后的几种卖法，哪种卖的时机有真本事。

**样本**：第一档“主线过热”（主线、热度 ≥ 0.90、比近 60 日低点高 20% 以上）。同一个行业 20 个交易日之内反复出现的只算一次，取第一天。
**动手时间**：提示和卖出信号都是收盘后才知道，所以一律按第二天收盘价算。
**三种等信号再卖的规则**（从提示第二天起算，最多拿 60 个交易日，到期按收盘价卖）：
- 跌破 10 日线：行业指数（成分股等权）收盘低于 10 日均线；
- 跌破 20 日线：收盘低于 20 日均线；
- 从最高回落 8%：收盘比提示第二天以来的最高收盘低 8% 以上。

**怎么算有真本事**：每段算这条规则卖出时的涨跌，减去“拿同样长时间、但随便挑一天卖”的平均涨跌（拿的天数按这条规则自己的天数分布来抽）。
这样比，拿得久、拿得短本身不占便宜，剩下的才是时机的功劳。
**及格线**：三条规则各自判定。2016 年至今平均每段多 1 个百分点以上，按季度整块重抽 2000 次、平均不大于 0 的不超过 1.67%
（一次比三条规则，所以把 5% 除以 3），而且 2010–2015 年也是正的。

**只描述、不判定**：当天全卖、固定拿 20 天、固定拿 60 天、三种规则全仓执行、以及“提示后先卖一半，剩下一半按规则卖”，
各自的平均、中位数、最差一成、从最高点吐回多少、拿了几天。卖出后的钱按 0 收益算，不计手续费。
另外用提示当天该行业近 20 日涨幅最大的 3 只个股走一遍同样的规则（个股加看“回落 15%”；跌停卖不出去，顺延到不跌停的那天）。
"""


# ------------------------------------------------------------------ A 分轻重

def pct5(s: pd.Series) -> pd.Series:
    return s.rolling(W5, min_periods=MIN5).rank(pct=True)


def slow_scores(idx: pd.Series, m: pd.DataFrame, mg: pd.DataFrame, pe: pd.DataFrame, hs300: pd.Series, bond: pd.DataFrame, sell: pd.DataFrame) -> pd.DataFrame:
    days = idx.index
    f = lambda d, c: d.dropna().drop_duplicates("date", keep="last").set_index("date")[c].sort_index()
    # 市盈率只有每月末的数（2005 年起）：月中按沪深 300 的涨跌推算，只用上一个月末的市盈率，不用以后的数
    pe_m = f(pe, "pe").reindex(hs300.index, method="ffill", limit=30)
    px_m = hs300.reindex(f(pe, "pe").index, method="ffill").reindex(hs300.index, method="ffill", limit=30)
    pe_d = (pe_m * hs300 / px_m).dropna()
    cheap = pct5(100 / pe_d - f(bond, "y10").reindex(pe_d.index, method="ffill", limit=10)).reindex(days, method="ffill", limit=10)
    lev = mg["bal"].reindex(days, method="ffill", limit=5) / m["float_mv"].reindex(days)
    s = sell.copy()
    s["d"] = pd.to_datetime(s["NOTICE_DATE"], errors="coerce").dt.normalize()
    s = s[(s["DIRECTION"].astype(str) == "减持") & s["d"].notna()][["d", "SECURITY_CODE"]].drop_duplicates()
    pos = days.searchsorted(s["d"])                              # 休市日公告的归到下一个交易日
    s = s[pos < len(days)].assign(i=pos[pos < len(days)])
    by = s.groupby("i")["SECURITY_CODE"].agg(set).to_dict()
    cnt = np.full(len(days), np.nan)
    first = min(by) if by else len(days)
    for i in range(first + 19, len(days)):
        u = set()
        for j in range(i - 19, i + 1):
            u |= by.get(j, set())
        cnt[i] = len(u)
    sel = pd.Series(cnt, index=days) / m["n"].reindex(days)
    x = pd.DataFrame({"贵不贵": 1 - cheap, "融资盘": pct5(lev), "减持": pct5(sel)})
    x["有几项"] = x[["贵不贵", "融资盘", "减持"]].notna().sum(axis=1)
    x["分"] = x[["贵不贵", "融资盘", "减持"]].mean(axis=1).where(x["有几项"] >= 2)
    return x.shift(1)                                            # 只用前一个交易日为止的数


def severity_gap(score: np.ndarray, real: np.ndarray, thr: float = HEAVY) -> tuple[float, int, int, float, float]:
    ok = ~np.isnan(score) & ~np.isnan(real)
    h, l = ok & (score >= thr), ok & (score < thr)
    if not h.any() or not l.any():
        return np.nan, int(h.sum()), int(l.sum()), np.nan, np.nan
    a, b = float(real[h].mean()), float(real[l].mean())
    return a - b, int(h.sum()), int(l.sum()), a, b


def shift_p(score: pd.Series, at: np.ndarray, real: np.ndarray, thr: float, obs: float) -> float:
    v = score.to_numpy()
    cnt = n = 0
    lo = 250
    for _ in range(N_SIM):
        k = int(RNG.integers(lo, len(v) - lo))
        g = severity_gap(np.roll(v, k)[at], real, thr)[0]
        if np.isnan(g):
            continue
        n += 1
        cnt += g >= obs
    return cnt / n if n else 1.0


def test_a(idx, sig, score_df, decl) -> dict:
    days = idx.index[sig & (idx.index >= H0)]
    at = idx.index.get_indexer(days)
    v = idx.to_numpy(dtype=float)
    real = np.array([np.nan if i + 60 >= len(v) else float(v[i + 1: i + 61].min() / v[i] - 1 <= -0.05) for i in at])
    r60 = np.array([np.nan if i + 60 >= len(v) else v[i + 60] / v[i] - 1 for i in at])
    lo60 = np.array([np.nan if i + 60 >= len(v) else v[i + 1: i + 61].min() / v[i] - 1 for i in at])
    # 错开只在有分的那一段里做，免得把没有分的早年转进来
    sc = score_df["分"]
    s0 = int(np.argmax(sc.notna().to_numpy()))
    sub = sc.iloc[s0:]
    keep = at >= s0
    s = sc.to_numpy()[at]
    out = {}
    for thr in (0.40, HEAVY, 0.60):
        g, nh, nl, a, b = severity_gap(s, real, thr)
        out[f"{thr:.2f}"] = {"gap": g, "n_heavy": nh, "n_light": nl, "real_heavy": a, "real_light": b,
                             "p": shift_p(sub, at[keep] - s0, real[keep], thr, g) if not np.isnan(g) else None}
    main = out[f"{HEAVY:.2f}"]
    halves = {}
    for lbl, lo, hi in (("2010–2015", H0, H1), ("2016 至今", MAIN0, idx.index.max())):
        k = (days >= lo) & (days <= hi)
        g, nh, nl, a, b = severity_gap(s[k], real[k])
        halves[lbl] = {"gap": g, "n_heavy": nh, "n_light": nl, "real_heavy": a, "real_light": b}
    single = {}
    for c in ("贵不贵", "融资盘", "减持"):
        g, nh, nl, a, b = severity_gap(score_df[c].to_numpy()[at], real)
        single[c] = {"gap": g, "n_heavy": nh, "n_light": nl, "real_heavy": a, "real_light": b}
    firsts = []
    for e in decl:
        sd = days[(days >= e["peak"]) & (days <= e["trough"])]
        x = float(sc[sd[0]]) if len(sd) else np.nan
        firsts.append({"peak": f"{e['peak']:%Y-%m-%d}", "trough": f"{e['trough']:%Y-%m-%d}", "depth": round(e["depth"], 3),
                       "alert": f"{sd[0]:%Y-%m-%d}" if len(sd) else None, "score": None if np.isnan(x) else round(x, 2),
                       "heavy": None if np.isnan(x) else bool(x >= HEAVY)})
    fh = [f["heavy"] for f in firsts if f["heavy"] is not None]
    first_rate = float(np.mean(fh)) if fh else np.nan
    conds = {"差距≥20点": bool(main["gap"] >= A_GAP), "随机检验≤5%": bool(main["p"] is not None and main["p"] <= A_P),
             "两段同向": bool(all(h["gap"] > 0 for h in halves.values())), "大跌首报≥60%标重": bool(first_rate >= A_FIRST)}
    lst = [{"date": f"{d:%Y-%m-%d}", **{c: None if np.isnan(score_df.at[d, c]) else round(float(score_df.at[d, c]), 2) for c in ("贵不贵", "融资盘", "减持", "分")},
            "real": None if np.isnan(real[i]) else bool(real[i]), "lo60": None if np.isnan(lo60[i]) else round(lo60[i], 3),
            "r60": None if np.isnan(r60[i]) else round(r60[i], 3)} for i, d in enumerate(days)]
    grp = {}
    for lbl, k in (("重", s >= HEAVY), ("轻", s < HEAVY)):
        k = k & ~np.isnan(real)
        grp[lbl] = {"n": int(k.sum()), "r60_mean": float(np.mean(r60[k])) if k.any() else None, "lo60_median": float(np.median(lo60[k])) if k.any() else None}
    return {"by_thr": out, "halves": halves, "single": single, "firsts": firsts, "first_heavy_rate": first_rate,
            "conds": conds, "pass": all(conds.values()), "alerts": lst, "groups": grp, "n_unscored": int(np.isnan(s).sum())}


# ------------------------------------------------------------------ B 怎么卖

def exit_day(level: np.ndarray, ma: np.ndarray | None, i0: int, kind: str, par: float, max_hold: int = MAX_HOLD, blocked: np.ndarray | None = None) -> int:
    """i0 = 提示第二天（按这天收盘动手）。返回从 i0 起拿了几个交易日（1..max_hold）。信号出现的第二天收盘卖。"""
    peak = level[i0]
    for i in range(i0, i0 + max_hold):
        peak = max(peak, level[i])
        hit = (level[i] < ma[i]) if kind == "ma" else (level[i] <= peak * (1 - par))
        if hit:
            j = i + 1
            while blocked is not None and j < i0 + max_hold and blocked[j]:
                j += 1
            return min(j - i0, max_hold)
    return max_hold


def episodes(ml: pd.DataFrame) -> pd.DataFrame:
    """同一行业 20 个交易日内反复出现的过热只算第一次。"""
    x = M2.with_rule(M2.add_cols(ml), M2.RALLY_MIN)
    parts = []
    for l2, g in x.groupby("l2"):
        a = np.where(g["alert"].to_numpy())[0]
        last = -10 ** 6
        for i in a:
            if i - last > GAP_DAYS:
                parts.append((l2, g["date"].iloc[i], i))
            last = i
    return pd.DataFrame(parts, columns=["l2", "date", "pos"]).sort_values(["date", "l2"]).reset_index(drop=True), x


def path_stats(lv: np.ndarray, i0: int, h: int, sold_now: float) -> tuple[float, float]:
    """卖掉 sold_now 之后剩下的拿 h 天：总收益、从最高点吐回的部分（都按提示第二天的总市值算）。"""
    seg = lv[i0: i0 + h + 1] / lv[i0] - 1
    w = 1 - sold_now
    return float(w * seg[-1]), float(w * (seg.max() - seg[-1]))


def block_p(x: np.ndarray, block: np.ndarray) -> float:
    ids = np.unique(block)
    sums = np.array([x[block == b].sum() for b in ids])
    ns = np.array([(block == b).sum() for b in ids])
    k = RNG.integers(len(ids), size=(N_SIM, len(ids)))
    means = sums[k].sum(axis=1) / ns[k].sum(axis=1)
    return float((means <= 0).mean())


def timing(H: np.ndarray, R: np.ndarray, rule_h: np.ndarray, block: np.ndarray) -> dict:
    """R[i, h] = 第 i 段拿 h 天的涨跌（h 从 0 到 60）。"""
    n = len(rule_h)
    got = R[np.arange(n), rule_h]
    p = np.bincount(rule_h, minlength=MAX_HOLD + 1) / n
    exp = R @ p
    ex = got - exp
    return {"n": n, "excess": float(ex.mean()), "p": block_p(ex, block), "avg_exit_ret": float(got.mean()), "random_exit_ret": float(exp.mean()), "avg_hold": float(rule_h.mean())}


def run_b(series: dict, eps: pd.DataFrame, rules: dict, lo, hi, blocked: dict | None = None) -> dict:
    """series[key] = (dates, level)；eps 有 key、date。"""
    R, H, B, L0 = [], {r: [] for r in rules}, [], []
    for e in eps.itertuples():
        if not (lo <= e.date <= hi):
            continue
        d, lv = series[e.key]
        i0 = int(np.searchsorted(d, np.datetime64(e.date))) + 1
        if i0 + MAX_HOLD >= len(lv) or np.isnan(lv[i0: i0 + MAX_HOLD + 1]).any() or i0 < 25:
            continue
        for r, (kind, par) in rules.items():
            ma = pd.Series(lv[: i0 + MAX_HOLD + 1]).rolling(int(par)).mean().to_numpy() if kind == "ma" else None
            H[r].append(exit_day(lv, ma, i0, kind, par, blocked=None if blocked is None else blocked[e.key]))
        R.append(lv[i0: i0 + MAX_HOLD + 1] / lv[i0] - 1)
        B.append(f"{e.date.year}Q{(e.date.month - 1) // 3 + 1}")
        L0.append((lv, i0))
    if not R:
        return {"n": 0}
    R, B = np.array(R), np.array(B)
    H = {r: np.array(v) for r, v in H.items()}
    out = {"n": len(R), "n_quarters": int(len(np.unique(B))), "timing": {r: timing(None, R, H[r], B) for r in rules}, "table": {}}
    plans = {"提示后全卖": (1.0, None), "固定拿20天": (0.0, 20), "固定拿60天": (0.0, 60)}
    for r in rules:
        plans[f"全仓等{r}"] = (0.0, r)
    for r in rules:
        plans[f"先卖一半，剩下等{r}"] = (0.5, r)
    for name, (sold, how) in plans.items():
        hs = np.full(len(R), 0 if how is None else how) if not isinstance(how, str) else H[how]
        st = np.array([path_stats(lv, i0, int(h), sold) for (lv, i0), h in zip(L0, hs)])
        out["table"][name] = {"mean": float(st[:, 0].mean()), "median": float(np.median(st[:, 0])), "p10": float(np.quantile(st[:, 0], 0.10)),
                              "giveback": float(st[:, 1].mean()), "hold": float(hs.mean())}
    return out


def leaders(eps: pd.DataFrame) -> tuple[dict, pd.DataFrame, dict]:
    fl = pd.read_parquet(CACHE / "stock_flags.parquet", columns=["code", "date", "adj", "r20", "dt", "in_universe"])
    al = fl[fl["date"].isin(eps["date"].unique()) & fl["in_universe"]].sort_values("date")
    al = pd.merge_asof(al, membership(), left_on="date", right_on="start_date", by="code", direction="backward")
    al = al.merge(eps[["l2", "date"]].drop_duplicates(), on=["l2", "date"])
    top = al.sort_values("r20", ascending=False).groupby(["l2", "date"]).head(3)
    keep = fl[fl["code"].isin(top["code"].unique())].sort_values(["code", "date"])
    ser, blk = {}, {}
    for c, g in keep.groupby("code"):
        ser[c] = (g["date"].to_numpy(), g["adj"].to_numpy(dtype=float))
        blk[c] = g["dt"].to_numpy(dtype=bool)
    return ser, top.rename(columns={"code": "key"})[["key", "date"]].reset_index(drop=True), blk


# ------------------------------------------------------------------ 主流程

def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else round(float(o), 4)
    return o


def main():
    m = pd.read_parquet(CACHE / "market_daily.parquet")
    idx = read_index("000985")
    idx = idx[idx.index.isin(m.index) & (idx.index >= "2009-01-01")]
    mm = m.reindex(idx.index)
    st = pd.read_parquet(CACHE / "states_daily.parquet")
    mb = st["market_bottom"].reindex(idx.index).fillna(False).astype(bool)
    sig = TT.tier2(idx, mm, mb)
    decl = TT.big_declines(idx[idx.index >= H0])
    slow = {k: pd.read_parquet(SLOW / f"{k}.parquet") for k in ("pe", "bond", "sell")}
    for k in ("pe", "bond"):
        slow[k]["date"] = pd.to_datetime(slow[k]["date"])
    sc = slow_scores(idx, mm, read_margin(), slow["pe"], read_index("000300"), slow["bond"], slow["sell"])
    A = test_a(idx, sig, sc, decl)

    ml = TT.mainline_heat()
    eps, x = episodes(ml)
    eps = eps.rename(columns={"l2": "key"})
    ser = {l2: (g["date"].to_numpy(), g["level"].to_numpy(dtype=float)) for l2, g in x.groupby("l2")}
    end = idx.index.max()
    B = {"2016 至今": run_b(ser, eps, RULES, MAIN0, end), "2010–2015": run_b(ser, eps, RULES, H0, H1)}
    judge = {}
    for r in RULES:
        a, b = B["2016 至今"]["timing"][r], B["2010–2015"]["timing"][r]
        judge[r] = {"多1点以上": bool(a["excess"] >= B_GAIN), "重抽检验": bool(a["p"] <= B_P), "2010–2015为正": bool(b["excess"] > 0)}
        judge[r]["pass"] = all(judge[r].values())
    ser_s, eps_s, blk = leaders(eps.rename(columns={"key": "l2"}))
    rules_s = {**RULES, "从最高回落15%": ("trail", 0.15)}
    S = {"2016 至今": run_b(ser_s, eps_s, rules_s, MAIN0, end, blk), "2010–2015": run_b(ser_s, eps_s, rules_s, H0, H1, blk)}

    rep = clean({"data_through": f"{end:%Y-%m-%d}", "A": A, "B": B, "B_judge": judge, "B_leaders": S})
    write(rep)


def write(rep: dict) -> None:
    pc = lambda v: "" if v is None else f"{v:.0%}"
    sp = lambda v: "" if v is None else f"{v:+.1%}"
    yn = lambda v: "✓" if v else "✗"
    A, B, J, S = rep["A"], rep["B"], rep["B_judge"], rep["B_leaders"]
    L = ["# 顶部第五次设计：趋势转坏分轻重、主线过热之后怎么卖", "", f"数据到 {rep['data_through']}。", "", PRE_REGISTERED, "## 结果 A：趋势转坏分轻重", "",
         f"**结论：{'过关' if A['pass'] else '不过关'}**（" + "；".join(f"{k} {yn(v)}" for k, v in A["conds"].items()) + "）", "",
         "| 口径 | “重”几次 | 其中真的 | “轻”几次 | 其中真的 | 差 | 随机检验 p |", "|---|---|---|---|---|---|---|"]
    def r(lbl, v, p=None):
        return f"| {lbl} | {v['n_heavy']} | {pc(v['real_heavy'])} | {v['n_light']} | {pc(v['real_light'])} | {'' if v['gap'] is None else format(v['gap'] * 100, '+.0f') + ' 点'} | {'' if p is None else format(p, '.3f')} |"
    L.append(r("**0.50（判定），2010 至今**", A["by_thr"]["0.50"], A["by_thr"]["0.50"]["p"]))
    for k, v in A["halves"].items():
        L.append(r(f"0.50，{k}", v))
    for t in ("0.40", "0.60"):
        L.append(r(f"{t}（只看）", A["by_thr"][t], A["by_thr"][t]["p"]))
    for k, v in A["single"].items():
        L.append(r(f"只用“{k}”（只看）", v))
    g = A["groups"]
    L += ["", f"报出之后 60 个交易日平均涨跌：重 {sp(g['重']['r60_mean'])}，轻 {sp(g['轻']['r60_mean'])}。数据不够、没有分级的 {A['n_unscored']} 次。", "",
          f"每轮大跌第一次报出时标“重”的比例：{pc(A['first_heavy_rate'])}", "", "| 高点 | 低点 | 跌幅 | 第一次报出 | 分 | 标 |", "|---|---|---|---|---|---|"]
    for f in A["firsts"]:
        L.append(f"| {f['peak']} | {f['trough']} | {pc(f['depth'])} | {f['alert'] or '没报'} | {'' if f['score'] is None else f['score']} | {'' if f['heavy'] is None else ('重' if f['heavy'] else '轻')} |")
    L += ["", "每次报出：", "", "| 日期 | 贵不贵 | 融资盘 | 减持 | 分 | 真假 | 之后 60 日内最低 | 之后 60 日涨跌 |", "|---|---|---|---|---|---|---|---|"]
    for a in A["alerts"]:
        L.append("| " + " | ".join([a["date"]] + ["" if a[c] is None else str(a[c]) for c in ("贵不贵", "融资盘", "减持", "分")]
                                    + ["" if a["real"] is None else ("真" if a["real"] else "假警报"), sp(a["lo60"]), sp(a["r60"])]) + " |")
    L += ["", "## 结果 B：主线过热之后怎么卖", "", "**结论：" + "；".join(f"{k} {'过关' if v['pass'] else '不过关'}" for k, v in J.items()) + "**", ""]
    def timing_tbl(X, judge=None):
        T = ["| 时段 | 规则 | 段数 | 卖出时平均涨跌 | 随便挑一天卖 | 时机多赚 | 重抽检验 p | 平均拿几天 |", "|---|---|---|---|---|---|---|---|"]
        for per in ("2016 至今", "2010–2015"):
            for k, v in X[per].get("timing", {}).items():
                T.append(f"| {per} | {k} | {v['n']} | {sp(v['avg_exit_ret'])} | {sp(v['random_exit_ret'])} | {sp(v['excess'])} | {v['p']:.3f} | {v['avg_hold']:.0f} |")
        return T
    def plan_tbl(X):
        T = ["| 时段 | 卖法 | 平均 | 中位数 | 最差一成 | 从最高点吐回（平均） | 平均拿几天 |", "|---|---|---|---|---|---|---|"]
        for per in ("2016 至今", "2010–2015"):
            for k, v in X[per].get("table", {}).items():
                T.append(f"| {per} | {k} | {sp(v['mean'])} | {sp(v['median'])} | {sp(v['p10'])} | {v['giveback']:.1%} | {v['hold']:.0f} |")
        return T
    L += timing_tbl(B) + ["", "各种卖法（只描述，不判定；按行业指数算）：", ""] + plan_tbl(B)
    L += ["", "### 换成龙头个股（只描述，不判定）", "", "提示当天该行业近 20 日涨幅最大的 3 只个股：", ""] + timing_tbl(S) + [""] + plan_tbl(S)
    out = ROOT / "results" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "top5.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "top5.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
