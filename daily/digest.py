"""把当天算好的各项状态整理成数据摘要（JSON）和报告草稿（Markdown），写到 results/daily/。

只含汇总数字和公开的行业、股票名称，不含任何个人信息。试运行阶段不发送给任何人。
规则以判定规则 v0.9 为准：底部看市场底；顶部提示两档（主线过热、趋势转坏）；其余只描述现状。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "validate"))
sys.path.insert(0, str(ROOT / "tools"))
import bottom_view as BV  # noqa: E402
from states import CACHE, etf_groups, policy_events, read_index, read_margin  # noqa: E402
from top_tiers import W1, market_heat, pct_rank  # noqa: E402
import shock_depth as SD  # noqa: E402
import ledger as LG  # noqa: E402

OUT = ROOT / "results" / "daily"
MODE_CN = {"close": "盘后", "intraday": "盘中", "weekly": "周报"}
DATED = re.compile(r"^\d{4}-\d{2}-\d{2}_")

# 历史战绩（2026-12-11 加上 2005–2009 年样本外检验，用户同意；判定规则 v0.16，结果见 results/validation/heldout_2005.md）
# 2026-12-12 复核：融资余额一项改用最近已公布的值后，2016 年以来多了 2024-08-02 一段（见 results/validation/recheck_bottom_20261212.md）
REC_BOTTOM = ("市场底的历史战绩：2005 年以来确认 42 次，60 个交易日后中证全指上涨的 32 次（76%）。"
              "分段看：2016 年以来 23 次，78%（平时 50%）；2010–2015 年 14 次，64%（平时 46%）；"
              "2005–2009 年 5 次全部上涨（平时 66%；那几年没有融资数据，确认条件更严）。后两段次数少，统计上没站稳。")
REC_TOP1 = ("主线过热的历史战绩（要比 60 日低点高 20% 以上）：2016 年以来每年约 60 段，提示后 20 个交易日内先跌 5% 的占 55%，"
            "同一天随机一个行业是 50%（2010–2015 年 40% 对 36%）；提示后 60 个交易日内出现比提示日低 5% 以上价格的占 75%"
            "（随机行业 65%）；提示后 20 天内中位数还会再涨约 4%。")
RALLY_MIN = 0.20          # 第一档·主线过热：比近 60 个交易日的最低收盘高 20% 以上（判定规则 v0.11）
INDICES = [("000001", "上证指数"), ("399001", "深证成指"), ("399006", "创业板指"), ("000016", "上证50"), ("000300", "沪深300"),
           ("000905", "中证500"), ("000852", "中证1000"), ("932000", "中证2000"), ("000688", "科创50"), ("000985", "中证全指")]
TX_SYM = {"399001": "sz399001", "399006": "sz399006"}     # 中证官网没有的深市指数：历史用腾讯日线补（第 3 步下载的）
REC_TOP2 = ("趋势转坏的历史战绩：2005 年以来 14 轮 20% 以上的大跌，提示都挂出过，跌满 10% 之前报出的 6 轮。"
            "2010 年以来报出时离高点的跌幅中位数约 9%；急跌时会晚：2005–2009 年有 3 轮跌了 14%–20% 才报，"
            "另一轮（2008 年 5–11 月）下跌时，1 月报出的提示一直挂着没解除。"
            "2010 年以来平均每年约 1.7 次假警报，假警报之后 60 个交易日平均又涨 5%。")
HEAT_FIX = "2026-12-26"      # 这天起融资买入额当天没公布时用最近的数（top_tiers.market_heat）；之前实盘的热度平均偏低 0.05
HEAT_NOTE = "12-28 起热度的算法补上了当天还没公布的融资买入额，12-25 及以前的摘要平均偏低约 0.05，和那几天比时要留意。"
REC_NOTE = "两档顶部提示都没达到事先定的过关标准，只作提示。"
REC_DEEPEN = ("“跌满 10% 并得到确认”这条规则检验没过关：已结束的 19 轮里，及时报出的 14 轮有 7 轮最终跌满 20%，"
              "没报出的 5 轮有 2 轮，分不出深浅。所以不作提示，上面三项只是事实。")
REC_SHOCK = ("冲击之后没有稳定规律：2010 年以来 59 段冲击，之后 20 个交易日先跌 5% 的 23 段、先涨 5% 的 22 段、都没碰到的 14 段；"
             "发生在早段还是晚段、三天内有没有收复一半，都分不出之后的涨跌（两条检验都没过关）。"
             "有一条事实：冲击日之后 20 个交易日内，收盘再低于冲击日收盘的占 81%。")


def pct(x, d=1, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:+.{d}%}" if sign else f"{x:.{d}%}"


def num(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{d}f}"


def f(x):
    try:
        x = float(x)
        return None if np.isnan(x) else round(x, 4)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- 顶部提示


def tier2_state(idx: pd.Series, m: pd.DataFrame, mb: pd.Series) -> dict:
    ma60 = idx.rolling(60).mean()
    below3 = (idx < ma60).rolling(3).sum() == 3
    dd120 = idx / idx.rolling(120, min_periods=60).max() - 1
    cond = below3 & (dd120 <= -0.05) & (m["above20"] < 0.40)
    above5 = (idx > ma60).rolling(5).sum() == 5
    armed, active, last_sig, last_reset, reset_why, reset_i = True, False, None, None, None, None
    hist_active = []
    for i, d in enumerate(idx.index):
        if not armed and (above5.iloc[i] or bool(mb.iloc[i])):
            armed, active, last_reset, reset_i = True, False, d, i
            reset_why = "市场底确认" if bool(mb.iloc[i]) else "连续 5 天站回 60 日线"
        if armed and cond.iloc[i]:
            armed, active, last_sig = False, True, d
        hist_active.append(active)
    d = idx.index[-1]
    return {"active": active, "_hist": hist_active, "last_signal": f"{last_sig:%Y-%m-%d}" if last_sig is not None else None,
            "dd_at_signal": f(dd120[last_sig]) if last_sig is not None else None,
            "new_today": bool(active and last_sig == d),
            "last_reset": f"{last_reset:%Y-%m-%d}" if last_reset is not None else None,
            "last_reset_why": reset_why, "reset_days_ago": int(len(idx) - 1 - reset_i) if reset_i is not None else None,
            "dd120_now": f(dd120.iloc[-1]), "below_ma60_days": int((idx < ma60)[::-1].cumprod().sum()),
            "above_ma60_days": int((idx > ma60)[::-1].cumprod().sum()), "index_to_ma60": f(ma60.iloc[-1] / idx.iloc[-1] - 1),
            "above20_now": f(m["above20"].iloc[-1])}


def mainline_now(day: pd.Timestamp) -> pd.DataFrame:
    ml = pd.read_parquet(CACHE / "mainline_daily.parquet")
    ml = ml.sort_values(["l2", "date"]).reset_index(drop=True)
    g = ml.groupby("l2")
    ml["zt5"] = g["zt_or_hi"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    ml["dev60"] = ml["level"] / g["level"].transform(lambda s: s.rolling(60, min_periods=40).mean()) - 1
    parts = [g[c].transform(lambda s: pct_rank(s, W1)) for c in ("amt_share5", "r20", "zt5", "above20", "dev60")]
    ml["heat"] = pd.concat(parts, axis=1).mean(axis=1, skipna=True)
    ml["rally60"] = ml["level"] / g["level"].transform(lambda s: s.rolling(60, min_periods=40).min()) - 1
    last = ml["date"].max()
    cur = ml[ml["date"] == min(last, day)].copy()
    return cur.sort_values("strength", ascending=False)


def week_base(dates: pd.DatetimeIndex, d: pd.Timestamp) -> pd.Timestamp | None:
    """本周以来的起点：本周一之前的最后一个交易日。"""
    mon = d - pd.Timedelta(days=d.weekday())
    prev = dates[dates < mon]
    return prev.max() if len(prev) else None


def index_series(code: str) -> pd.Series:
    """中证官网的日线 + 每天追加的数；深市指数历史不够时用腾讯日线（缓存 misc_index_tx）补上，有重叠时以前者为准。"""
    s = read_index(code)
    if len(s) >= 260 or code not in TX_SYM:
        return s
    p = CACHE / "misc_index_tx.parquet"
    if not p.exists():
        return s
    x = pd.read_parquet(p)
    x = x[x["index"].astype(str) == TX_SYM[code]]
    if not len(x):
        return s
    dc = "date" if "date" in x.columns else next(c for c in x.columns if "日期" in str(c))
    cc = "close" if "close" in x.columns else next(c for c in x.columns if "收盘" in str(c))
    t = pd.Series(pd.to_numeric(x[cc], errors="coerce").values,
                  index=pd.to_datetime(x[dc].astype(str).str.slice(0, 10), format="mixed", errors="coerce"))
    t = t[~t.index.duplicated()].dropna()
    return s.combine_first(t).sort_index()


def indices_table(d: pd.Timestamp) -> list[dict]:
    rows = []
    for code, name in INDICES:
        s = index_series(code)
        s = s[s.index <= d]
        if len(s) < 2:
            continue
        last = s.index[-1]
        wb = week_base(s.index, d)
        rows.append({"code": code, "name": name, "date": f"{last:%Y-%m-%d}", "close": f(s.iloc[-1]),
                     "r1": f(s.iloc[-1] / s.iloc[-2] - 1), "r5": f(s.iloc[-1] / s.iloc[-6] - 1) if len(s) > 5 else None,
                     "r20": f(s.iloc[-1] / s.iloc[-21] - 1) if len(s) > 20 else None,
                     "wtd": f(s.iloc[-1] / s[wb] - 1) if wb is not None else None,
                     "vs_ma60": f(s.iloc[-1] / s.tail(60).mean() - 1) if len(s) >= 60 else None,
                     "vs_ma250": f(s.iloc[-1] / s.tail(250).mean() - 1) if len(s) >= 250 else None})
    return rows


def industries_week(d: pd.Timestamp, l2n: dict) -> dict:
    """本周以来各申万二级行业的涨跌（成分股等权），涨得最多、跌得最多各 10 个。"""
    ml = pd.read_parquet(CACHE / "mainline_daily.parquet", columns=["date", "l2", "level"])
    dates = pd.DatetimeIndex(sorted(ml["date"].unique()))
    dates = dates[dates <= d]
    if not len(dates):
        return {}
    last = dates.max()
    wb = week_base(dates, last)
    if wb is None:
        return {}
    a = ml[ml["date"] == last].set_index("l2")["level"]
    b = ml[ml["date"] == wb].set_index("l2")["level"]
    r = (a / b - 1).dropna().sort_values()
    item = lambda k, v: {"name": l2n.get(k, k), "ret": f(v)}
    return {"since": f"{wb:%Y-%m-%d}", "through": f"{last:%Y-%m-%d}", "n": int(len(r)),
            "top": [item(k, v) for k, v in r[::-1].head(10).items()],
            "bottom": [item(k, v) for k, v in r.head(10).items()]}


def names_l2() -> dict:
    p = ROOT / "data" / "manual" / "sw_l2_names.csv"
    if not p.exists():
        return {}
    x = pd.read_csv(p, dtype=str)
    return dict(zip(x["l2"], x["name"]))


def stock_names() -> dict:
    p = CACHE / "names.parquet"
    if not p.exists():
        return {}
    x = pd.read_parquet(p)
    return dict(zip(x["code"].astype(str), x["name"].astype(str)))


def flows(day: pd.Timestamp, l2n: dict) -> dict:
    """今天资金往哪些行业走：成交占比比前 5 日平均高出最多的 5 个；今天涨得最多、跌得最多的各 5 个（申万二级）。"""
    ml = pd.read_parquet(CACHE / "mainline_daily.parquet", columns=["date", "l2", "ret", "amt_share"])
    ml = ml.sort_values(["l2", "date"])
    ml["prev5"] = ml.groupby("l2")["amt_share"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    d = ml["date"].max() if ml["date"].max() <= day else day
    t = ml[ml["date"] == d].copy()
    t["d_share"] = t["amt_share"] - t["prev5"]
    nm = lambda r: l2n.get(r.l2, r.l2)
    return {"amount_share_up": [{"name": nm(r), "share": f(r.amt_share), "vs_prev5": f(r.d_share)} for r in t.nlargest(5, "d_share").itertuples()],
            "top_ret": [{"name": nm(r), "ret": f(r.ret)} for r in t.nlargest(5, "ret").itertuples()],
            "bottom_ret": [{"name": nm(r), "ret": f(r.ret)} for r in t.nsmallest(5, "ret").itertuples()]}


def decline_block(idx: pd.Series, mm: pd.DataFrame, bal: pd.Series, mb: pd.Series, shock: pd.Series) -> dict:
    """这一轮下跌的位置和历史对照表（判定规则第 11 节）。表是事实，每天用最新数据重算。"""
    ix = idx[idx.index >= SD.H0]
    off = len(idx) - len(ix)
    v = ix.values
    rs = SD.rounds(ix)
    fin = [r for r in rs if r["finished"]]
    table = []
    for x in (10, 15, 20, 25, 30):
        g = [r for r in fin if r[f"d{x}"] is not None]
        if not g:
            continue
        depth = np.array([r["depth"] for r in g])
        more = np.array([v[r["t"]] / v[r[f"d{x}"]] - 1 for r in g])
        days = np.array([r["t"] - r[f"d{x}"] for r in g])
        table.append({"fallen": x, "rounds": len(g), "final_median": f(np.median(depth)), "final_shallowest": f(depth.max()),
                      "final_deepest": f(depth.min()), "more_median": f(np.median(more)), "days_to_low_median": f(np.median(days)),
                      "to20": int((depth <= -0.20).sum()), "to30": int((depth <= -0.30).sum())})
    out = {"active": False, "table": table, "rounds_finished": len(fin), "record": REC_DEEPEN}
    cur = rs[-1] if rs and not rs[-1]["finished"] else None
    if cur is None:
        last_e = rs[-1]["e"] if rs else 0
        out["from_recent_high"] = f(v[-1] / v[last_e:].max() - 1)          # 上一轮结束以来的高点算起
        return out
    p, t = cur["p"], cur["t"]
    reached = {str(x): f"{ix.index[cur[f'd{x}']]:%Y-%m-%d}" for x in (10, 15, 20, 25, 30) if cur[f"d{x}"] is not None}
    parts = SD.deepen_parts(idx, mm["above250"], bal, shock)
    ma60 = idx.rolling(60).mean()
    anyc = parts.any(axis=1)
    sig = None
    vv = idx.values
    for j in range(p + off + 1, len(vv)):
        if vv[j] / vv[p + off] - 1 <= -0.10 and vv[j] < ma60.iloc[j] and not bool(mb.iloc[j]) and bool(anyc.iloc[j]):
            sig = j
            break
    out.update({"active": True, "peak_date": f"{ix.index[p]:%Y-%m-%d}", "peak": f(v[p]), "now": f(v[-1] / v[p] - 1),
                "deepest": f(cur["depth"]), "deepest_date": f"{ix.index[t]:%Y-%m-%d}", "days_since_peak": int(len(v) - 1 - p),
                "days_since_deepest": int(len(v) - 1 - t), "rebound_from_low": f(v[-1] / v[t] - 1), "reached": reached,
                "level": max((int(k) for k in reached), default=None),
                "confirm_today": {"内部走坏": bool(parts["a"].iloc[-1]), "去杠杆": bool(parts["b"].iloc[-1]), "急跌": bool(parts["c"].iloc[-1])},
                "rule_first_met": None if sig is None else f"{idx.index[sig]:%Y-%m-%d}",
                "rule_first_met_depth": None if sig is None else f(vv[sig] / vv[p + off] - 1)})
    return out


def shock_block(idx: pd.Series, mm: pd.DataFrame, st: pd.DataFrame, shock: pd.Series, t2_active_at, ev: pd.DataFrame) -> dict:
    """冲击评估（判定规则第 11 节）：今天是不是冲击日；最近一段冲击之后 10 个交易日的跟踪。只列事实。"""
    v = idx.values
    n = len(v)
    ret = idx.pct_change()
    r3 = idx / idx.shift(3) - 1
    ep = SD.episodes(shock)
    hist = {}
    p = ROOT / "results" / "validation" / "shock_depth.json"
    if p.exists():
        try:
            hist = json.loads(p.read_text(encoding="utf-8")).get("history", {})
        except Exception:  # noqa: BLE001
            hist = {}
    today = {"is_shock_day": bool(shock.iloc[-1]),
             "why": [k for k, ok in (("单日跌 3% 以上", ret.iloc[-1] <= -0.03), ("跌停 200 家以上", mm["D"].iloc[-1] >= 200),
                                     ("3 个交易日累计跌 6% 以上", r3.iloc[-1] <= -0.06)) if bool(ok)]}
    out = {"today": today, "active": False, "record": REC_SHOCK, "history": hist}
    pos = np.flatnonzero(ep.to_numpy())
    if not len(pos):
        return out
    i0 = int(pos[-1])
    since = n - 1 - i0
    out["last_episode"] = f"{idx.index[i0]:%Y-%m-%d}"
    out["days_since"] = int(since)
    if since > 10:
        return out
    c1 = v[i0]
    ref = max(v[i0 - 1], v[i0 - 3])
    half = c1 + 0.5 * (ref - c1)
    after = v[i0 + 1:]
    first3 = after[:3]
    if len(first3) and first3.max() >= half and ref > c1:
        rec = "是"
    elif len(first3) < 3:
        rec = "还没到 3 个交易日"
    else:
        rec = "否"
    broke = bool(len(after) and after.min() < c1)
    again = bool(shock.iloc[i0 + 1:].any())
    d_now = f(mm["D"].iloc[-1])
    if broke or again:
        status = "扩散"
    elif rec == "是" and (d_now or 0) < 50:
        status = "已消化"
    else:
        status = "消化中"
    a5 = mm["amount"].iloc[max(0, i0 - 5): i0].mean()
    dd250 = (idx / idx.rolling(250, min_periods=60).max() - 1).iloc[i0 - 1]
    pol = []
    if len(ev):
        e = ev[(ev["date"] >= idx.index[i0]) & (ev["date"] <= idx.index[-1])]
        pol = [{"date": f"{r.date:%Y-%m-%d}", "event": str(r.event), "score": int(r.score)} for r in e.itertuples()]
    g = lambda c: f(mm[c].iloc[i0]) if c in mm.columns else None
    out.update({"active": True, "day_n": int(since), "status": status,
                "first_day": {"date": f"{idx.index[i0]:%Y-%m-%d}", "index_ret": f(ret.iloc[i0]), "index_r3": f(r3.iloc[i0]),
                              "limit_down": g("D"), "limit_down_2days": g("D2"), "down_share": g("down_share"), "down9": g("down9"),
                              "amount_vs_prev5": f(mm["amount"].iloc[i0] / a5 - 1) if a5 else None,
                              "shock_drop": f(c1 / ref - 1), "close": f(c1)},
                "context": {"stage": "早段" if dd250 > -0.15 else "晚段", "from_250d_high_before": f(dd250),
                            "trend_break_active_before": bool(t2_active_at(i0 - 1)),
                            "market_state_before": str(st["market_state"].iloc[i0 - 1])},
                "tracking": {"recovered_half_within_3d": rec, "half_level": f(half), "closed_below_shock_close": broke,
                             "another_shock_day": again, "now_vs_shock_close": f(v[-1] / c1 - 1),
                             "limit_down_path": [{"date": f"{idx.index[k]:%m-%d}", "n": f(mm["D"].iloc[k])} for k in range(i0, n)],
                             "etf_support_since": bool(st["prop_large"].iloc[i0:].fillna(False).any() or st["prop_small"].iloc[i0:].fillna(False).any()),
                             "policy_events_since": pol},
                "history_same_stage": hist.get("早段" if dd250 > -0.15 else "晚段")})
    return out


def intraday_log(rep: dict, day: pd.Timestamp) -> dict:
    """盘中：把这一时刻的累计成交额等记到 results/daily/intraday_log.csv，并和前一个交易日同一时刻（相差 20 分钟以内）比。
    盘中的成交额是到行情时间为止的累计，不能和前一天全天的比。"""
    p = OUT / "intraday_log.csv"
    cols = ["date", "quote_time", "amount_yi", "limit_up", "limit_down", "above20", "index_r1"]
    log = pd.read_csv(p, dtype={"date": str, "quote_time": str}) if p.exists() else pd.DataFrame(columns=cols)
    qt = str(rep["status"].get("quote_time", ""))[-5:]
    row = {"date": f"{day:%Y-%m-%d}", "quote_time": qt, "amount_yi": rep["breadth"]["amount_yi"],
           "limit_up": rep["short"]["limit_up"], "limit_down": rep["short"]["limit_down"],
           "above20": rep["breadth"]["above20"], "index_r1": rep["breadth"]["index_r1"]}
    prev = log[log["date"] < row["date"]].sort_values("date").tail(1)
    out = {"quote_time": qt, "amount_yi": row["amount_yi"], "prev_date": None, "prev_quote_time": None,
           "amount_vs_prev_same_time": None}
    if len(prev):
        r = prev.iloc[0]
        out["prev_date"], out["prev_quote_time"] = r["date"], r["quote_time"]
        try:
            a = pd.Timestamp(f"2000-01-01 {qt}"); b = pd.Timestamp(f"2000-01-01 {r['quote_time']}")
            if abs((a - b).total_seconds()) <= 20 * 60 and float(r["amount_yi"]) > 0 and row["amount_yi"]:
                out["amount_vs_prev_same_time"] = round(row["amount_yi"] / float(r["amount_yi"]) - 1, 4)
        except Exception:  # noqa: BLE001
            pass
    log = pd.concat([log[log["date"] != row["date"]], pd.DataFrame([row])], ignore_index=True).sort_values("date").tail(60)
    log[cols].to_csv(p, index=False)
    return out


def review_prev(rep: dict, st: pd.DataFrame, day: pd.Timestamp) -> dict | None:
    """次日复核：两融、上交所 ETF 份额第二天才公布，上一交易日的判断当时用的是更早的数。
    用现在的数据重算上一交易日的底部阶段和托底标记，和当时摘要写的比。只读，不改任何判定。"""
    prev = sorted(p for p in OUT.glob("*_close.json") if DATED.match(p.name) and p.name[:10] < f"{day:%Y-%m-%d}")
    if not prev:
        return None
    q = json.loads(prev[-1].read_text(encoding="utf-8"))
    pd_ = pd.Timestamp(q["data_through"])
    if pd_ not in st.index:
        return None
    qd = q.get("data") or {}
    upto = st.loc[:pd_]
    now_sup = {"large": bool(upto["prop_large"].tail(5).fillna(False).any()),
               "small": bool(upto["prop_small"].tail(5).fillna(False).any())}
    then_sup = {"large": bool(q["funds"].get("support_large_recent")), "small": bool(q["funds"].get("support_small_recent"))}
    return {"prev_date": q["data_through"], "stage_then": q["bottom"].get("stage_today") or q["bottom"]["stage"], "stage_now": str(st.loc[pd_, "bottom_stage"]),
            "margin_then": qd.get("margin"), "margin_now": rep["data"].get("margin"),
            "etf_then": qd.get("etf_sse"), "etf_now": rep["data"].get("etf_sse"),
            "support_then": then_sup, "support_now": now_sup}


def vs_prev(rep: dict, day: pd.Timestamp) -> dict | None:
    """和上一个交易日的盘后摘要比。"""
    prev = sorted(p for p in OUT.glob("*_close.json") if DATED.match(p.name) and p.name[:10] < f"{day:%Y-%m-%d}")
    if not prev:
        return None
    q = json.loads(prev[-1].read_text(encoding="utf-8"))
    def dlt(a, b):
        return None if a is None or b is None else round(a - b, 4)
    a, b = rep["breadth"], q["breadth"]
    sa, sb = rep["short"], q["short"]
    ma = {x["name"] for x in rep["mainlines"]["current"]}
    mb = {x["name"] for x in q["mainlines"]["current"]}
    return {"prev_date": q["date"], "money_effect": [b["money_effect"], a["money_effect"]],
            "above20": dlt(a["above20"], b["above20"]), "median_r20": dlt(a["median_r20"], b["median_r20"]),
            "limit_up": dlt(sa["limit_up"], sb["limit_up"]), "limit_down": dlt(sa["limit_down"], sb["limit_down"]),
            "broken_rate": dlt(sa["broken_rate"], sb["broken_rate"]), "max_streak": dlt(sa["max_streak"], sb["max_streak"]),
            "amount_yi": None if rep["mode"] == "intraday" else dlt(a["amount_yi"], b["amount_yi"]), "market_heat": dlt(rep["top"]["market_heat"], q["top"]["market_heat"]),
            "mainlines_new": sorted(ma - mb), "mainlines_gone": sorted(mb - ma),
            "bottom_stage": [BV.short(q), rep["bottom"]["stage"]],
            "trend_break": [q["top"]["tier2_trend_break"]["active"], rep["top"]["tier2_trend_break"]["active"]]}


# ---------------------------------------------------------------- 风险警报


def series_from(name: str, date_col: str, val_col: str) -> pd.Series:
    p = CACHE / f"misc_{name}.parquet"
    if not p.exists():
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    x = pd.read_parquet(p)
    if date_col not in x.columns or val_col not in x.columns:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    s = pd.Series(pd.to_numeric(x[val_col], errors="coerce").values,
                  index=pd.to_datetime(x[date_col].astype(str).str.slice(0, 10), format="mixed", errors="coerce"))
    return s[s.index.notna()].sort_index().groupby(level=0).last().dropna()


def policy_gap(idx: pd.Series, repo: pd.DataFrame) -> pd.Series:
    """资金利率减政策利率（bp）。2026-11-02 起政策利率换成隔夜逆回购（1.25%），对应 DR001；之前是 7 天期逆回购，对应 DR007。
    DR 用中国货币网的银银间回购定盘利率（FDR001、FDR007）代替。政策利率表在 data/manual/policy_rate.csv。"""
    p = ROOT / "data" / "manual" / "policy_rate.csv"
    out = pd.Series(np.nan, index=idx.index)
    if not p.exists() or not len(repo):
        return out
    pr = pd.read_csv(p)
    pr["date"] = pd.to_datetime(pr["date"])
    app = pr.set_index("date").sort_index().reindex(idx.index, method="ffill")
    dc = next((c for c in repo.columns if "日期" in c or "date" in c.lower()), None)
    if dc is None:
        return out
    dd = pd.to_datetime(repo[dc].astype(str).str.slice(0, 10), format="mixed", errors="coerce")
    for col in ("FDR001", "FDR007"):
        if col in repo.columns:
            v = pd.Series(pd.to_numeric(repo[col], errors="coerce").values, index=dd)
            v = v[v.index.notna()].groupby(level=0).last().reindex(idx.index, method="ffill", limit=3)
            use = app["dr_series"] == col
            out[use] = (v[use] - app.loc[use, "rate"]) * 100
    return out


def risk_alerts(idx: pd.Series, m: pd.DataFrame, mg: pd.DataFrame, status: dict | None = None) -> dict:
    D, d9 = m["D"], m["down9"]
    cnh = series_from("cnh_sina", "date", "close").reindex(idx.index, method="ffill", limit=3)
    cnh5 = cnh / cnh.shift(5) - 1
    repo = pd.read_parquet(CACHE / "misc_repo_fixing.parquet") if (CACHE / "misc_repo_fixing.parquet").exists() else pd.DataFrame()
    spread = pd.Series(np.nan, index=idx.index)
    if len(repo):
        dc = next((c for c in repo.columns if "日期" in c or "date" in c.lower()), None)
        fr = next((c for c in repo.columns if c.upper().startswith("FR007")), None)
        fdr = next((c for c in repo.columns if c.upper().startswith("FDR007")), None)
        if dc and fr and fdr:
            dd = pd.to_datetime(repo[dc].astype(str).str.slice(0, 10), format="mixed", errors="coerce")
            sp = pd.Series((pd.to_numeric(repo[fr], errors="coerce") - pd.to_numeric(repo[fdr], errors="coerce")).values * 100, index=dd)
            spread = sp[sp.index.notna()].groupby(level=0).last().reindex(idx.index, method="ffill", limit=3)
    gap5 = policy_gap(idx, repo).rolling(5, min_periods=3).mean()
    usl = ((status or {}).get("us_level") or {})
    us_hot = pd.Series(False, index=idx.index)
    if usl.get("rule_level") in ("L4", "L5"):
        us_hot.iloc[-1] = True
    i2000, i300 = read_index("932000").reindex(idx.index), read_index("000300").reindex(idx.index)
    small_name = "中证 2000"
    if pd.isna(i2000.iloc[-1]):                      # 中证 2000 当天还没公布时，用中证 1000 代替
        i2000, small_name = read_index("000852").reindex(idx.index), "中证 1000（中证 2000 当天未更新）"
    ex5 = (i2000 / i2000.shift(5)) - (i300 / i300.shift(5))
    bal = mg["bal"].reindex(idx.index, method="ffill", limit=3) if len(mg) else pd.Series(np.nan, index=idx.index)
    bal5 = bal / bal.shift(5) - 1
    stampede = {"跌停超过 1000 家": D > 1000, "5 日内单日跌超 9% 的家数峰值超过 1500": d9.rolling(5).max() > 1500,
                "离岸人民币 5 日贬值超过 2%": cnh5 > 0.02, "FR007 减 FDR007 连续 3 日高于 80bp": (spread > 80).rolling(3).sum() == 3}
    alert = {"跌停超过 300 家": D > 300, f"{small_name}相对沪深 300 近 5 日超额低于 −5%": ex5 < -0.05,
             "融资余额 5 日降幅超过 4%": bal5 < -0.04, "离岸人民币 5 日贬值超过 1%": cnh5 > 0.01,
             "资金利率比政策利率高出 40bp 以上（5 日均值）": gap5 > 40, "美股系统规则等级达到 L4": us_hot}
    s_any = pd.concat(stampede, axis=1).fillna(False).any(axis=1)
    a_any = pd.concat(alert, axis=1).fillna(False).any(axis=1)
    raw = np.where(s_any, 2, np.where(a_any, 1, 0))
    lvl, calm, out = 0, 0, []
    for v in raw[-120:]:
        if v >= lvl:
            lvl, calm = v, 0
        else:
            calm += 1
            if calm >= 5:
                lvl, calm = v, 0
        out.append(lvl)
    names = {0: "正常", 1: "警惕", 2: "踩踏"}
    hit = [k for k, v in {**stampede, **alert}.items() if bool(v.fillna(False).iloc[-1])]
    return {"level": names[out[-1]], "triggered_today": hit,
            "values": {"跌停家数": f(D.iloc[-1]), "单日跌超9%家数": f(d9.iloc[-1]), "离岸人民币5日变化": f(cnh5.iloc[-1]),
                       "FR007减FDR007_bp": f(spread.iloc[-1]), "小盘相对沪深300_5日": f(ex5.iloc[-1]), "小盘指数": small_name,
                       "融资余额5日变化": f(bal5.iloc[-1]), "资金利率减政策利率_5日均_bp": f(gap5.iloc[-1]),
                       "美股规则等级": f"{usl.get('rule_level') or '未取到'}（美东 {usl.get('asof') or '—'}）"},
            "not_connected": [] if usl.get("rule_level") else ["美股系统的风险等级（这次没取到）"]}


# ---------------------------------------------------------------- 主体


def build(day: pd.Timestamp, mode: str, status: dict) -> dict:
    st = pd.read_parquet(CACHE / "states_daily.parquet")
    m = pd.read_parquet(CACHE / "market_daily.parquet")
    idx = read_index("000985")
    idx = idx[idx.index.isin(m.index) & (idx.index <= day)]
    mm = m.reindex(idx.index)
    st = st.reindex(idx.index)
    d = idx.index[-1]
    mg = read_margin()
    rep: dict = {"date": f"{day:%Y-%m-%d}", "mode": mode, "data_through": f"{d:%Y-%m-%d}", "status": status}

    # 底部
    pb = st["policy_bottom"].fillna(False)
    last_pb = pb[pb].index.max() if pb.any() else None
    mbs = st["market_bottom"].fillna(False)
    first_mb = mbs & ~mbs.shift(1, fill_value=False)
    last_mb = first_mb[first_mb].index.max() if first_mb.any() else None
    recent = first_mb.tail(BV.HOLD)                 # 近 20 个交易日的确认日（2026-12-26 用户选 A，写法见 tools/bottom_view.py）
    confirm_days = [f"{x:%Y-%m-%d}" for x in recent[recent].index]
    stage_today = str(st["bottom_stage"].iloc[-1])
    stage = BV.CONFIRMED if confirm_days else stage_today
    # 市场底确认 C 的三项（判定规则第 5 节），今天各自成立没有
    ma60 = idx.rolling(60).mean()
    amt = mm["amount"]
    a20 = mm["above20"]
    c1 = bool((idx.iloc[-1] > ma60.iloc[-1]) and (amt.tail(5).mean() > amt.tail(20).mean() * 1.2))
    c2 = bool((a20.iloc[-1] > 0.60) and (a20.tail(20).min() < 0.15))
    bal = mg["bal"].reindex(idx.index, method="ffill", limit=3) if len(mg) else pd.Series(np.nan, index=idx.index)
    c4 = bool((bal.iloc[-1] > bal.iloc[-11]) and (bal.iloc[-11] < bal.iloc[-31])) if bal.notna().tail(31).all() else False
    confirm_items = {"中证全指站回 60 日线且 5 日均成交额高于 20 日均成交额 20%": c1,
                     "站上 20 日线的个股 20 个交易日内从 15% 以下升到 60% 以上": c2,
                     "融资余额近 10 个交易日增加、此前 20 个交易日减少": c4}
    n = len(idx)
    pz = np.flatnonzero(st["P"].fillna(False).to_numpy())
    pbz = np.flatnonzero(pb.to_numpy())
    pre = st["policy_pre_low"].iloc[-1]
    gaps = {"index_to_ma60": f(ma60.iloc[-1] / idx.iloc[-1] - 1),
            "amount_5_over_20": f(amt.tail(5).mean() / amt.tail(20).mean()),
            "above20_now": f(a20.iloc[-1]), "above20_min20": f(a20.tail(20).min()),
            "margin_chg10": f(bal.iloc[-1] / bal.iloc[-11] - 1) if bal.notna().tail(11).all() else None,
            "margin_chg_prior20": f(bal.iloc[-11] / bal.iloc[-31] - 1) if bal.notna().tail(31).all() else None,
            "panic_last": f"{idx.index[pz[-1]]:%Y-%m-%d}" if len(pz) else None,
            "panic_window_left": int(pz[-1] + 59 - (n - 1)) if len(pz) and pz[-1] + 59 >= n - 1 else 0,
            "policy_stage_left": int(pbz[-1] + 59 - (n - 1)) if len(pbz) and pbz[-1] + 59 >= n - 1 else 0,
            "vs_policy_pre_low": f(idx.iloc[-1] / pre - 1) if pd.notna(pre) else None}
    ev = policy_events()
    recent_ev = []
    if len(ev):
        e = ev[(ev["date"] > d - pd.Timedelta(days=90)) & (ev["date"] <= d)].sort_values("date")
        recent_ev = [{"date": f"{r.date:%Y-%m-%d}", "event": str(r.event), "score": int(r.score)} for r in e.itertuples()]
    since = None
    if confirm_days:
        k = idx.index.get_loc(last_mb)
        since = {"date": confirm_days[-1], "days": n - 1 - k, "ret": f(idx.iloc[-1] / idx.iloc[k] - 1)}
    rep["bottom"] = {"stage": stage, "stage_text": BV.text(stage, confirm_days), "stage_today": stage_today,
                     "confirm_days": confirm_days, "since_confirm": since, "drawdown_52w": f(st["drawdown"].iloc[-1]),
                     "gaps": gaps, "policy_events_90d": recent_ev,
                     "confirm_items": confirm_items, "index_vs_ma60": f(idx.iloc[-1] / ma60.iloc[-1] - 1),
                     "above20_min20": f(a20.tail(20).min()),
                     "panic_within_60d": bool(st["P"].tail(60).any()), "confirm_today": bool(st["C"].iloc[-1]),
                     "policy_bottom_last": f"{last_pb:%Y-%m-%d}" if last_pb is not None else None,
                     "policy_pre_low": f(st["policy_pre_low"].iloc[-1]), "second_dip": bool(st["second_dip"].iloc[-1]),
                     "market_bottom_last": f"{last_mb:%Y-%m-%d}" if last_mb is not None else None,
                     "record": REC_BOTTOM}

    # 顶部提示
    hm = market_heat(idx, mm, mg)
    t2 = tier2_state(idx, mm, st["market_bottom"].fillna(False))
    t2_hist = t2.pop("_hist")
    if since and t2.get("active") and (t2.get("last_signal") or "") > since["date"]:
        since["trend_break_after"] = t2["last_signal"]      # 确认之后又报出趋势转坏，和阶段写在一起
    cur = mainline_now(d)
    l2n, sn = names_l2(), stock_names()
    mains = cur[cur["is_main"].fillna(False).astype(bool)]
    hot = mains[(mains["heat"] >= 0.90) & (mains["rally60"] >= RALLY_MIN)]
    warm = mains[(mains["heat"] >= 0.90) & ~(mains["rally60"] >= RALLY_MIN)]
    rep["top"] = {"tier1_mainline_overheat": [{"l2": r.l2, "name": l2n.get(r.l2, r.l2), "heat": f(r.heat), "rally60": f(r.rally60)}
                                              for r in hot.itertuples()],
                  "mainline_warm": [{"l2": r.l2, "name": l2n.get(r.l2, r.l2), "heat": f(r.heat), "rally60": f(r.rally60)}
                                    for r in warm.itertuples()],
                  "rally_min": RALLY_MIN,
                  "tier2_trend_break": t2,
                  "market_heat": f(hm["heat"].iloc[-1]), "market_heat_5y": f(hm["heat5y"].iloc[-1]),
                  "big_overheat": bool(hm["big_hot"].iloc[-1]),
                  "records": [REC_TOP1, REC_TOP2, REC_NOTE]}

    # 主线（现状）
    rows = []
    for r in mains.itertuples():
        flag = ("过热" if r.rally60 >= RALLY_MIN else "偏热") if r.heat >= 0.90 else ""
        rows.append({"l2": r.l2, "name": l2n.get(r.l2, r.l2), "stage": r.stage, "days": f(r.days_main), "r20": f(r.r20),
                     "amt_share5": f(r.amt_share5), "above20": f(r.above20), "heat": f(r.heat), "rally60": f(r.rally60), "flag": flag,
                     "leader": sn.get(str(r.lead_code), str(r.lead_code)) if pd.notna(r.lead_code) else None,
                     "leader_streak": f(r.lead_streak)})
    top10 = [{"name": l2n.get(r.l2, r.l2), "r5": f(r.r5), "r20": f(r.r20)} for r in cur.head(10).itertuples()]
    rep["mainlines"] = {"current": rows, "strength_top10": top10}

    # 赚钱效应、大势（现状）
    rep["breadth"] = {"money_effect": str(st["money"].iloc[-1]), "median_r20": f(mm["med_r20"].iloc[-1]),
                      "above20": f(mm["above20"].iloc[-1]), "above60": f(mm["above60"].iloc[-1]),
                      "above250": f(mm["above250"].iloc[-1]), "new_high_minus_low_60": f(mm["nh_nl60"].iloc[-1]),
                      "strong_follow_5d": f(mm["strong_follow"].iloc[-1]),
                      "background": str(st["background"].iloc[-1]), "market_state": str(st["market_state"].iloc[-1]),
                      "background_why": str(st["background_why"].iloc[-1]) if "background_why" in st else "",
                      "bg_policy60": round(float(st["bg_policy60"].iloc[-1]), 2) if "bg_policy60" in st else None,
                      "bg_cnh60": (round(float(st["bg_cnh60"].iloc[-1]), 4) if "bg_cnh60" in st and pd.notna(st["bg_cnh60"].iloc[-1]) else None),
                      "index_close": f(idx.iloc[-1]), "index_r1": f(idx.iloc[-1] / idx.iloc[-2] - 1),
                      "index_r5": f(idx.iloc[-1] / idx.iloc[-6] - 1), "index_vs_ma60": f(idx.iloc[-1] / idx.tail(60).mean() - 1),
                      "index_vs_ma250": f(idx.iloc[-1] / idx.tail(250).mean() - 1),
                      "amount_yi": f(mm["amount"].iloc[-1] / 1e8)}

    # 短线数字（只描述）
    def p250(col):
        return f(pct_rank(mm[col], 250).iloc[-1])
    rep["short"] = {"limit_up": f(mm["Z"].iloc[-1]), "limit_up_pct250": p250("Z"), "limit_down": f(mm["D"].iloc[-1]),
                    "limit_down_pct250": p250("D"), "broken_rate": f(mm["B"].iloc[-1]), "broken_rate_pct250": p250("B"),
                    "max_streak": f(mm["H"].iloc[-1]), "max_streak_pct250": p250("H"),
                    "yday_limit_up_avg_ret": f(mm["E"].iloc[-1])}

    # 稳市资金
    etf = etf_groups(idx)
    last_etf = etf.dropna(how="all").index.max() if len(etf.dropna(how="all")) else None
    grp = {}
    if last_etf is not None:
        for g in ("大盘", "中盘", "小盘", "成长"):
            if f"{g}_5" in etf.columns:
                grp[g] = f(etf.at[last_etf, f"{g}_5"])
    rep["funds"] = {"etf_as_of": f"{last_etf:%Y-%m-%d}" if last_etf is not None else None, "net_sub_5d_ratio": grp,
                    "support_large_recent": bool(st["prop_large"].tail(5).fillna(False).any()),
                    "support_small_recent": bool(st["prop_small"].tail(5).fillna(False).any())}

    shock = SD.shock_flags(idx, mm["D"])
    rep["decline"] = decline_block(idx, mm, bal, st["market_bottom"].fillna(False).astype(bool), shock)
    rep["shock"] = shock_block(idx, mm, st, shock, lambda k: t2_hist[k], ev)
    rep["indices"] = indices_table(d)
    rep["week"] = industries_week(d, l2n)
    rep["risk"] = risk_alerts(idx, mm, mg, status)
    rep["flows"] = flows(d, l2n)
    rep["vs_prev_close"] = vs_prev(rep, day)
    if mode == "intraday":
        rep["provisional"] = True
        rep["intraday"] = intraday_log(rep, day)

    # 数据状态
    def lastd(s):
        s = s.dropna()
        return f"{s.index.max():%Y-%m-%d}" if len(s) else None
    rep["data"] = {"stocks_market_daily": lastd(m["n"]), "index_000985": lastd(idx), "margin": lastd(mg["bal"]) if len(mg) else None,
                   "etf_sse": rep["funds"]["etf_as_of"], "cnh": lastd(series_from("cnh_sina", "date", "close")),
                   "fails": status.get("fails", [])}
    try:
        rep["bottom"]["review_prev"] = review_prev(rep, st, day)
    except Exception as e:  # noqa: BLE001  复核只是附加信息，出错不能影响摘要
        rep["bottom"]["review_prev"] = {"error": str(e)[:120]}
    return rep


def fmt_risk(k: str, v) -> str:
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    if k.endswith("_bp"):
        return f"{v:.0f}bp"
    if "家数" in k:
        return f"{v:.0f}"
    return pct(v, 1, True)


def stage_lines(b: dict) -> list[str]:
    """底部阶段：确认之后保留 20 个交易日，今天的条件另写（2026-12-26 用户选 A）。"""
    k = sum(bool(v) for v in (b.get("confirm_items") or {}).values())
    if b["stage_today"] == BV.CONFIRMED:
        today = f"今天三项条件成立 {k} 项，够确认条件" + ("，今天是新的确认日" if (b.get("since_confirm") or {}).get("days") == 0 else "")
    else:
        today = f"今天三项条件成立 {k} 项" + ("（要两项），今天的条件不够" if k < 2 else "，但近 60 个交易日没有出现过恐慌，不算确认")
    L = [f"- 阶段：**{b['stage_text']}**；{today}"]
    s = b.get("since_confirm")
    if s and s["days"]:
        L.append(f"- {s['date'][5:]} 确认之后 {s['days']} 个交易日，中证全指 {pct(s['ret'], 1, True)}"
                 + (f"；**确认之后，{s['trend_break_after'][5:]} 又报出趋势转坏**，两个信号方向相反" if s.get("trend_break_after") else ""))
    L.append(f"- 阶段顺序：未见底 → 恐慌已现 → 政策底已现 → 市场底确认。市场底确认后，阶段保留 {BV.HOLD} 个交易日，每天的条件另写；历史战绩从确认日算起")
    return L


def gap_lines(b: dict) -> list[str]:
    """底部：离各个条件还差多少。"""
    g = b.get("gaps") or {}
    if not g:
        return []
    L = []
    if g.get("panic_last") and g.get("panic_window_left") == 59:
        L.append("- 恐慌条件今天仍成立（中证全指离一年高点跌超 15%，且近 10 个交易日出现过恐慌信号），确认市场底的 60 个交易日窗口跟着往后延")
    elif g.get("panic_last"):
        L.append(f"- 最近一次恐慌条件成立：{g['panic_last']}；确认市场底要在这之后 60 个交易日内，" +
                 (f"窗口还剩 {g['panic_window_left']} 个交易日" if g.get("panic_window_left") else "窗口已过，要等下一次恐慌"))
    a, r = g.get("index_to_ma60"), g.get("amount_5_over_20")
    now, low = g.get("above20_now"), g.get("above20_min20")
    ok = (list((b.get("confirm_items") or {}).values()) + [None] * 3)[:3]
    head = lambda i, name: f"- {name}{'已成立' if ok[i] else '还差'}："
    L.append(head(0, "第一项") + f"中证全指{'已在 60 日线上方' if a is not None and a < 0 else f'还要涨 {pct(a, 1)} 才回到 60 日线'}；"
             f"5 日均成交额是 20 日均的 {num(r)} 倍（{'已超过 1.2 倍' if r is not None and r > 1.2 else '要 1.2 倍以上'}）")
    L.append(head(1, "第二项") + f"站上 20 日线的个股现在 {pct(now, 1)}（{'已超过 60%' if now is not None and now > 0.60 else '要升到 60% 以上'}），"
             f"近 20 个交易日最低 {pct(low, 1)}（{'已低于 15%' if low is not None and low < 0.15 else '最低要低于 15%'}）")
    if g.get("margin_chg10") is not None:
        c10, p20 = g["margin_chg10"], g.get("margin_chg_prior20")
        L.append(head(2, "第三项") + f"融资余额近 10 个交易日 {pct(c10, 2, True)}（要增加），此前 20 个交易日 {pct(p20, 2, True)}（要减少）")
    if g.get("policy_stage_left"):
        L.append(f"- 政策底阶段还剩 {g['policy_stage_left']} 个交易日（政策底后 60 个交易日内）；中证全指比政策底前的低点 {pct(g.get('vs_policy_pre_low'), 1, True)}")
    if b.get("policy_events_90d"):
        L.append("- 近 90 天政策事件表里的事件：" + "；".join(f"{e['date']} {e['event']}（{e['score']:+d}）" for e in b["policy_events_90d"]))
    return L


def index_lines(rep: dict) -> list[str]:
    rows = rep.get("indices") or []
    if not rows:
        return []
    L = ["| 指数 | 收盘 | 今天 | 5 日 | 20 日 | 本周以来 | 相对 60 日线 | 相对 250 日线 | 数据日期 |", "|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        L.append(f"| {x['name']} | {num(x['close'])} | {pct(x['r1'], 2, True)} | {pct(x['r5'], 1, True)} | {pct(x['r20'], 1, True)} | "
                 f"{pct(x['wtd'], 1, True)} | {pct(x['vs_ma60'], 1, True)} | {pct(x['vs_ma250'], 1, True)} | {x['date']} |")
    late = [x["name"] for x in rows if x["date"] != rep["data_through"]]
    if late:
        L.append("")
        L.append(f"{'、'.join(late)} 当天还没更新，是前一交易日的数。")
    return L + [""]


def shock_lines(rep: dict) -> list[str]:
    sh = rep.get("shock") or {}
    if not sh.get("active"):
        return []
    fd, cx, tr = sh["first_day"], sh["context"], sh["tracking"]
    head = "今天是冲击日" if sh["day_n"] == 0 else f"冲击后第 {sh['day_n']} 个交易日：{sh['status']}"
    yn = lambda b: "是" if b else "否"
    L = [f"## 冲击评估（{head}）", "",
         f"- 冲击日 {fd['date']}：中证全指 {pct(fd['index_ret'], 2, True)}（3 个交易日累计 {pct(fd['index_r3'], 1, True)}），"
         f"跌停 {num(fd['limit_down'], 0)} 家，其中连续两天以上跌停 {num(fd.get('limit_down_2days'), 0)} 家，"
         f"下跌家数占 {pct(fd.get('down_share'), 0)}，成交额比前 5 日均值 {pct(fd.get('amount_vs_prev5'), 0, True)}；冲击跌幅 {pct(fd['shock_drop'], 1, True)}",
         f"- 位置：{cx['stage']}（冲击前离一年高点 {pct(cx['from_250d_high_before'], 1, True)}）；趋势转坏当时{'已生效' if cx['trend_break_active_before'] else '未生效'}；"
         f"市场状态 {cx['market_state_before']}",
         f"- 跟踪：3 个交易日内收复冲击跌幅的一半——{tr['recovered_half_within_3d']}；收盘跌破过冲击日收盘——{yn(tr['closed_below_shock_close'])}；"
         f"又出现冲击日——{yn(tr['another_shock_day'])}；现在比冲击日收盘 {pct(tr['now_vs_shock_close'], 1, True)}",
         "- 跌停家数：" + " → ".join(f"{x['date']} {num(x['n'], 0)}" for x in tr["limit_down_path"]),
         f"- 稳市资金疑似托底：{'有' if tr['etf_support_since'] else '无'}；冲击以来政策事件表里的事件："
         + ("；".join(f"{e['date']} {e['event']}（{e['score']:+d}）" for e in tr["policy_events_since"]) or "无")]
    h = sh.get("history_same_stage")
    if h:
        L.append(f"- 历史对照（同样在{cx['stage']}的冲击，{h['n']} 段）：之后 20 个交易日先跌 5% 的 {h['first_down']} 段、先涨 5% 的 {h['first_up']} 段、"
                 f"都没碰到的 {h['neither']} 段；之后 5、20、60 个交易日涨跌中位数 {pct(h['r5_median'], 1, True)}、{pct(h['r20_median'], 1, True)}、"
                 f"{pct(h['r60_median'], 1, True)}；20 个交易日内收盘再低于冲击日收盘的占 {pct(h['broke_within20'], 0)}；"
                 f"10 个交易日内出现 +2 政策事件的 {h['policy_plus2_within10']} 段")
    L += [f"- {sh['record']}", "- 冲击的类型（外部、政策监管、流动性踩踏、基本面）由报告上网查并标来源，属于主观判断。", ""]
    return L


def shock_idle_line(rep: dict) -> list[str]:
    sh = rep.get("shock") or {}
    if sh.get("active") or not sh:
        return []
    dc = rep.get("decline") or {}
    tail = "" if dc.get("active") or dc.get("from_recent_high") is None else f"；中证全指比上一轮下跌结束以来的高点 {pct(dc['from_recent_high'], 1, True)}（跌满 10% 才算新一轮下跌）"
    return [f"- 冲击评估：近 10 个交易日没有冲击日（最近一次冲击 {sh.get('last_episode', '—')}，{sh.get('days_since', '—')} 个交易日前）{tail}"]


def decline_lines(rep: dict) -> list[str]:
    dc = rep.get("decline") or {}
    if not dc.get("active"):
        return []
    L = ["## 下跌对照（这一轮已跌超 10% 才有这一节）", "",
         f"- 这一轮：高点 {dc['peak_date']}；最深 {pct(dc['deepest'], 1, True)}（{dc['deepest_date']}）；现在 {pct(dc['now'], 1, True)}，"
         f"比最深处高 {pct(dc['rebound_from_low'], 1)}，离最深那天 {dc['days_since_deepest']} 个交易日。"
         "跌满各档的日子：" + "、".join(f"{k}% {v}" for k, v in dc["reached"].items()), "",
         "| 已经跌满 | 轮数 | 最终跌幅中位数 | 最浅 | 最深 | 之后又跌（中位数） | 到最低点还要几个交易日（中位数） | 最终跌满 20% | 最终跌满 30% |",
         "|---|---|---|---|---|---|---|---|---|"]
    for t in dc["table"]:
        mark = "**" if t["fallen"] == dc.get("level") else ""
        L.append(f"| {mark}{t['fallen']}%{mark} | {t['rounds']} | {pct(t['final_median'], 0)} | {pct(t['final_shallowest'], 0)} | {pct(t['final_deepest'], 0)} | "
                 f"{pct(t['more_median'], 0)} | {num(t['days_to_low_median'], 0)} | {t['to20']} 轮 | {t['to30']} 轮 |")
    L += ["", f"表里是 2010 年以来已结束的 {dc['rounds_finished']} 轮（不含现在这一轮），每行只看跌满这一档的轮次；加粗的是现在这一轮已经跌满的最深一档。样本很少，只当参考。",
          "- 三项事实（今天）：" + "；".join(f"{k} {'✓' if v else '✗'}" for k, v in dc["confirm_today"].items())
          + (f"。按“跌满 10% 并得到确认”的规则，这一轮在 {dc['rule_first_met']} 第一次成立，当时已跌 {pct(abs(dc['rule_first_met_depth']), 1)}" if dc.get("rule_first_met") else ""),
          f"- {dc['record']}", ""]
    return L


def review_lines(rv: dict | None) -> list[str]:
    if not rv:
        return []
    if rv.get("error"):
        return [f"- 次日复核：没算出来（{rv['error']}）"]
    if rv["margin_then"] == rv["margin_now"] and rv["etf_then"] == rv["etf_now"]:
        return [f"- 次日复核：两融、上交所 ETF 份额还没有比 {rv['prev_date']} 摘要更新的数，暂不复核"]
    nm = {"large": "大盘", "small": "小盘"}
    diff = [f"{nm[k]}托底 {'有' if rv['support_then'][k] else '无'} → {'有' if rv['support_now'][k] else '无'}"
            for k in ("large", "small") if rv["support_then"][k] != rv["support_now"][k]]
    same = rv["stage_then"] == rv["stage_now"] and not diff
    head = (f"- 次日复核：{rv['prev_date']} 的判断当时用的两融到 {rv['margin_then'] or '—'}、上交所 ETF 份额到 {rv['etf_then'] or '—'}；"
            f"用现在的数（两融到 {rv['margin_now'] or '—'}、ETF 到 {rv['etf_now'] or '—'}）重算：")
    if same:
        return [head + f"按当天条件，底部阶段仍是“{rv['stage_now']}”，稳市资金托底标记不变，**结论不变**"]
    return [head + f"**有变化**——按当天条件，底部阶段 {rv['stage_then']} → {rv['stage_now']}"
            + ("；" + "；".join(diff) if diff else "")
            + "。当天摘要不改，以今天这一行为准"]


def render(rep: dict) -> str:
    mode = MODE_CN[rep["mode"]]
    b, t, br, sh, fu, rk = rep["bottom"], rep["top"], rep["breadth"], rep["short"], rep["funds"], rep["risk"]
    t2 = t["tier2_trend_break"]
    L = [f"# A股{mode}摘要 {rep['date']}", "",
         f"数据截至 {rep['data_through']}；行情时间 {rep['status'].get('quote_time', '')}（北京时间）。"
         "这是数据管线算好的摘要，报告任务照它来写。", ""]
    if rep.get("provisional"):
        it = rep.get("intraday") or {}
        cmp_ = ("还没有前一个交易日同一时刻的记录，今天不比较" if it.get("amount_vs_prev_same_time") is None else
                f"比前一个交易日（{it.get('prev_date')} {it.get('prev_quote_time')}）同一时刻 {pct(it['amount_vs_prev_same_time'], 1, True)}")
        L += [f"**盘中临时值**：下面各项按 {it.get('quote_time', '')} 的行情算出，不是收盘数。底部和顶部提示以盘后摘要为准。"
              f"成交额 {num(it.get('amount_yi'), 0)} 亿是到这个时刻为止的累计，不能和前一天全天的比；{cmp_}。", ""]
    if rep["data_through"] != rep["date"]:
        L += [f"**注意：中证全指只到 {rep['data_through']}，今天的判断还没算进去。**", ""]
    L += shock_lines(rep)
    L += ["## 一、底部", "",
          *stage_lines(b),
          f"- 中证全指距 52 周高点：{pct(b['drawdown_52w'])}",
          f"- 最近一次政策底：{b['policy_bottom_last'] or '无'}；二次探底中：{'是' if b['second_dip'] else '否'}",
          f"- 最近一次市场底确认：{b['market_bottom_last'] or '无'}",
          *review_lines(b.get("review_prev")),
          "- 确认市场底的三项（近 60 个交易日出现过恐慌后，满足其中两项）：" + "；".join(f"{k} {'✓' if v else '✗'}" for k, v in b.get("confirm_items", {}).items()),
          *gap_lines(b),
          f"- {b['record']}", "",
          "## 二、顶部提示", ""]
    if t2["active"]:
        L.append(f"- **第二档·趋势转坏：生效中**（{t2['last_signal']} 报出，当时距近 120 日高点 {pct(t2['dd_at_signal'])}"
                 f"{'，今天新报出' if t2['new_today'] else ''}）。中证全指连续 5 天站回 60 日线或市场底确认后解除。"
                 + (f"现在已连续站上 {t2.get('above_ma60_days', 0)} 天（要 5 天）" if t2.get("above_ma60_days") else
                    f"现在在 60 日线下方，还要涨 {pct(t2.get('index_to_ma60'), 1)} 才回到 60 日线") + "。")
    elif t2.get("last_reset") and t2.get("last_signal") and t2["last_reset"] >= t2["last_signal"] and (t2.get("reset_days_ago") or 0) <= 20:
        ago = "今天" if t2.get("reset_days_ago") == 0 else f"{t2['reset_days_ago']} 个交易日前"
        L.append(f"- **第二档·趋势转坏：已解除**（{t2['last_reset']}，{ago}；原因：{t2.get('last_reset_why') or '解除条件成立'}；"
                 f"这一次是 {t2['last_signal']} 报出的）。现在距近 120 日高点 {pct(t2['dd120_now'])}，站上 20 日线的个股 {pct(t2['above20_now'], 0)}")
    else:
        L.append(f"- 第二档·趋势转坏：未出现（现在距近 120 日高点 {pct(t2['dd120_now'])}，站上 20 日线的个股 {pct(t2['above20_now'], 0)}）")
    rm = t.get("rally_min", 0.20)
    if t["tier1_mainline_overheat"]:
        L.append("- **第一档·主线过热**：" + "、".join(f"{x['name']}（热度 {num(x['heat'])}，比近 60 日低点高 {pct(x.get('rally60'), 0)}）"
                                                for x in t["tier1_mainline_overheat"]))
    else:
        L.append(f"- 第一档·主线过热：无（要同时满足：是主线、热度 ≥ 0.90、比近 60 日低点高 {rm:.0%} 以上）")
    if t.get("mainline_warm"):
        L.append("- 偏热（热度 ≥ 0.90，但比近 60 日低点高不到 " + f"{rm:.0%}，不算顶部提示）：" +
                 "、".join(f"{x['name']}（热度 {num(x['heat'])}，比低点高 {pct(x.get('rally60'), 0)}）" for x in t["mainline_warm"]))
    L += [f"- 大盘热度：{num(t['market_heat'])}（近一年各项分位的平均，1 为最热）；按近五年算 {num(t['market_heat_5y'])}"
          f"{'，**大级别过热**' if t['big_overheat'] else ''}。大盘最热时历史上多半还会再涨一段，不当卖点。"
          + (HEAT_NOTE if rep["date"] <= "2027-01-08" else ""),
          *[f"- {x}" for x in t.get("records", [REC_TOP1, REC_TOP2, REC_NOTE])], "",
          *decline_lines(rep),
          "## 三、主线（只描述现状）", ""]
    fl = rep.get("flows") or {}
    if rep["mainlines"]["current"]:
        L += ["| 主线 | 阶段 | 已持续 | 20 日涨幅 | 比 60 日低点 | 成交占比 | 站上 20 日线 | 热度 | 龙头 |", "|---|---|---|---|---|---|---|---|---|"]
        for x in rep["mainlines"]["current"]:
            fl_ = f"（{x['flag']}）" if x.get("flag") else ""
            L.append(f"| {x['name']}{fl_} | {x['stage']} | {int(x['days'] or 0)} 天 | {pct(x['r20'], 1, True)} | {pct(x.get('rally60'), 0, True)} | "
                     f"{pct(x['amt_share5'])} | {pct(x['above20'], 0)} | {num(x['heat'])} | {x['leader'] or '—'} |")
        neg = [x for x in rep["mainlines"]["current"] if (x.get("r20") or 0) < 0]
        if neg:
            L += ["", "主线是当下相对最强的行业，不一定在涨：" + "、".join(f"{x['name']} 20 日 {pct(x['r20'], 1, True)}" for x in neg) + "。"]
    else:
        L.append("今天没有认定的主线。")
    L += ["", "强度前 10 的行业：" + "、".join(f"{x['name']}（20 日 {pct(x['r20'], 1, True)}）" for x in rep["mainlines"]["strength_top10"]), ""]
    if fl:
        L += ["今天资金往哪走：成交占比比前 5 日平均高出最多的是 " + "、".join(f"{x['name']}（{pct(x['vs_prev5'], 2, True)}）" for x in fl["amount_share_up"])
              + "；涨得最多 " + "、".join(f"{x['name']} {pct(x['ret'], 1, True)}" for x in fl["top_ret"])
              + "；跌得最多 " + "、".join(f"{x['name']} {pct(x['ret'], 1, True)}" for x in fl["bottom_ret"]) + "。", ""]
    vp = rep.get("vs_prev_close")
    if vp:
        chg = ""
        if vp.get("bottom_stage") and vp["bottom_stage"][0] != vp["bottom_stage"][1]:
            chg += f"**底部阶段 {vp['bottom_stage'][0]} → {vp['bottom_stage'][1]}**；"
        if vp.get("trend_break") and vp["trend_break"][0] != vp["trend_break"][1]:
            chg += "**第二档·趋势转坏 " + ("生效中 → 已解除" if vp["trend_break"][0] else "未出现 → 新报出") + "**；"
        L += [f"和上一交易日（{vp['prev_date']}）收盘比：{chg}赚钱效应 {vp['money_effect'][0]} → {vp['money_effect'][1]}；"
              f"站上 20 日线 {pct(vp['above20'], 1, True)}；涨停 {num(vp['limit_up'], 0)}、跌停 {num(vp['limit_down'], 0)}（家数变化）；"
              f"炸板率 {pct(vp['broken_rate'], 0, True)}；最高连板 {num(vp['max_streak'], 0)}；"
              + (f"成交额 {num(vp['amount_yi'], 0)} 亿；" if vp.get("amount_yi") is not None else "")
              + f"主线新进 {'、'.join(vp['mainlines_new']) or '无'}，移出 {'、'.join(vp['mainlines_gone']) or '无'}", ""]
    L += [
          "## 四、赚钱效应和大势（只描述现状）", "",
          *index_lines(rep),
          f"- 中证全指 {num(br['index_close'])}，今天 {pct(br['index_r1'], 2, True)}，5 日 {pct(br['index_r5'], 1, True)}；"
          f"相对 60 日线 {pct(br['index_vs_ma60'], 1, True)}，相对 250 日线 {pct(br['index_vs_ma250'], 1, True)}；成交额 {num(br['amount_yi'], 0)} 亿{'（到行情时间为止的累计）' if rep.get('provisional') else ''}",
          f"- 赚钱效应：{br['money_effect']}（个股 20 日涨幅中位数 {pct(br['median_r20'], 1, True)}；站上 20 日线 {pct(br['above20'], 0)}、"
          f"60 日线 {pct(br['above60'], 0)}；60 日新高减新低 {pct(br['new_high_minus_low_60'], 1, True)}）",
          f"- 大势背景：{br['background']}" + (f"（本来是顺风，因{br['background_why']}，降为中性）" if br.get("background_why") else "")
          + f"；市场状态：{br['market_state']}", "",
          "## 五、短线数字（只描述，括号里是在近一年里的位置）", "",
          f"- 涨停 {num(sh['limit_up'], 0)} 家（{pct(sh['limit_up_pct250'], 0)}）；跌停 {num(sh['limit_down'], 0)} 家（{pct(sh['limit_down_pct250'], 0)}）",
          f"- 炸板率 {pct(sh['broken_rate'], 0)}（{pct(sh['broken_rate_pct250'], 0)}）；最高连板 {num(sh['max_streak'], 0)}（{pct(sh['max_streak_pct250'], 0)}）；"
          f"昨日涨停股今天平均 {pct(sh['yday_limit_up_avg_ret'], 1, True)}", "",
          "## 六、稳市资金", "",
          f"- 上交所宽基 ETF 近 5 日净申购（占份额比例，数据到 {fu['etf_as_of'] or '—'}）："
          + "；".join(f"{k} {pct(v, 2, True)}" for k, v in fu["net_sub_5d_ratio"].items()),
          f"- 近 5 日疑似托底：大盘{'有' if fu['support_large_recent'] else '无'}，小盘{'有' if fu['support_small_recent'] else '无'}", "",
          "## 七、风险警报", "",
          f"- 档位：**{rk['level']}**" + (f"；今天触发：{'、'.join(rk['triggered_today'])}" if rk["triggered_today"] else ""),
          "- 数值：" + "；".join(f"{k} {fmt_risk(k, v)}" for k, v in rk["values"].items()),
          ("- 未接入：" + "；".join(rk["not_connected"]) if rk["not_connected"] else "- 各项都已接入"),
          *shock_idle_line(rep), "",
          "## 八、数据状态", ""]
    dd = rep["data"]
    g = lambda k: dd[k] or "—"
    L.append(f"- 最新日期：个股 {g('stocks_market_daily')}；中证全指 {g('index_000985')}；两融 {g('margin')}；上交所 ETF {g('etf_sse')}；离岸人民币 {g('cnh')}")
    s = rep["status"].get("stocks", {})
    if s:
        L.append(f"- 今天追加 {s.get('rows_today')} 只个股；成交额 {s.get('amount_today_yi')} 亿（前一交易日 {s.get('amount_prev_day_yi')} 亿）；新股 {s.get('new_listings')} 只")
    if dd["fails"]:
        L.append("- 没取到：" + "；".join(dd["fails"]))
    return "\n".join(L) + "\n"


def weekly(day: pd.Timestamp, status: dict) -> tuple[dict, str]:
    files = sorted(p for p in OUT.glob("*_close.json") if DATED.match(p.name))     # 不含 latest_close.json
    week = []
    for p in files:
        dte = pd.Timestamp(p.name[:10])
        if day - pd.Timedelta(days=7) < dte <= day:
            week.append(json.loads(p.read_text(encoding="utf-8")))
    rep = {"date": f"{day:%Y-%m-%d}", "mode": "weekly", "days": [w["date"] for w in week], "status": status}
    L = [f"# A股本周摘要 {day:%Y-%m-%d}", "", "这是数据管线算好的摘要，周报任务照它来写。", ""]
    if not week:
        L.append("本周没有盘后摘要（试运行刚开始，或本周没有交易日）。")
        return rep, "\n".join(L) + "\n"
    first, last = week[0], week[-1]
    hist = [json.loads(p.read_text(encoding="utf-8")) for p in files if pd.Timestamp(p.name[:10]) <= day]

    def cell(w):
        """逐日表的“底部”一格：确认之后保留 20 个交易日，当天条件不够的注明。"""
        s_ = BV.short(w, [h for h in hist if h["date"] < w["date"]])
        return s_ + ("（当天条件不够）" if s_ == BV.CONFIRMED and BV.today_stage(w) != BV.CONFIRMED else "")
    L += ["## 本周每天", "", "| 日期 | 中证全指 | 底部 | 趋势转坏 | 主线过热 | 大盘热度 | 风险警报 |", "|---|---|---|---|---|---|---|"]
    for w in week:
        L.append(f"| {w['date']} | {pct(w['breadth']['index_r1'], 2, True)} | {cell(w)} | "
                 f"{'生效中' if w['top']['tier2_trend_break']['active'] else '—'} | "
                 f"{'、'.join(x['name'] for x in w['top']['tier1_mainline_overheat']) or '—'} | {num(w['top']['market_heat'])} | {w['risk']['level']} |")
    L += [""] + [f"- {w['date']}：{BV.FIXED[w['date']][1]}" for w in week if w["date"] in BV.FIXED] + [
        f"- 市场底确认之后，“底部”一栏保留 {BV.HOLD} 个交易日，当天条件不够的在括号里注明"] + (
        ["- 大盘热度照当天摘要：12-25 及以前的数没算进当天还没公布的融资买入额，平均偏低约 0.05（12-28 起已补上）"] if first["date"] < HEAT_FIX else [])
    a = {x["name"] for x in first["mainlines"]["current"]}
    b = {x["name"] for x in last["mainlines"]["current"]}
    L += ["", "## 主线变化", "", f"- 本周末的主线：{'、'.join(sorted(b)) or '无'}",
          f"- 新进：{'、'.join(sorted(b - a)) or '无'}；移出：{'、'.join(sorted(a - b)) or '无'}", ""]
    rep["mainlines_end"], rep["new"], rep["removed"] = sorted(b), sorted(b - a), sorted(a - b)
    if last.get("indices"):
        end = last["data_through"]
        if any(x["date"] != end for x in last["indices"]):       # 盘后没更新的指数，用周末补到的数换上
            try:
                fresh = {x["code"]: x for x in indices_table(pd.Timestamp(end)) if x["date"] == end}
                last["indices"] = [x if x["date"] == end else fresh.get(x["code"], x) for x in last["indices"]]
            except Exception as e:  # noqa: BLE001
                print(f"周末补指数没成：{e}")
        L += ["## 主要指数本周", "", "| 指数 | 收盘 | 本周涨跌 | 相对 60 日线 | 相对 250 日线 |", "|---|---|---|---|---|"]
        for x in last["indices"]:
            L.append(f"| {x['name']} | {num(x['close'])} | {pct(x.get('wtd'), 1, True)} | {pct(x.get('vs_ma60'), 1, True)} | {pct(x.get('vs_ma250'), 1, True)} |")
        late = [f"{x['name']}（到 {x['date']}）" for x in last["indices"] if x["date"] != end]
        L += ([f"{'、'.join(late)} 没有更新到本周最后一个交易日。"] if late else []) + [""]
        rep["indices"] = last["indices"]
    wk = last.get("week") or {}
    if wk:
        L += [f"## 行业本周涨跌（申万二级，{wk['since']} 收盘到 {wk['through']} 收盘）", "",
              "- 涨得最多：" + "、".join(f"{x['name']} {pct(x['ret'], 1, True)}" for x in wk["top"]),
              "- 跌得最多：" + "、".join(f"{x['name']} {pct(x['ret'], 1, True)}" for x in wk["bottom"]), ""]
        rep["week"] = wk
    shocks = sorted({w["shock"]["first_day"]["date"] for w in week if (w.get("shock") or {}).get("active")})
    dcl = last.get("decline") or {}
    L += ["## 本周的冲击和下跌位置", "",
          "- 本周处在冲击评估期里的冲击：" + ("、".join(shocks) + f"（周末状态：{(last.get('shock') or {}).get('status', '—')}）" if shocks else "无"),
          ("- 这一轮下跌：高点 " + f"{dcl['peak_date']}，最深 {pct(dcl['deepest'], 1, True)}（{dcl['deepest_date']}），周末 {pct(dcl['now'], 1, True)}"
           if dcl.get("active") else "- 现在不在跌超 10% 的下跌里"), ""]
    rep["shock_episodes"], rep["decline"] = shocks, dcl
    tp = last.get("top") or {}
    days_ = BV.confirm_days(last, hist)
    stage_ = BV.short(last, hist)
    rep["bottom_end"] = {"stage": stage_, "stage_text": BV.text(stage_, days_), "stage_today": BV.today_stage(last), "confirm_days": days_}
    t2_ = tp.get("tier2_trend_break") or {}
    conflict = bool(days_ and t2_.get("active") and (t2_.get("last_signal") or "") > days_[-1])
    L += ["## 本周末的顶底", "",
          f"- 底部：{BV.text(stage_, days_)}" + ("" if BV.today_stage(last) == stage_ else "，周末按当天条件不够确认")
          + (f"，**确认之后，{t2_['last_signal'][5:]} 又报出趋势转坏**，两个信号方向相反" if conflict else "") + f"；第二档·趋势转坏：{'生效中' if tp.get('tier2_trend_break', {}).get('active') else '未出现'}；"
          f"第一档·主线过热：{'、'.join(x['name'] for x in tp.get('tier1_mainline_overheat', [])) or '无'}；大盘热度 {num(tp.get('market_heat'))}", ""]
    try:
        L += LG.weekly_lines(LG.load(), first["date"], last["date"])
    except Exception as e:  # noqa: BLE001
        L += ["## 本周判断的对账（账本）", "", f"账本读取出错，对账缺这一节：{type(e).__name__}", ""]
    if status.get("fails"):
        L.append("没取到：" + "；".join(status["fails"]))
    return rep, "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["close", "intraday", "weekly"])
    ap.add_argument("--date", required=True)
    ap.add_argument("--status", default="{}")
    a = ap.parse_args()
    day = pd.Timestamp(a.date)
    status = json.loads(a.status)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.mode == "weekly":
        rep, md = weekly(day, status)
    else:
        rep = build(day, a.mode, status)
        md = render(rep)
    stem = f"{day:%Y-%m-%d}_{a.mode}"
    (OUT / f"{stem}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (OUT / f"{stem}.md").write_text(md, encoding="utf-8")
    (OUT / f"latest_{a.mode}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
