"""账本：把系统上线以来报出的判断记下来，到 20 和 60 个交易日后自动对照（判定规则第 10 节）。

只记录和对账，不改任何判定。每个交易日盘后摘要写完之后跑一次，写 results/daily/ledger.json 和 ledger.md；周报从 ledger.json 取数。
记五类：市场底确认、第一档·主线过热、第二档·趋势转坏、政策底、冲击日。以当天盘后摘要里实际写出的为准（2026-12-10 上线起）。
对账的口径和历史战绩一样，这样才能比：
  市场底   60 个交易日后中证全指涨没涨
  主线过热 行业指数（成分股等权）20 个交易日内先跌 5% 还是先涨 5%；60 个交易日内有没有比报出日低 5% 以上
  趋势转坏 60 个交易日内中证全指有没有再比报出日低 5% 以上（没有就是假警报）
  冲击日   中证全指 20 个交易日内先跌 5% 还是先涨 5%；政策底只列涨跌
另记（用户 2026-12-26 要求）：主线过热报出当天，该行业近 20 日涨幅最大的 3 只股，从第二个交易日收盘算起 20 个交易日的涨跌，和同期中证全指比。
选出来的 3 只股在报出当天定下，之后不再重选；满期的结果记下后不再改。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validate"))
CACHE = ROOT / "data" / "cache"
OUT = ROOT / "results" / "daily"
LEDGER = OUT / "ledger.json"
SINCE = "2026-12-10"             # 第一份正式的盘后报告
H1, H2, BAR = 20, 60, 0.05
KINDS = ["市场底确认", "主线过热", "趋势转坏", "政策底", "冲击日"]
RECORD = {"市场底确认": "历史：2005 年以来 42 次，60 个交易日后上涨的 76%",
          "主线过热": "历史：2016 年以来，20 个交易日内先跌 5% 的 55%（随机行业 50%）；60 个交易日内出现低 5% 以上价格的 75%（随机行业 65%）",
          "趋势转坏": "历史：2010 年以来平均每年约 1.7 次假警报（60 个交易日内没有再跌 5%）",
          "冲击日": "历史：2010 年以来 59 段，先跌 5% 的 23 段、先涨 5% 的 22 段、都没碰到的 14 段",
          "政策底": "只列涨跌，没有战绩"}
FEW = 10                         # 满期的不到这么多次，不下结论


def pct(x, d=1):
    return "—" if x is None or pd.isna(x) else f"{x * 100:+.{d}f}%"


def r4(x):
    return None if x is None or pd.isna(x) else round(float(x), 4)


# ---------- 找事件：只看每天盘后摘要里写了什么 ----------

def find_events(days: list[dict]) -> list[dict]:
    """days：上线以来的盘后摘要，从早到晚。返回新报出的判断（同一段连续过热只在第一天记一次）。"""
    out, prev = [], None
    for j in days:
        d = j["data_through"]
        if d < SINCE:
            prev = j
            continue
        b, t = j.get("bottom") or {}, j.get("top") or {}
        if b.get("market_bottom_last") == d:
            out.append({"kind": "市场底确认", "date": d})
        pb = b.get("policy_bottom_last")
        if pb and pb >= SINCE and prev is not None and pb != (prev.get("bottom") or {}).get("policy_bottom_last"):
            out.append({"kind": "政策底", "date": pb})
        t2 = t.get("tier2_trend_break") or {}
        if t2.get("new_today") and t2.get("last_signal") == d:
            out.append({"kind": "趋势转坏", "date": d})
        if ((j.get("shock") or {}).get("today") or {}).get("is_shock_day"):
            out.append({"kind": "冲击日", "date": d})
        before = {x["l2"] for x in ((prev or {}).get("top") or {}).get("tier1_mainline_overheat") or []}
        for x in t.get("tier1_mainline_overheat") or []:
            if x["l2"] not in before:
                out.append({"kind": "主线过热", "date": d, "l2": x["l2"], "name": x["name"]})
        prev = j
    return out


def key(e: dict) -> str:
    return "|".join([e["kind"], e["date"], e.get("l2", "")])


# ---------- 对账 ----------

def passage(v: np.ndarray, h: int = H1, bar: float = BAR) -> str | None:
    """v[0] 是报出日。先跌 5% / 先涨 5% / 都没碰到；还没到期又没碰到返回 None。和 top_tiers.first_passage 同一口径。"""
    seg = v[1: h + 1] / v[0] - 1
    dn, up = np.flatnonzero(seg <= -bar), np.flatnonzero(seg >= bar)
    if len(dn) and (not len(up) or dn[0] < up[0]):
        return "先跌 5%"
    if len(up):
        return "先涨 5%"
    return "都没碰到" if len(seg) >= h else None


def broke(v: np.ndarray, h: int = H2, bar: float = BAR) -> bool | None:
    seg = v[1: h + 1] / v[0] - 1
    if (seg <= -bar).any():
        return True
    return False if len(seg) >= h else None


def settle(e: dict, idx: pd.Series, level: pd.Series | None) -> None:
    """补上这一条到现在为止的结果；已经满期记下的不再改。"""
    d = pd.Timestamp(e["date"])
    if d not in idx.index:
        return
    v = idx[d:].to_numpy(dtype=float)
    n = len(v) - 1
    e["days"], e["index_now"] = n, r4(v[-1] / v[0] - 1)
    for h, k in ((H1, "index_r20"), (H2, "index_r60")):
        if e.get(k) is None and n >= h:
            e[k] = r4(v[h] / v[0] - 1)
    if e["kind"] in ("趋势转坏",) and e.get("broke60") is None:
        e["broke60"] = broke(v)
    if e["kind"] == "冲击日" and e.get("passage20") is None:
        e["passage20"] = passage(v)
    if e["kind"] == "主线过热" and level is not None and d in level.index:
        w = level[d:].to_numpy(dtype=float)
        e["ind_now"] = r4(w[-1] / w[0] - 1)
        for h, k in ((H1, "ind_r20"), (H2, "ind_r60")):
            if e.get(k) is None and len(w) - 1 >= h:
                e[k] = r4(w[h] / w[0] - 1)
        if e.get("passage20") is None:
            e["passage20"] = passage(w)
        if e.get("broke60") is None:
            e["broke60"] = broke(w)


def pick_top3(day_rows: pd.DataFrame, names: dict) -> list[dict]:
    """报出当天该行业近 20 日涨幅最大的 3 只（day_rows 已经按第 1 节的个股范围筛过，只含这个行业）。"""
    x = day_rows.dropna(subset=["r20"]).sort_values(["r20", "code"], ascending=[False, True]).head(3)
    return [{"code": r.code, "name": names.get(r.code, r.code), "r20_at_alert": r4(r.r20)} for r in x.itertuples()]


def settle_top3(e: dict, px: pd.DataFrame, idx: pd.Series) -> None:
    """px：这几只股每个有成交的交易日的复权价（code、date、adj、zt）。从第二个交易日收盘算起，记 20 个交易日。"""
    if not e.get("top3") or e.get("top3_done"):
        return
    i0 = idx.index.get_loc(pd.Timestamp(e["date"]))
    if len(idx) - 1 < i0 + 1:
        return                                               # 起算日还没到
    d1 = idx.index[i0 + 1]
    n = min(H1, len(idx) - 1 - (i0 + 1))
    d2 = idx.index[i0 + 1 + n]
    e["top3_start"], e["top3_days"], e["top3_index"] = f"{d1:%Y-%m-%d}", n, r4(idx[d2] / idx[d1] - 1)
    for s in e["top3"]:
        p = px[px["code"] == s["code"]].set_index("date").sort_index()
        a, b = p["adj"][:d1], p["adj"][:d2]                    # 停牌的用停牌前最后的价格
        if not len(a):
            continue
        s["ret"] = r4(b.iloc[-1] / a.iloc[-1] - 1)
        s["vs_index"] = r4(s["ret"] - e["top3_index"])
        note = []
        if d1 not in p.index:
            note.append("起算那天停牌")
        elif bool(p.at[d1, "zt"]):
            note.append("起算那天收盘涨停，买不进")
        if d2 not in p.index and n:
            note.append("期末停牌")
        s["note"] = "；".join(note)
    e["top3_done"] = n >= H1


def mark_revoked(events: list[dict], last: dict) -> None:
    """市场底确认被次日复核撤销：最近一份摘要的确认日列表里已经没有它（只看还在 20 个交易日内的）。"""
    cds = (last.get("bottom") or {}).get("confirm_days")
    for e in events:
        if e["kind"] == "市场底确认" and cds is not None and e.get("days", 0) < 20:
            if e["date"] in cds:
                e.pop("revoked", None)
            else:
                e.setdefault("revoked", last["data_through"])


# ---------- 写出来 ----------

def result(e: dict) -> str:
    """和历史战绩同口径的结果。"""
    left = lambda h: f"未到期，还差 {max(0, h - e.get('days', 0))} 个交易日"
    if e.get("revoked"):
        return f"复核后撤销（{e['revoked']}），不计入统计"
    k = e["kind"]
    if k == "市场底确认":
        return left(H2) if e.get("index_r60") is None else ("涨了，应验" if e["index_r60"] > 0 else "没涨，没应验")
    if k == "主线过热":
        a = f"行业{e['passage20']}" if e.get("passage20") else f"先跌还是先涨 5%：{left(H1)}"
        c = {True: "已出现比报出日低 5% 以上的价格", False: "60 日内没有再低 5%", None: ""}[e.get("broke60")]
        return a + (f"；{c}" if c else "")
    if k == "趋势转坏":
        return {True: "又跌了 5% 以上，是真的", False: "没有再跌 5%，是假警报", None: f"还没再跌 5%，{left(H2)}"}[e.get("broke60")]
    if k == "冲击日":
        return e.get("passage20") or f"先跌还是先涨 5%：{left(H1)}"
    return "只列涨跌"


def title(e: dict) -> str:
    return e["kind"] + (f"·{e['name']}" if e.get("name") else "")


def closed(e: dict) -> bool:
    return e.get("index_r60") is not None


def event_table(rows: list[dict]) -> list[str]:
    L = ["| 报出日 | 判断 | 过了几个交易日 | 中证全指到现在 | 满 20 日 | 满 60 日 | 结果（和历史战绩同口径） |", "|---|---|---|---|---|---|---|"]
    for e in rows:
        ind = lambda k: f"（行业 {pct(e[k])}）" if e["kind"] == "主线过热" and e.get(k) is not None else ""
        cell = lambda a, b: pct(e.get(a)) + ind(b) if e.get(a) is not None else "未到期"
        L.append(f"| {e['date']} | {title(e)} | {e.get('days', 0)} | {pct(e.get('index_now'))}{ind('ind_now')} | "
                 f"{cell('index_r20', 'ind_r20')} | {cell('index_r60', 'ind_r60')} | {result(e)} |")
    return L


def top3_table(rows: list[dict]) -> list[str]:
    L = ["| 报出日 | 行业 | 股票 | 报出时 20 日涨幅 | 起算日 | 过了几个交易日 | 涨跌 | 同期中证全指 | 相差 | 备注 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for e in rows:
        for s in e["top3"]:
            L.append(f"| {e['date']} | {e['name']} | {s['name']} | {pct(s['r20_at_alert'])} | {e.get('top3_start') or '下一个交易日'} | "
                     f"{e.get('top3_days', 0)}{'（满期）' if e.get('top3_done') else ''} | {pct(s.get('ret'))} | {pct(e.get('top3_index'))} | "
                     f"{pct(s.get('vs_index'))} | {s.get('note') or '—'} |")
    return L


def summary_lines(events: list[dict]) -> list[str]:
    L = []
    for k in KINDS:
        ev = [e for e in events if e["kind"] == k and not e.get("revoked")]
        if not ev:
            L.append(f"- {k}：上线以来没有报出过。")
            continue
        if k == "市场底确认":
            z = [e for e in ev if e.get("index_r60") is not None]
            got = f"满 60 日的 {len(z)} 次" + (f"，其中上涨的 {sum(e['index_r60'] > 0 for e in z)} 次" if z else "")
        elif k in ("主线过热", "冲击日"):
            z = [e for e in ev if e.get("passage20")]
            got = f"有结果的 {len(z)} 次" + ("：" + "、".join(f"{w}的 {sum(e['passage20'] == w for e in z)} 次" for w in ("先跌 5%", "先涨 5%", "都没碰到")) if z else "")
        elif k == "趋势转坏":
            z = [e for e in ev if e.get("broke60") is not None]
            got = f"有结果的 {len(z)} 次" + (f"，又跌 5% 以上的 {sum(e['broke60'] for e in z)} 次" if z else "")
        else:
            z = [e for e in ev if e.get("index_r60") is not None]
            got = f"满 60 日的 {len(z)} 次"
        L.append(f"- {k}：上线以来 {len(ev)} 次，{got}。{RECORD[k]}。" + (f"有结果的不到 {FEW} 次，还看不出好坏。" if len(z) < FEW else ""))
    done = [(e, s) for e in events if e.get("top3_done") for s in e["top3"] if s.get("ret") is not None]
    if done:
        r, x = np.mean([s["ret"] for _, s in done]), np.mean([e["top3_index"] for e, _ in done])
        L.append(f"- 主线过热之后的强势股：满 20 日的 {len(done)} 只，平均 {pct(r)}，同期中证全指平均 {pct(x)}，跑赢 {sum(s['vs_index'] > 0 for _, s in done)} 只。"
                 + (f"不到 {FEW * 3} 只，还看不出规律。" if len(done) < FEW * 3 else ""))
    else:
        L.append("- 主线过热之后的强势股：还没有满 20 日的。")
    return L


TOP3_NOTE = "报出当天该行业近 20 日涨幅最大的 3 只股，从第二个交易日收盘算起记 20 个交易日。只记录，不改判定，不是买入建议。"


def render_all(led: dict) -> str:
    ev = led["events"]
    t3 = [e for e in ev if e.get("top3")]
    L = ["# 账本：上线以来的判断和结果", "", f"从 {SINCE} 第一份正式报告起记，数据到 {led['through']}。只记录和对账，不改任何判定；做法见 daily/ledger.py 和判定规则第 10 节。", "",
         "## 汇总", "", *summary_lines(ev), "", "## 逐条", "", *(event_table(ev[::-1]) if ev else ["还没有记录。"]), "",
         "## 主线过热之后的强势股", "", TOP3_NOTE, "", *(top3_table(t3[::-1]) if t3 else ["还没有记录。"])]
    return "\n".join(L) + "\n"


def weekly_lines(led: dict | None, first: str, last: str) -> list[str]:
    """周报用：没到期的、本周到期的列表，加汇总。first、last 是本周第一个和最后一个交易日。"""
    L = ["## 本周判断的对账（账本）", ""]
    if not led:
        return L + ["账本这周没有写出来，对账缺这一节。", ""]
    ev = led["events"]
    L.append(f"周报第 7 节“本周判断的对账”照这一节写，表格和汇总都放进去。账本从 {SINCE} 起记，数据到 {led['through']}；只记录和对账，不改任何判定。")
    if led["through"] < last:
        L.append(f"**账本只更新到 {led['through']}，没跟上本周最后一个交易日 {last}**，报告里写明。")
    new = [title(e) + f"（{e['date'][5:]}）" for e in ev if first <= e["date"] <= last]
    was = led.get("closed_on") or {}
    due = [f"{title(e)}（{e['date'][5:]} 报出，满 {h} 日）" for e in ev for h in (H1, H2) if first <= (was.get(f"{key(e)}|{h}") or "") <= last]
    L += ["", f"- 本周新记：{'、'.join(new) or '无'}", f"- 本周到期：{'、'.join(due) or '无'}", ""]
    show = [e for e in ev if not closed(e) or first <= (was.get(f"{key(e)}|{H2}") or "") <= last]
    L += (event_table(show[::-1]) if show else ["没有还没到期的判断。"]) + [""]
    t3 = [e for e in ev if e.get("top3") and (not e.get("top3_done") or first <= (was.get(f"{key(e)}|top3") or "") <= last)]
    if t3:
        L += [f"主线过热之后的强势股：{TOP3_NOTE}", "", *top3_table(t3[::-1]), ""]
    return L + ["汇总（上线以来）：", "", *summary_lines(ev), ""]


def load() -> dict | None:
    return json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.exists() else None


# ---------- 每天跑 ----------

def stock_rows(events: list[dict]) -> pd.DataFrame:
    """用到的个股数据：从最早一条还没满期的主线过热报出日起，带申万二级行业。"""
    from mainline import membership
    d0 = min(pd.Timestamp(e["date"]) for e in events)
    fl = pd.read_parquet(CACHE / "stock_flags.parquet", columns=["code", "date", "adj", "r20", "zt", "in_universe"], filters=[("date", ">=", d0)])
    fl = fl.sort_values("date")
    return pd.merge_asof(fl, membership(), left_on="date", right_on="start_date", by="code", direction="backward")


def update(day: pd.Timestamp) -> dict:
    from states import read_index
    days = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("????-??-??_close.json")) if p.name[:10] <= f"{day:%Y-%m-%d}"]
    days = [j for j in days if j.get("data_through") == j.get("date")]
    old = load() or {}
    have = {key(e): e for e in old.get("events", [])}
    events = sorted((have.get(key(e), e) for e in find_events(days)), key=lambda e: (e["date"], KINDS.index(e["kind"]), e.get("l2", "")))
    # 以前记过、现在的摘要里找不到了的（比如当天摘要重跑后改了判断）：留着，注明
    found = {key(e) for e in events}
    events += [e | {"revoked": e.get("revoked") or f"{day:%Y-%m-%d}"} for k, e in have.items() if k not in found]
    events.sort(key=lambda e: (e["date"], KINDS.index(e["kind"]), e.get("l2", "")))
    m = pd.read_parquet(CACHE / "market_daily.parquet", columns=["amount"])
    idx = read_index("000985")
    idx = idx[idx.index.isin(m.index) & (idx.index <= day)]
    hot = [e for e in events if e["kind"] == "主线过热"]
    lv = {}
    if hot:
        ml = pd.read_parquet(CACHE / "mainline_daily.parquet", columns=["date", "l2", "level"])
        lv = {k: g.set_index("date")["level"].sort_index()[:day] for k, g in ml[ml["l2"].isin({e["l2"] for e in hot})].groupby("l2")}
    for e in events:
        settle(e, idx, lv.get(e.get("l2")))
    todo = [e for e in hot if not e.get("top3_done")]
    if todo:
        fl = stock_rows(todo)
        fl = fl[fl["date"] <= day]
        nm = pd.read_parquet(CACHE / "names.parquet")
        nm = dict(zip(nm["code"].astype(str), nm["name"].astype(str)))
        for e in todo:
            if not e.get("top3"):
                e["top3"] = pick_top3(fl[(fl["date"] == pd.Timestamp(e["date"])) & (fl["l2"] == e["l2"]) & fl["in_universe"]], nm)
            settle_top3(e, fl[fl["code"].isin([s["code"] for s in e["top3"]])], idx)
    if days:
        mark_revoked(events, days[-1])
    # 到期日：第一次看到满 20、60 日的那个交易日（周报列“本周到期”用）
    done = dict(old.get("closed_on") or {})
    for e in events:
        i0 = idx.index.get_loc(pd.Timestamp(e["date"])) if pd.Timestamp(e["date"]) in idx.index else None
        for h, ok in ((H1, e.get("index_r20") is not None), (H2, closed(e))):
            if ok and i0 is not None:
                done.setdefault(f"{key(e)}|{h}", f"{idx.index[i0 + h]:%Y-%m-%d}")
        if e.get("top3_done"):
            done.setdefault(f"{key(e)}|top3", f"{idx.index[i0 + 1 + H1]:%Y-%m-%d}")
    led = {"since": SINCE, "through": f"{idx.index[-1]:%Y-%m-%d}", "events": events, "closed_on": done}
    LEDGER.write_text(json.dumps(led, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "ledger.md").write_text(render_all(led), encoding="utf-8")
    return led


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    a = ap.parse_args()
    update(pd.Timestamp(a.date))
    print((OUT / "ledger.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
