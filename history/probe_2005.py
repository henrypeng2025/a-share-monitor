"""2005–2009 年数据检查：看免费数据够不够把市场底、顶部两档提示往前多检验一段（2005–2009）。

只读公开市场数据，只输出统计数字（行数、起止日期、覆盖比例、每天有数据的只数），不输出行情本身。
原始数据不落盘、不进公开仓库。

检查的内容
  1. 中证全指 000985（中证官网）：2005–2009 年有没有、缺不缺交易日。中证1000、沪深300 一起看。
  2. 个股日线（新浪）：2010 年以前上市的全部股票，含已退市的。
     每天“应有只数”（按交易所的上市、退市日期算）和“实有只数”对照；新浪没有数据的退市股有多少、什么时候退市。
     几个已知大涨大跌日的跌停、涨停家数，用来和当时的公开报道对照。
  3. 抽样 150 只：流通股本、复权因子在 2005–2008 年有没有。
  4. 申万二级行业指数从哪年开始有；申万行业归属历史从哪年开始。
  5. 融资融券最早哪天（预期 2010-03-31，两融那天才开通）。

用法：python history/probe_2005.py            （在 GitHub 或 Windows 电脑上都能跑，约 30–60 分钟）
      python history/probe_2005.py --limit 50 （只取 50 只股票，先试一下程序通不通）
输出：results/history/probe_2005.md、probe_2005.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import UA, bj_now, clean, log, retry  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "history"
A, B = pd.Timestamp("2005-01-01"), pd.Timestamp("2009-12-31")
VERSION = "probe-2005 v1 (2026-12-11)"
# 已知的大涨大跌日（只用来核对数据有没有大面积缺失，数字和当时的公开报道对照）
EVENTS = {
    "2007-02-27": "大跌",
    "2007-05-30": "印花税上调后大跌",
    "2007-06-04": "再次大跌",
    "2008-04-24": "印花税下调后大涨",
    "2008-09-19": "三项救市措施后大涨",
    "2009-08-31": "大跌",
}


# ---------------------------------------------------------------- 股票范围（含上市、退市日期）


def _col(df: pd.DataFrame, *keys: str) -> str:
    for c in df.columns:
        if all(k in str(c) for k in keys):
            return c
    raise KeyError(f"找不到列 {keys}：{list(df.columns)[:12]}")


def universe(fails: list) -> pd.DataFrame:
    """2010 年以前上市的沪深 A 股，含已退市。列：code、sym、delisted、list_date、delist_date。"""
    import akshare as ak
    rows: dict[str, dict] = {}
    # 现有股票的上市日期
    for name, fn, kw, keys in (
        ("上交所主板", ak.stock_info_sh_name_code, {"symbol": "主板A股"}, ("代码",)),
        ("深交所", ak.stock_info_sz_name_code, {"symbol": "A股列表"}, ("A股代码",)),
    ):
        try:
            df = retry(lambda: fn(**kw))
            cc = _col(df, *keys)
            dc = _col(df, "上市日期")
            for c, d in zip(df[cc].astype(str), pd.to_datetime(df[dc], errors="coerce")):
                c = c.strip().zfill(6)
                rows[c] = {"code": c, "delisted": False, "list_date": d, "delist_date": pd.NaT}
        except Exception as e:  # noqa: BLE001
            fails.append(f"{name}上市日期：{clean(e)}")
    # 退市股票
    for name, fn, kw in (("上交所退市", ak.stock_info_sh_delist, {"symbol": "全部"}),
                         ("深交所退市", ak.stock_info_sz_delist, {"symbol": "终止上市公司"})):
        try:
            df = retry(lambda: fn(**kw))
            cc = _col(df, "代码")
            lc = _col(df, "上市日期")
            xc = next(c for c in df.columns if ("终止" in str(c) or "暂停" in str(c)) and "日期" in str(c))
            for c, l, x in zip(df[cc].astype(str), pd.to_datetime(df[lc], errors="coerce"),
                               pd.to_datetime(df[xc], errors="coerce")):
                c = c.strip().zfill(6)
                if c not in rows or rows[c]["delisted"]:
                    rows[c] = {"code": c, "delisted": True, "list_date": l, "delist_date": x}
            if name == "上交所退市" and len(df) >= 500:
                fails.append("上交所退市名单正好 500 条以上，可能被分页截断")
        except Exception as e:  # noqa: BLE001
            fails.append(f"{name}名单：{clean(e)}")
    u = pd.DataFrame(rows.values())
    if u.empty:
        raise RuntimeError("股票范围一个也没取到")
    u = u[u["code"].str.match(r"^(60|00)\d{4}$|^300\d{3}$")].copy()        # 2010 年以前只有沪深主板、中小板、创业板
    # 上市日期取不到的，按代码粗略保留（2010 年以前：600/601、000/001、002 前 400 只、300 前 60 只）
    def old_by_code(c: str) -> bool:
        n = int(c)
        return (600000 <= n < 602000) or (0 <= n < 2000) or (2000 <= n < 2400) or (300000 < n <= 300060)
    keep = (u["list_date"] <= B) | (u["list_date"].isna() & u["code"].map(old_by_code))
    keep &= ~(u["delisted"] & (u["delist_date"] < A - pd.Timedelta(days=365)))   # 2004 年以前就退市的不要
    u = u[keep].copy()
    u["sym"] = u["code"].map(lambda c: ("sh" if c[0] == "6" else "sz") + c)
    return u.sort_values("code").reset_index(drop=True)


# ---------------------------------------------------------------- 新浪日线


def fetch_hist(sym: str):
    """新浪不复权日线（只留 2004-07 至 2009 年）。返回 (日线, 第一天, 最后一天)；None = 新浪没有这只股票。"""
    import requests
    from akshare.stock.quote import stock_zh_a_sina as m
    from common import _js
    r = requests.get(m.zh_sina_a_stock_hist_url.format(sym), headers=UA, timeout=30)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    if "=" not in r.text:
        return None
    raw = r.text.split("=")[1].split(";")[0].replace('"', "")
    df = pd.DataFrame(_js().call("d", raw))
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    for c in ("close", "amount", "volume"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df = df.dropna(subset=["date"]).drop_duplicates("date").sort_values("date")
    first, last = df["date"].min(), df["date"].max()
    keep = df[(df["date"] >= A - pd.Timedelta(days=180)) & (df["date"] <= B)][["date", "close", "amount", "volume"]]
    return keep, first, last


def fetch_fields(sym: str) -> dict:
    """抽样用：流通股本变动记录、后复权因子最早的日期。"""
    import akshare as ak
    import requests
    from akshare.stock.quote import stock_zh_a_sina as m
    out = {"float_first": None, "float_n_2005_2008": 0, "hfq_first": None, "hfq_n_2005_2008": 0}
    try:
        t = requests.get(m.zh_sina_a_stock_amount_url.format(sym, sym), headers=UA, timeout=30).text
        if "[" in t:
            sh = pd.DataFrame(m.jsonish.loads(t[t.find("["): t.rfind("]") + 1]), columns=["date", "amount"])
            d = pd.to_datetime(sh["date"], errors="coerce").dropna()
            if len(d):
                out["float_first"] = str(d.min().date())
                out["float_n_2005_2008"] = int(((d >= A) & (d < pd.Timestamp("2009-01-01"))).sum())
    except Exception as e:  # noqa: BLE001
        out["float_err"] = clean(e, 80)
    try:
        f = ak.stock_zh_a_hist_sina(symbol=sym, adjust="hfq-factor")
        d = pd.to_datetime(f["date"], errors="coerce").dropna()
        if len(d):
            out["hfq_first"] = str(d.min().date())
            out["hfq_n_2005_2008"] = int(((d >= A) & (d < pd.Timestamp("2009-01-01"))).sum())
    except Exception as e:  # noqa: BLE001
        out["hfq_err"] = clean(e, 80)
    return out


# ---------------------------------------------------------------- 其他数据


def check_index(ak, cal: pd.DatetimeIndex, fails: list) -> dict:
    out = {}
    for code in ("000985", "000852", "000300"):
        try:
            df = retry(lambda: ak.index_hist_csindex(symbol=code, start_date="20050101", end_date="20100105"))
            d = pd.to_datetime(df[_col(df, "日期")], errors="coerce").dropna()
            d = d[(d >= A) & (d <= B)]
            miss = cal.difference(pd.DatetimeIndex(d))
            close = pd.to_numeric(df[_col(df, "收盘")], errors="coerce")
            out[code] = {"rows": int(len(d)), "first": str(d.min().date()) if len(d) else None,
                         "last": str(d.max().date()) if len(d) else None, "missing_days": int(len(miss)),
                         "missing_sample": [str(x.date()) for x in miss[:8]],
                         "first_close": round(float(close.iloc[0]), 2) if len(close) else None}
        except Exception as e:  # noqa: BLE001
            fails.append(f"中证官网 {code}：{clean(e)}")
        time.sleep(1)
    try:
        df = retry(lambda: ak.index_zh_daily_tx(symbol="sh000001"))
        d = pd.to_datetime(df["date"], errors="coerce")
        out["sh000001_tx"] = {"rows_2005_2009": int(((d >= A) & (d <= B)).sum())}
    except Exception as e:  # noqa: BLE001
        fails.append(f"腾讯 上证指数：{clean(e)}")
    return out


def check_sw(ak, fails: list) -> dict:
    out = {}
    try:
        lst = retry(lambda: ak.index_spot_sw(symbol="二级行业"))
        codes = lst[_col(lst, "代码")].astype(str).tolist()
        firsts = {}
        for c in codes:
            try:
                df = retry(lambda: ak.index_hist_sw(symbol=c, period="day"))
                firsts[c] = pd.to_datetime(df[_col(df, "日期")], errors="coerce").min()
            except Exception as e:  # noqa: BLE001
                fails.append(f"申万 {c}：{clean(e, 80)}")
            time.sleep(0.5)
        s = pd.Series(firsts).dropna()
        out["l2"] = {"n": len(codes), "got": int(len(s)),
                     "from_2005_or_earlier": int((s <= pd.Timestamp("2005-01-31")).sum()),
                     "from_2009_or_earlier": int((s <= B).sum()),
                     "first_year_counts": {str(k): int(v) for k, v in s.dt.year.value_counts().sort_index().items()}}
    except Exception as e:  # noqa: BLE001
        fails.append(f"申万二级列表：{clean(e)}")
    try:
        h = retry(ak.stock_industry_clf_hist_sw)
        st = pd.to_datetime(h["start_date"], errors="coerce")
        first = st.groupby(h["symbol"].astype(str)).min()
        out["member_hist"] = {"rows": int(len(h)), "stocks": int(len(first)),
                              "earliest": str(st.min().date()) if st.notna().any() else None,
                              "stocks_with_record_by_2005": int((first <= pd.Timestamp("2005-01-31")).sum()),
                              "stocks_with_record_by_2009": int((first <= B).sum())}
    except Exception as e:  # noqa: BLE001
        fails.append(f"申万行业归属历史：{clean(e)}")
    return out


def check_margin(ak, fails: list) -> dict:
    try:
        df = retry(lambda: ak.stock_margin_sse(start_date="20050101", end_date="20100630"))
        d = pd.to_datetime(df[_col(df, "日期")].astype(str), errors="coerce").dropna()
        return {"sse_first": str(d.min().date()) if len(d) else None, "rows_to_2010_06": int(len(d))}
    except Exception as e:  # noqa: BLE001
        fails.append(f"上交所融资融券：{clean(e)}")
        return {}


# ---------------------------------------------------------------- 主程序


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 只股票（试跑用）")
    ap.add_argument("--sample", type=int, default=150, help="抽查流通股本、复权因子的只数")
    a = ap.parse_args()
    import akshare as ak
    t0 = time.time()
    fails: list[str] = []
    cal = pd.DatetimeIndex(pd.to_datetime(retry(ak.calendar_trade_date_hist_sina)["trade_date"]))
    cal = cal[(cal >= A) & (cal <= B)]
    log(f"交易日 {len(cal)} 天")

    u = universe(fails)
    if a.limit:
        u = u.sample(min(a.limit, len(u)), random_state=1).sort_values("code")
    log(f"股票范围 {len(u)} 只（退市 {int(u['delisted'].sum())}）")
    rng = random.Random(20261211)
    pool = u.loc[~u["delisted"] & (u["list_date"] < A), "code"].tolist() or u["code"].tolist()
    sample = set(rng.sample(pool, min(a.sample, len(pool))))

    per_day = pd.DataFrame(0, index=cal, columns=["rows", "amount_ok", "down95", "up95", "down5"])
    meta, fields = [], []
    for i, r in enumerate(u.itertuples(), 1):
        rec = {"code": r.code, "delisted": bool(r.delisted),
               "list_date": r.list_date, "delist_date": r.delist_date, "status": "ok"}
        got = None
        try:
            got = retry(lambda: fetch_hist(r.sym), tries=3, wait=5)
        except Exception as e:  # noqa: BLE001
            rec["status"] = "fail"
            fails.append(f"{r.code}：{clean(e, 80)}")
        if got is None:
            rec["status"] = rec["status"] if rec["status"] == "fail" else "none"
        else:
            df, rec["first"], rec["last"] = got
            ret = df["close"] / df["close"].shift(1) - 1
            df = df.assign(ret=ret).iloc[1:]
            df = df[(df["date"] >= A) & (df["date"] <= B)].set_index("date")
            df = df[df.index.isin(cal)]
            per_day.loc[df.index, "rows"] += 1
            per_day.loc[df.index[df["amount"] > 0], "amount_ok"] += 1
            per_day.loc[df.index[df["ret"] <= -0.095], "down95"] += 1
            per_day.loc[df.index[df["ret"] >= 0.095], "up95"] += 1
            per_day.loc[df.index[df["ret"] <= -0.05], "down5"] += 1
            rec["rows_2005_2009"] = int(len(df))
            if r.code in sample:
                fields.append({"code": r.code, **fetch_fields(r.sym)})
        meta.append(rec)
        if i % 100 == 0:
            log(f"{i}/{len(u)}，用时 {(time.time() - t0) / 60:.0f} 分钟")
        time.sleep(0.3)
    meta = pd.DataFrame(meta)

    # 每天应有只数：现有股票按交易所上市日期（取不到就用新浪第一天），退市股票按上市、退市日期
    ld = meta["list_date"].where(meta["list_date"].notna(), meta.get("first"))
    xd = meta["delist_date"].where(meta["delisted"], pd.NaT)
    expected = pd.Series([int(((ld <= d) & (xd.isna() | (xd > d))).sum()) for d in cal], index=cal)
    nodata = meta["status"].isin(["none", "fail"])
    missing = pd.Series([int((nodata & (ld <= d) & (xd.isna() | (xd > d))).sum()) for d in cal], index=cal)
    per_day["expected"], per_day["no_source"] = expected, missing

    rep = {"version": VERSION, "run_bj": bj_now().strftime("%Y-%m-%d %H:%M"), "minutes": round((time.time() - t0) / 60, 1),
           "trade_days": len(cal), "universe": int(len(u)), "delisted": int(u["delisted"].sum()),
           "list_date_missing": int(u["list_date"].isna().sum()), "fails": fails}
    rep["stocks"] = {"ok": int((meta["status"] == "ok").sum()), "none": int((meta["status"] == "none").sum()),
                     "fail": int((meta["status"] == "fail").sum())}
    nd = meta[nodata & meta["delisted"]]
    rep["no_data_delisted_by_year"] = {str(int(k)): int(v) for k, v in
                                       nd["delist_date"].dt.year.value_counts().sort_index().items() if pd.notna(k)}
    rep["no_data_current"] = int((nodata & ~meta["delisted"]).sum())
    dl = meta[(meta["status"] == "ok") & meta["delisted"] & meta["delist_date"].notna()].copy()
    if len(dl):
        gap = (dl["delist_date"] - pd.to_datetime(dl["last"])).dt.days
        rep["delisted_with_data"] = {"n": int(len(dl)), "last_within_60d_of_delist": int((gap <= 60).sum()),
                                     "gap_days_median": float(gap.median())}
    yr = per_day.groupby(per_day.index.year)
    rep["by_year"] = {str(y): {"days": int(len(g)), "expected_avg": round(float(g["expected"].mean())),
                               "rows_avg": round(float(g["rows"].mean())), "rows_min": int(g["rows"].min()),
                               "no_source_avg": round(float(g["no_source"].mean()), 1),
                               "no_source_share": round(float((g["no_source"] / g["expected"]).mean()), 4),
                               "traded_share": round(float((g["rows"] / g["expected"]).mean()), 3)}
                      for y, g in yr}
    rep["events"] = {d: {"note": n, **{k: int(per_day.loc[pd.Timestamp(d), k]) for k in
                                         ("expected", "rows", "down95", "up95", "down5")}}
                     for d, n in EVENTS.items() if pd.Timestamp(d) in per_day.index}
    low = per_day[per_day["rows"] < per_day["expected"] * 0.6]
    rep["low_days"] = {"n": int(len(low)), "sample": [f"{d.date()} {int(x.rows)}/{int(x.expected)}" for d, x in low.head(10).iterrows()]}
    if fields:
        f = pd.DataFrame(fields)
        rep["fields_sample"] = {"n": int(len(f)),
                                "float_has_2005_2008": int((f["float_n_2005_2008"] > 0).sum()),
                                "float_first_before_2005": int((pd.to_datetime(f["float_first"]) < A).sum()),
                                "hfq_has_2005_2008": int((f["hfq_n_2005_2008"] > 0).sum()),
                                "hfq_first_before_2005": int((pd.to_datetime(f["hfq_first"]) < A).sum()),
                                "errors": int(f.filter(like="_err").notna().any(axis=1).sum()) if f.filter(like="_err").shape[1] else 0}
    log("指数、申万、两融")
    rep["index"] = check_index(ak, cal, fails)
    rep["sw"] = check_sw(ak, fails)
    rep["margin"] = check_margin(ak, fails)
    rep["minutes"] = round((time.time() - t0) / 60, 1)
    write(rep)


def write(rep: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe_2005.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    L = ["# 2005–2009 年数据检查", "", f"- 程序：{rep['version']}；运行于北京时间 {rep['run_bj']}，用时 {rep['minutes']} 分钟",
         "- 只含统计数字，不含行情数据本身。", "",
         "## 个股日线（新浪）", "",
         f"- 2010 年以前上市的股票 {rep['universe']} 只（其中已退市 {rep['delisted']}，上市日期取不到 {rep['list_date_missing']}）",
         f"- 新浪有数据 {rep['stocks']['ok']}，没有数据 {rep['stocks']['none']}，下载失败 {rep['stocks']['fail']}",
         f"- 没有数据的退市股，按退市年份：{rep['no_data_delisted_by_year'] or '无'}；没有数据的现有股票：{rep['no_data_current']}"]
    if "delisted_with_data" in rep:
        x = rep["delisted_with_data"]
        L.append(f"- 有数据的退市股 {x['n']} 只，最后一天在退市日前 60 天内的 {x['last_within_60d_of_delist']} 只（中位数相差 {x['gap_days_median']:.0f} 天）")
    L += ["", "| 年 | 交易日 | 应有只数（平均） | 有成交的只数（平均） | 最少 | 新浪缺的（平均） | 缺的比例 | 有成交的比例 |",
          "|---|---|---|---|---|---|---|---|"]
    for y, v in rep["by_year"].items():
        L.append(f"| {y} | {v['days']} | {v['expected_avg']} | {v['rows_avg']} | {v['rows_min']} | {v['no_source_avg']} | "
                 f"{v['no_source_share']:.1%} | {v['traded_share']:.0%} |")
    L += ["", "“有成交的比例”低于 100% 的部分主要是停牌（2005–2006 年股权分置改革期间停牌很多）。", "",
          f"只数不到应有六成的日子：{rep['low_days']['n']} 天 {rep['low_days']['sample']}", "",
          "### 已知大涨大跌日核对", "", "| 日期 | 说明 | 应有 | 有数据 | 跌 ≥ 9.5% | 涨 ≥ 9.5% | 跌 ≥ 5% |", "|---|---|---|---|---|---|---|"]
    for d, v in rep["events"].items():
        L.append(f"| {d} | {v['note']} | {v['expected']} | {v['rows']} | {v['down95']} | {v['up95']} | {v['down5']} |")
    if "fields_sample" in rep:
        f = rep["fields_sample"]
        L += ["", f"### 抽样 {f['n']} 只（2005 年以前上市、现在还在的）", "",
              f"- 流通股本：2005–2008 年有变动记录的 {f['float_has_2005_2008']} 只，记录从 2005 年以前开始的 {f['float_first_before_2005']} 只",
              f"- 后复权因子：2005–2008 年有记录的 {f['hfq_has_2005_2008']} 只，从 2005 年以前开始的 {f['hfq_first_before_2005']} 只",
              f"- 取数出错的 {f['errors']} 只"]
    L += ["", "## 指数", "", "| 指数 | 2005–2009 行数 | 起 | 止 | 缺的交易日 | 第一天收盘 |", "|---|---|---|---|---|---|"]
    for k, v in rep["index"].items():
        if "rows" in v:
            L.append(f"| {k} | {v['rows']} | {v['first']} | {v['last']} | {v['missing_days']} {v['missing_sample']} | {v['first_close']} |")
        else:
            L.append(f"| {k} | {v} |  |  |  |  |")
    L += ["", "## 申万行业", "", f"```\n{json.dumps(rep['sw'], ensure_ascii=False, indent=1)}\n```", "",
          "## 融资融券", "", f"{rep['margin'] or '没取到'}", "", "## 取数失败", ""]
    L += [f"- {x}" for x in rep["fails"][:60]] or ["- 无"]
    (OUT / "probe_2005.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"写入 {OUT / 'probe_2005.md'}")


if __name__ == "__main__":
    main()
