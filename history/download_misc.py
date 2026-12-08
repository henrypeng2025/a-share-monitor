"""下载个股日线以外的历史数据。每个 part 单独跑，写到 data/cache/misc_<part>.parquet。

用法：python history/download_misc.py --part index|sw|margin|fx|etf|ths
  index   主要指数：中证指数官网（收盘价，2005 年起）+ 腾讯（带成交量）
  sw      申万一级、二级行业指数日线 + 个股行业归属变动记录
  margin  两融：金十（2010 年起，沪深分开）+ 上交所官网
  fx      离岸人民币（新浪外汇）、在岸人民币（Yahoo）、回购定盘利率、Shibor、人民币中间价
  etf     上交所 ETF 份额，2015-07 起逐个交易日
  ths     同花顺概念指数日线，2015 年起
每个数据集都附一份说明（行数、列名、日期范围、失败项），写到 data/cache/misc_<part>_log.json。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, UA, bj_now, clean, log, retry, write_parquet  # noqa: E402

TODAY = bj_now().strftime("%Y%m%d")
TEST = int(__import__("os").environ.get("LIMIT", "0") or 0) > 0      # 试跑：只取一小段


def _stack(frames: dict[str, pd.DataFrame], key: str) -> pd.DataFrame:
    out = []
    for k, df in frames.items():
        if df is None or not len(df):
            continue
        df = df.copy()
        df.insert(0, key, k)
        out.append(df)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def part_index(ak, fails):
    cs, tx = {}, {}
    for code in ("000985", "000300", "000016", "000905", "000852", "932000", "000688", "399006", "000001"):
        try:
            cs[code] = retry(lambda: ak.index_hist_csindex(symbol=code, start_date="20050101", end_date=TODAY))
        except Exception as e:  # noqa: BLE001
            fails.append(f"中证官网 {code}：{clean(e)}")
        time.sleep(1)
    for sym in ("sh000985", "sh000300", "sh000016", "sh000905", "sh000852", "sz399006", "sh000688", "sh000001", "sz399001"):
        try:
            tx[sym] = retry(lambda: ak.index_zh_daily_tx(symbol=sym))
        except Exception as e:  # noqa: BLE001
            fails.append(f"腾讯 {sym}：{clean(e)}")
        time.sleep(1)
    return {"index_csindex": _stack(cs, "index"), "index_tx": _stack(tx, "index")}


def part_sw(ak, fails):
    lists = {}
    for lvl in ("一级行业", "二级行业"):
        try:
            lists[lvl] = retry(lambda: ak.index_spot_sw(symbol=lvl))
        except Exception as e:  # noqa: BLE001
            fails.append(f"申万{lvl}列表：{clean(e)}")
    codes = []
    for lvl, df in lists.items():
        c = next((x for x in df.columns if "代码" in str(x)), None)
        if c:
            codes += [(lvl, str(v)) for v in df[c]]
    hist = {}
    for lvl, code in (codes[:5] if TEST else codes):
        try:
            df = retry(lambda: ak.index_hist_sw(symbol=code, period="day"))
            df.insert(0, "level", lvl)
            hist[code] = df
        except Exception as e:  # noqa: BLE001
            fails.append(f"申万 {code}：{clean(e)}")
        time.sleep(0.6)
    out = {"sw_index": _stack(hist, "sw_code"), "sw_list": _stack(lists, "level")}
    try:
        out["sw_member_hist"] = retry(ak.stock_industry_clf_hist_sw)
    except Exception as e:  # noqa: BLE001
        fails.append(f"申万个股行业变动：{clean(e)}")
    return out


def part_margin(ak, fails):
    out = {}
    for name, fn in (("margin_sh_jin10", ak.stock_margin_sse_js), ("margin_sz_jin10", ak.stock_margin_szse_js)):
        try:
            out[name] = retry(fn)
        except Exception as e:  # noqa: BLE001
            fails.append(f"{name}：{clean(e)}")
    # 上交所官网一次最多 2000 行，分段取
    parts = []
    for a, b in (("20100101", "20171231"), ("20180101", TODAY)):
        try:
            parts.append(retry(lambda: ak.stock_margin_sse(start_date=a, end_date=b)))
        except Exception as e:  # noqa: BLE001
            fails.append(f"上交所两融 {a}-{b}：{clean(e)}")
        time.sleep(1)
    if parts:
        out["margin_sh_sse"] = pd.concat(parts, ignore_index=True).drop_duplicates()
    # 深市：金十的数据更新慢，最后一天之后用深交所逐日补
    try:
        last = pd.to_datetime(out["margin_sz_jin10"]["日期"]).max() if "margin_sz_jin10" in out else pd.Timestamp("2026-01-01")
        cal = retry(ak.calendar_trade_date_hist_sina)
        days = [d.strftime("%Y%m%d") for d in pd.to_datetime(cal["trade_date"]) if last < d <= pd.Timestamp(TODAY)]
        rows = []
        for d in days:
            try:
                x = ak.stock_margin_szse(date=d)
                if x is not None and len(x):
                    x.insert(0, "日期", d)
                    rows.append(x)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
        if rows:
            out["margin_sz_szse"] = pd.concat(rows, ignore_index=True)
    except Exception as e:  # noqa: BLE001
        fails.append(f"深交所两融逐日补：{clean(e)}")
    return out


def part_fx(ak, fails):
    import requests
    out = {}
    try:
        url = ("https://vip.stock.finance.sina.com.cn/forex/api/jsonp.php/var%20_fx_susdcnh=/"
               "NewForexService.getDayKLine?symbol=fx_susdcnh")
        t = retry(lambda: requests.get(url, headers={**UA, "Referer": "https://finance.sina.com.cn/"}, timeout=30).text)
        body = t[t.find('("') + 2: t.rfind('")')]
        rows = [x.split(",") for x in body.split("|") if x.count(",") >= 4]
        df = pd.DataFrame(rows).iloc[:, :5]
        df.columns = ["date", "open", "low", "high", "close"]       # 新浪外汇日线的列序，第 3 步核对
        out["cnh_sina"] = df
    except Exception as e:  # noqa: BLE001
        fails.append(f"新浪离岸人民币：{clean(e)}")
    try:
        import yfinance as yf
        df = yf.Ticker("CNY=X").history(period="max", interval="1d", auto_adjust=False).reset_index()
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
        out["cny_yahoo"] = df[["Date", "Open", "High", "Low", "Close"]]
    except Exception as e:  # noqa: BLE001
        fails.append(f"Yahoo 在岸人民币：{clean(e)}")
    # 回购定盘利率（FR007、FDR007 等）：查询接口一次只给近 3 年，更早的按月取
    try:
        months = pd.date_range("2014-12-01", "2024-01-01", freq="MS")
        rows = []
        for a in months:
            b = min(a + pd.offsets.MonthEnd(0), pd.Timestamp("2024-01-31"))
            try:
                x = ak.interest_rate_repo_hist_cm(start_date=a.strftime("%Y%m%d"), end_date=b.strftime("%Y%m%d"))
                if x is not None and len(x):
                    rows.append(x)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.6)
        if rows:
            out["repo_fixing_old"] = pd.concat(rows, ignore_index=True)
        else:
            fails.append("回购定盘利率 2014–2023：一个月也没取到")
    except Exception as e:  # noqa: BLE001
        fails.append(f"回购定盘利率 2014–2023：{clean(e)}")
    for name, fn in (("repo_fixing", lambda: ak.interest_rate_repo_query_cm(symbol="回购定盘利率")),
                     ("shibor_jin10", ak.interest_rate_shibor_js),
                     ("cny_central_parity", ak.fx_central_parity_safe)):
        try:
            out[name] = retry(fn)
        except Exception as e:  # noqa: BLE001
            fails.append(f"{name}：{clean(e)}")
    return out


def part_etf(ak, fails):
    cal = retry(ak.calendar_trade_date_hist_sina)
    days = [d.strftime("%Y%m%d") for d in pd.to_datetime(cal["trade_date"]) if "20150701" <= d.strftime("%Y%m%d") <= TODAY]
    if TEST:
        days = days[-15:]
    frames, miss = [], []
    t0 = time.time()
    for i, d in enumerate(days, 1):
        try:
            df = ak.fund_etf_scale_sse(date=d)
            if df is not None and len(df):
                frames.append(df)
            else:
                miss.append(d)
        except Exception:  # noqa: BLE001
            miss.append(d)
        time.sleep(0.5)
        if i % 200 == 0:
            log(f"ETF 份额 {i}/{len(days)}，{(time.time() - t0) / 60:.1f} 分钟")
    if miss:
        fails.append(f"上交所 ETF 份额缺 {len(miss)} 天：{', '.join(miss[:30])}{' …' if len(miss) > 30 else ''}")
    return {"etf_sse_shares": pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()}


def part_ths(ak, fails):
    import requests
    from bs4 import BeautifulSoup
    from akshare.stock.board import stock_board_concept_ths as m
    code_map = retry(m._get_stock_board_concept_name_ths)
    js = m.py_mini_racer.MiniRacer()
    js.eval(m._get_file_content_ths("ths.js"))
    items = list(code_map.items())[:6] if TEST else list(code_map.items())
    frames = []
    t0 = time.time()
    for i, (name, code) in enumerate(items, 1):
        try:
            r = requests.get(f"https://q.10jqka.com.cn/gn/detail/code/{code}/", headers=UA, timeout=30)
            inner = BeautifulSoup(r.text, "lxml").find("input", attrs={"id": "clid"})["value"]
            h = {**UA, "Referer": "http://q.10jqka.com.cn", "Cookie": f"v={js.call('v')}"}
            rows = []
            for y in range(2015, bj_now().year + 1):
                t = requests.get(f"https://d.10jqka.com.cn/v4/line/bk_{inner}/01/{y}.js", headers=h, timeout=30).text
                mm = re.search(r'"data":"([^"]*)"', t)
                if mm and mm.group(1):
                    rows += [x.split(",") for x in mm.group(1).split(";") if x]
                time.sleep(0.25)
            if rows:
                df = pd.DataFrame([r[:7] for r in rows], columns=["date", "open", "high", "low", "close", "volume", "amount"])
                df.insert(0, "concept", name)
                df.insert(1, "ths_code", code)
                frames.append(df)
        except Exception as e:  # noqa: BLE001
            fails.append(f"同花顺 {name}：{clean(e, 80)}")
        time.sleep(0.5)
        if i % 25 == 0:
            log(f"同花顺概念 {i}/{len(items)}，{(time.time() - t0) / 60:.1f} 分钟")
    return {"ths_concept": pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()}


PARTS = {"index": part_index, "sw": part_sw, "margin": part_margin, "fx": part_fx, "etf": part_etf, "ths": part_ths}


def describe(df: pd.DataFrame) -> dict:
    d = {"rows": int(len(df)), "columns": [str(c) for c in df.columns]}
    for c in df.columns:
        if str(c).lower() in ("date", "日期", "信用交易日期", "统计日期", "计入日期", "trade_date"):
            s = pd.to_datetime(df[c].astype(str), errors="coerce", format="mixed").dropna()
            if len(s):
                d["first"], d["last"] = f"{s.min():%Y-%m-%d}", f"{s.max():%Y-%m-%d}"
            break
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=list(PARTS))
    a = ap.parse_args()
    import akshare as ak
    fails: list[str] = []
    t0 = time.time()
    try:
        out = PARTS[a.part](ak, fails)
    except Exception as e:  # noqa: BLE001
        out = {}
        fails.append(f"整体失败：{clean(e)}")
    info = {}
    for name, df in out.items():
        if df is None or not len(df):
            info[name] = {"rows": 0}
            continue
        df = df.copy()
        df.columns = [str(c) for c in df.columns]
        for c in df.columns:                       # parquet 不接受混合类型的列
            if df[c].dtype == object:
                df[c] = df[c].astype(str)
        write_parquet(df, CACHE / f"misc_{name}.parquet")
        info[name] = describe(df)
    log_obj = {"part": a.part, "minutes": round((time.time() - t0) / 60, 1), "datasets": info, "fails": fails}
    (CACHE / f"misc_{a.part}_log.json").write_text(json.dumps(log_obj, ensure_ascii=False, indent=1), encoding="utf-8")
    log(json.dumps(log_obj, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
