"""每天运行的数据采集：只取公开行情，原始数据只进 Actions 缓存（data/cache/），不进公开仓库。

- 全市场个股：腾讯行情接口 qt.gtimg.cn，一次 60 只，约 90 次请求
- 指数：中证指数官网（近 20 天），缺当天的用腾讯行情补收盘价
- 两融：上交所、深交所官网逐日（T+1 公布）
- 上交所 ETF 份额：逐日（T+1）
- 离岸人民币（新浪外汇）、回购定盘利率（中国货币网）
- 申万行业归属（每周刷新）和申万二级行业名称（按成分股对照得出）
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "history"))
from common import CACHE, UA, bj_now, clean, log, retry  # noqa: E402

MANUAL = ROOT / "data" / "manual"
INDEX_TX = {"000985": "sh000985", "000300": "sh000300", "000016": "sh000016", "000905": "sh000905", "932000": "sh932000", "399001": "sz399001",
            "000852": "sh000852", "000688": "sh000688", "399006": "sz399006", "000001": "sh000001"}
INDEX_CS = ["000985", "000300", "000016", "000905", "000852", "932000", "000688", "399006", "000001"]


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------- 交易日


# 2027 年工作日里休市的日子（沪深北交易所 2026-12-23 公布）。新浪的日历还没更新到 2027 年时用它补上，更新了就以新浪为准。
CLOSED_2027 = ["2027-01-01", "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10", "2027-02-11", "2027-02-12", "2027-04-05",
               "2027-05-03", "2027-05-04", "2027-05-05", "2027-06-09", "2027-09-15",
               "2027-10-01", "2027-10-04", "2027-10-05", "2027-10-06", "2027-10-07"]


def extend_calendar(cal: list[pd.Timestamp]) -> list[pd.Timestamp]:
    end = pd.Timestamp("2027-12-31")
    if not cal or cal[-1] < pd.Timestamp("2026-12-31") or cal[-1] >= end - pd.Timedelta(days=5):
        return cal
    closed = set(pd.to_datetime(CLOSED_2027))
    return cal + [d for d in pd.bdate_range(cal[-1] + pd.Timedelta(days=1), end) if d not in closed]


def trade_calendar() -> list[pd.Timestamp]:
    import akshare as ak
    cal = retry(ak.calendar_trade_date_hist_sina)
    return extend_calendar(sorted(pd.to_datetime(cal["trade_date"]).dt.normalize().tolist()))


def is_trading_day(day: pd.Timestamp, cal: list[pd.Timestamp] | None) -> bool | None:
    if not cal:
        return None
    if day > cal[-1]:
        return None                      # 日历没覆盖到，交给行情时间戳判断
    return day in set(cal)


# ---------------------------------------------------------------- 腾讯行情


def stock_codes() -> list[str]:
    """当前沪深 A 股代码（主板、创业板、科创板）。"""
    import akshare as ak
    spot = retry(ak.stock_zh_a_spot_tx)
    col = "code" if "code" in spot.columns else next(c for c in spot.columns if "代码" in str(c))
    codes = sorted({str(c)[-6:] for c in spot[col].astype(str)})
    return [c for c in codes if c[:2] in ("60", "68", "00", "30")]


def tx_quotes(syms: list[str], batch: int = 60) -> pd.DataFrame:
    """qt.gtimg.cn 实时行情。字段位置（按 ~ 分隔）：1 名称 2 代码 3 现价 4 昨收 5 今开 6 成交量(手)
    30 时间 33 最高 34 最低 37 成交额(万元) 44 流通市值(亿) 45 总市值(亿) 47 涨停价 48 跌停价 72 流通股本 73 总股本"""
    rows = []
    for i in range(0, len(syms), batch):
        part = syms[i: i + batch]
        def get():
            r = requests.get("https://qt.gtimg.cn/q=" + ",".join(part), headers=UA, timeout=20)
            r.raise_for_status()
            return r.content.decode("gbk", errors="replace")
        text = retry(get)
        for line in text.split(";"):
            if '="' not in line:
                continue
            sym = line.split("=")[0].strip().replace("v_", "")
            f = line.split('"')[1].split("~")
            if len(f) < 49:
                continue
            rows.append({
                "sym": sym, "code": f[2], "name": f[1], "price": _f(f[3]), "prevclose": _f(f[4]), "open": _f(f[5]),
                "volume": _f(f[6]) * 100, "ts": f[30], "high": _f(f[33]), "low": _f(f[34]),
                "amount": _f(f[37]) * 1e4, "float_mv": _f(f[44]) * 1e8, "total_mv": _f(f[45]) * 1e8,
                "zt_price": _f(f[47]), "dt_price": _f(f[48]),
                "float_shares_f72": _f(f[72]) if len(f) > 72 else float("nan"),
            })
        time.sleep(0.15)
    df = pd.DataFrame(rows)
    if len(df):
        df["ts"] = pd.to_datetime(df["ts"], format="%Y%m%d%H%M%S", errors="coerce")
        fs = df["float_mv"] / df["price"]
        # 流通股本：优先用字段 72；和“流通市值 ÷ 现价”差太多时用后者
        ok = (df["float_shares_f72"] > 0) & ((df["float_shares_f72"] / fs - 1).abs() < 0.02)
        df["float_shares"] = df["float_shares_f72"].where(ok, fs)
    return df


def stock_quotes() -> pd.DataFrame:
    codes = stock_codes()
    syms = [("sh" if c[0] == "6" else "sz") + c for c in codes]
    q = tx_quotes(syms)
    log(f"腾讯行情：{len(codes)} 只代码，取到 {len(q)} 只")
    return q


# ---------------------------------------------------------------- 追加个股日线


def append_stocks(q: pd.DataFrame, day: pd.Timestamp) -> dict:
    """把当天行情追加到 stocks.parquet。复权因子按腾讯的昨收接续：今天的因子 = 昨收盘 × 昨因子 ÷ 今天的昨收。"""
    path = CACHE / "stocks.parquet"
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] < day]
    last = df.sort_values("date").groupby("code").tail(1).set_index("code")
    new = q[(q["price"] > 0) & (q["volume"] > 0) & q["prevclose"].gt(0)].copy()
    lc = last["close"].reindex(new["code"]).to_numpy()
    lf = last["hfq_factor"].reindex(new["code"]).to_numpy() if "hfq_factor" in last.columns else None
    lf = pd.Series(lf if lf is not None else 1.0, index=new.index).fillna(1.0)
    fac = pd.Series(lc, index=new.index) * lf / new["prevclose"]
    fac = fac.where(pd.Series(lc, index=new.index).notna(), 1.0)          # 新股：从 1 开始
    rows = pd.DataFrame({"code": new["code"].astype(str), "date": day, "open": new["open"], "high": new["high"],
                         "low": new["low"], "close": new["price"], "prevclose": new["prevclose"], "volume": new["volume"],
                         "amount": new["amount"], "float_shares": new["float_shares"], "hfq_factor": fac.astype(float),
                         "src": "tx_quote"})
    rows = rows[[c for c in df.columns if c in rows.columns]]
    out = pd.concat([df, rows], ignore_index=True)
    for c in out.columns:
        if c not in ("code", "date", "src") and out[c].dtype == object:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out.to_parquet(path, index=False)
    prev_amt = df[df["date"] == df["date"].max()]["amount"].sum()
    info = {"rows_today": int(len(rows)), "codes_quoted": int(len(q)), "amount_today_yi": round(float(rows["amount"].sum()) / 1e8, 1),
            "amount_prev_day_yi": round(float(prev_amt) / 1e8, 1), "prev_day": f"{df['date'].max():%Y-%m-%d}",
            "new_listings": int(pd.Series(lc).isna().sum())}
    log(f"个股追加：{json.dumps(info, ensure_ascii=False)}")
    return info


# ---------------------------------------------------------------- 其他数据（增量）


def _read(name: str) -> pd.DataFrame:
    p = CACHE / f"misc_{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def _write(name: str, df: pd.DataFrame) -> None:
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str)
    df.to_parquet(CACHE / f"misc_{name}.parquet", index=False)


def _iso(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s.astype(str).str.slice(0, 10), format="mixed", errors="coerce")
    return d.dt.strftime("%Y-%m-%d").where(d.notna(), s.astype(str))


def _append(name: str, new: pd.DataFrame, keys: list[str], date_col: str | None = None) -> int:
    """追加并去重。日期列统一成 YYYY-MM-DD（老数据和新数据格式可能不同，不统一会去不了重、也会被读错）。"""
    if new is None or not len(new):
        return 0
    new = new.copy()
    new.columns = [str(c) for c in new.columns]
    new = new.astype(str)
    old = _read(name)
    old = old.astype(str) if len(old) else old
    if date_col:
        new[date_col] = _iso(new[date_col])
        if len(old) and date_col in old.columns:
            old[date_col] = _iso(old[date_col])
    out = pd.concat([old, new], ignore_index=True) if len(old) else new
    out = out.drop_duplicates(keys, keep="last")
    _write(name, out)
    return int(len(new))


INDEX_EM = {"932000": "2.932000"}   # 腾讯、新浪都没有中证 2000（2026-12-12 测过）；取法见 index_today


def em_quote(secid: str, host: str = "push2") -> dict | None:
    """东方财富单只实时报价（只请求一次，避免被限流）。f43 现价×100，f60 昨收×100，f48 成交额（元），f86 行情时间戳。
    host：push2 是实时，push2delay 是它的延时行情（收盘后两边一样）。"""
    url = f"https://{host}.eastmoney.com/api/qt/stock/get?secid={secid}&fields=f43,f48,f57,f58,f60,f86"
    d = requests.get(url, headers=UA, timeout=15).json().get("data") or {}
    if not d or not d.get("f43") or d.get("f43") == "-":
        return None
    ts = pd.Timestamp(dt.datetime.fromtimestamp(int(d["f86"]), ZoneInfo("Asia/Shanghai")).replace(tzinfo=None)) if d.get("f86") else None
    return {"price": float(d["f43"]) / 100, "prev": float(d["f60"]) / 100 if d.get("f60") else None,
            "amount": float(d["f48"]) if d.get("f48") not in (None, "-") else None, "ts": ts}


def cs_quote(code: str) -> dict | None:
    """中证指数官网的当日分时，只取最新一笔。历史日线那个接口要第二天才有当天的数，这个当天就有（2026-12-26 测过）。"""
    url = f"https://www.csindex.com.cn/csindex-home/perf/index-perf-oneday?indexCode={code}"
    r = requests.get(url, headers={**UA, "Referer": "https://www.csindex.com.cn/"}, timeout=15)
    h = ((r.json().get("data") or {}).get("intraDayHeader")) or {}
    if not h.get("current") or not h.get("tradeDate") or str(h.get("indexCode")) != code:
        return None
    return {"price": float(h["current"]), "prev": float(h["closePre"]) if h.get("closePre") else None, "amount": None,
            "ts": pd.Timestamp(f"{h['tradeDate']} {h.get('tradeTime') or '00:00:00'}")}


def index_today(code: str, secid: str, day: pd.Timestamp, pause: float = 3.0) -> tuple[dict | None, str]:
    """当天行情，三个来源轮流试两遍：东方财富实时 → 东方财富延时 → 中证官网分时。
    东方财富实时上线后的 10 次盘后有 3 次返回空（12-14、12-17、12-25），所以 2026-12-26 加了后两个。
    返回 (行情, 来源名)；都取不到返回 (None, 各来源的原因)。"""
    why: dict[str, str] = {}
    for i in range(2):
        for name, fn in (("em_quote", lambda: em_quote(secid)), ("em_delay", lambda: em_quote(secid, "push2delay")),
                         ("csindex_quote", lambda: cs_quote(code))):
            try:
                r = fn()
                if r and r["ts"] is not None and r["ts"].normalize() == day and r["price"] > 0:
                    return r, name
                why[name] = f"没有当天的行情（{r['ts'] if r else '空'}）"
            except Exception as e:  # noqa: BLE001
                why[name] = clean(e, 60)
        if i == 0:
            time.sleep(pause)
    return None, "；".join(f"{k} {v}" for k, v in why.items())


def update_index(day: pd.Timestamp, fails: list[str]) -> dict:
    import akshare as ak
    start = (day - pd.Timedelta(days=30)).strftime("%Y%m%d")
    frames, got = [], {}
    for code in INDEX_CS:
        try:
            x = retry(lambda: ak.index_hist_csindex(symbol=code, start_date=start, end_date=day.strftime("%Y%m%d")))
            if x is not None and len(x):
                x.insert(0, "index", code)
                x["日期"] = pd.to_datetime(x["日期"]).dt.strftime("%Y-%m-%d")
                frames.append(x)
                got[code] = x["日期"].max()
        except Exception as e:  # noqa: BLE001
            fails.append(f"中证官网 {code}：{clean(e, 80)}")
        time.sleep(0.5)
    # 当天没有的用腾讯行情补收盘价
    need = [c for c in INDEX_TX if got.get(c, "") < f"{day:%Y-%m-%d}"]
    if need:
        try:
            q = tx_quotes([INDEX_TX[c] for c in need])
            for c in need:
                r = q[q["sym"] == INDEX_TX[c]]
                if len(r) and pd.notna(r["ts"].iloc[0]) and r["ts"].iloc[0].normalize() == day:
                    frames.append(pd.DataFrame([{"index": c, "日期": f"{day:%Y-%m-%d}", "收盘": r["price"].iloc[0],
                                                 "成交金额": r["amount"].iloc[0], "src": "tx_quote"}]))
                    got[c] = f"{day:%Y-%m-%d}"
        except Exception as e:  # noqa: BLE001
            fails.append(f"腾讯指数行情：{clean(e, 80)}")
    for c, secid in INDEX_EM.items():
        if got.get(c, "") >= f"{day:%Y-%m-%d}":
            continue
        r, src = index_today(c, secid, day)
        if r:
            frames.append(pd.DataFrame([{"index": c, "日期": f"{day:%Y-%m-%d}", "收盘": r["price"],
                                         "成交金额": r["amount"] / 1e8 if r["amount"] else None, "src": src}]))
            got[c] = f"{day:%Y-%m-%d}"
            log(f"指数 {c}：{r['price']}（{src}，{r['ts']}）")
        else:
            fails.append(f"中证 2000 当天行情三个来源都没取到：{src}")
    n = _append("index_csindex", pd.concat(frames, ignore_index=True) if frames else None, ["index", "日期"], "日期")
    return {"rows": n, "latest": got}


def update_margin(day: pd.Timestamp, cal: list[pd.Timestamp], fails: list[str]) -> dict:
    import akshare as ak
    info = {}
    old = _read("margin_sh_sse")
    last = pd.to_datetime(old["信用交易日期"].astype(str).str.slice(0, 10), format="mixed", errors="coerce").max() if len(old) else day - pd.Timedelta(days=30)
    try:
        # 起点往前多取 10 天：区间里没有新数据时接口会报错，重叠部分去重即可
        x = retry(lambda: ak.stock_margin_sse(start_date=(last - pd.Timedelta(days=10)).strftime("%Y%m%d"),
                                              end_date=day.strftime("%Y%m%d")))
        info["sh_rows"] = _append("margin_sh_sse", x, ["信用交易日期"], "信用交易日期")
    except Exception as e:  # noqa: BLE001
        fails.append(f"上交所两融：{clean(e, 80)}")
    # 深交所：每次运行第一次连它时常被对方断开（2026-12-26 查明）。原来不重试、不报错，第二天又只从最新日期往后取，
    # 漏掉的那天就一直缺着，结果隔一天缺一天。现在每天重试，并且回头补近 15 个交易日里缺的。
    old, j10 = _read("margin_sz_szse"), _read("margin_sz_jin10")
    have: set = set()
    for x in (old, j10):
        if len(x):
            ok = pd.to_numeric(x["融资余额"], errors="coerce").notna()
            have |= set(pd.to_datetime(x.loc[ok, "日期"].astype(str).str.slice(0, 10), format="mixed", errors="coerce").dropna().dt.normalize())
    rows, miss = [], []
    for d in [d for d in cal if d <= day][-15:]:
        if d in have:
            continue
        try:
            x = retry(lambda: ak.stock_margin_szse(date=d.strftime("%Y%m%d")), tries=3 if d < day else 1, wait=2.0)
        except Exception:  # noqa: BLE001
            x = None
        if x is not None and len(x) and pd.to_numeric(x["融资余额"], errors="coerce").notna().all():
            x.insert(0, "日期", d.strftime("%Y%m%d"))
            rows.append(x)
        elif d < day:                                # 当天的第二天才公布，取不到是正常的
            miss.append(f"{d:%m-%d}")
        time.sleep(0.4)
    if miss:
        fails.append(f"深交所两融没取到：{'、'.join(miss)}")
    info["sz_rows"] = _append("margin_sz_szse", pd.concat(rows, ignore_index=True) if rows else None, ["日期"], "日期")
    return info


def update_etf(day: pd.Timestamp, cal: list[pd.Timestamp], fails: list[str]) -> dict:
    import akshare as ak
    old = _read("etf_sse_shares")
    last = pd.to_datetime(old["统计日期"].astype(str).str.slice(0, 10), format="mixed", errors="coerce").max() if len(old) else day - pd.Timedelta(days=20)
    days = [d for d in cal if last < d <= day] if cal else []
    frames = []
    for d in days[-15:]:
        try:
            x = ak.fund_etf_scale_sse(date=d.strftime("%Y%m%d"))
            if x is not None and len(x):
                frames.append(x)
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.4)
    n = _append("etf_sse_shares", pd.concat(frames, ignore_index=True) if frames else None, ["统计日期", "基金代码"], "统计日期")
    return {"rows": n, "days_tried": len(days[-15:])}


def cnh_realtime() -> dict | None:
    """新浪离岸人民币实时报价 fx_susdcnh：第 1 段时间，第 9 段最新价，最后一段北京日期（2026-12-12 测过）。"""
    t = requests.get("https://hq.sinajs.cn/list=fx_susdcnh", headers={**UA, "Referer": "https://finance.sina.com.cn/"}, timeout=15).text
    body = t[t.find('"') + 1: t.rfind('"')]
    f = body.split(",")
    if len(f) < 10 or not f[-1][:4].isdigit():
        return None
    px = _f(f[8])
    if not px > 0:
        px = _f(f[1])
    return {"date": f[-1][:10], "time": f[0], "price": px} if px > 0 else None


def update_fx(fails: list[str]) -> dict:
    import akshare as ak
    info = {}
    try:
        url = ("https://vip.stock.finance.sina.com.cn/forex/api/jsonp.php/var%20_fx_susdcnh=/"
               "NewForexService.getDayKLine?symbol=fx_susdcnh")
        t = retry(lambda: requests.get(url, headers={**UA, "Referer": "https://finance.sina.com.cn/"}, timeout=30).text)
        body = t[t.find('("') + 2: t.rfind('")')]
        rows = [x.split(",") for x in body.split("|") if x.count(",") >= 4]
        df = pd.DataFrame(rows).iloc[:, :5]
        df.columns = ["date", "open", "low", "high", "close"]
        try:
            rt = cnh_realtime()
            if rt and rt["date"] >= str(df["date"].iloc[-1]):
                df = df[df["date"].astype(str) != rt["date"]]
                df = pd.concat([df, pd.DataFrame([{"date": rt["date"], "open": None, "low": None, "high": None,
                                                    "close": rt["price"]}])], ignore_index=True)
                info["cnh_rt"] = f"{rt['date']} {rt['time']}"
        except Exception as e:  # noqa: BLE001
            fails.append(f"离岸人民币实时：{clean(e, 80)}")
        _write("cnh_sina", df)
        info["cnh_last"] = str(df["date"].iloc[-1])
    except Exception as e:  # noqa: BLE001
        fails.append(f"离岸人民币：{clean(e, 80)}")
    try:
        fr = retry(lambda: ak.interest_rate_repo_query_cm(symbol="回购定盘利率"))
        fdr = retry(lambda: ak.interest_rate_repo_query_cm(symbol="银银间回购定盘利率"))
        x = pd.merge(fr, fdr, on="date", how="outer").sort_values("date")
        _write("repo_fixing", x)
        info["repo_rows"] = int(len(x))
        info["repo_last"] = str(x["date"].iloc[-1])
    except Exception as e:  # noqa: BLE001
        fails.append(f"回购定盘利率：{clean(e, 80)}")
    return info


def update_sw(fails: list[str]) -> dict:
    import akshare as ak
    info = {}
    try:
        x = retry(ak.stock_industry_clf_hist_sw)
        _write("sw_member_hist", x)
        info["member_rows"] = int(len(x))
    except Exception as e:  # noqa: BLE001
        fails.append(f"申万行业归属：{clean(e, 80)}")
    return info


def sw_l2_names(fails: list[str]) -> pd.DataFrame:
    """申万二级行业名称：用申万二级指数的成分股和行业归属对照（行业代码前 4 位）。结果是公开信息，存进仓库。"""
    import akshare as ak
    mem = _read("sw_member_hist")
    mem["code"] = mem["symbol"].astype(str).str.extract(r"(\d{6})")[0]
    mem["start_date"] = pd.to_datetime(mem["start_date"], errors="coerce")
    cur = mem.sort_values("start_date").groupby("code").tail(1)
    cur = cur.set_index("code")["industry_code"].astype(str).str[:4]
    lst = retry(lambda: ak.index_spot_sw(symbol="二级行业"))
    ccol = next(c for c in lst.columns if "代码" in str(c))
    ncol = next(c for c in lst.columns if "名称" in str(c))
    rows = []
    for code, name in zip(lst[ccol].astype(str), lst[ncol].astype(str)):
        try:
            comp = retry(lambda: ak.index_component_sw(symbol=code))
            c = comp["证券代码"].astype(str).str.extract(r"(\d{6})")[0]
            vc = cur.reindex(c).dropna().value_counts()
            if len(vc):
                rows.append({"l2": vc.index[0], "name": name, "index_code": code,
                             "match_share": round(float(vc.iloc[0] / vc.sum()), 3), "n": int(vc.sum())})
        except Exception as e:  # noqa: BLE001
            fails.append(f"申万二级 {code} 成分股：{clean(e, 60)}")
        time.sleep(0.4)
    out = pd.DataFrame(rows).sort_values("match_share", ascending=False).drop_duplicates("l2").sort_values("l2")
    MANUAL.mkdir(parents=True, exist_ok=True)
    old = MANUAL / "sw_l2_names.csv"
    n_old = len(pd.read_csv(old)) if old.exists() else 0
    if len(out) < max(100, int(n_old * 0.9)):
        # 申万官网时好时坏：只取到一部分时不覆盖原来的名称表
        fails.append(f"申万二级名称只取到 {len(out)} 个（原有 {n_old} 个），沿用原来的")
        return out
    out.to_csv(old, index=False)
    log(f"申万二级名称：{len(out)} 个")
    return out


def us_level(fails: list[str]) -> dict:
    """单向读取美股系统的风险等级：只从美股公开仓库下载 data/latest.json，不改它任何东西。"""
    url = "https://raw.githubusercontent.com/henrypeng2025/us-market-monitor/main/data/latest.json"
    try:
        d = retry(lambda: requests.get(url, headers=UA, timeout=20).json())
        s = d.get("systemic_level", {})
        return {"asof": d.get("asof"), "rule_level": s.get("rule_level"), "rule_level_name": s.get("rule_level_name")}
    except Exception as e:  # noqa: BLE001
        fails.append(f"美股风险等级：{clean(e, 80)}")
        return {}


def now_bj() -> dt.datetime:
    return bj_now()


if __name__ == "__main__":
    sys.exit("这是公用模块")
