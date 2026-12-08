"""A股数据可达性测试（第 2 步）。

目的：在正式搭管线之前，弄清楚每一项数据能不能拿到、历史有多长、拉全市场要多久。
同一个程序在两处运行：GitHub Actions（服务器在美国）和你自己的 Windows 电脑，两边结果对照。

只读取公开的市场数据，不连接任何券商账户，不读取也不输出任何个人信息。
输出文件里只有：每项测试是否成功、行数、最早和最新日期、耗时、出错原因（已去掉电脑上的路径和用户名）。

用法：
    python data_probe.py                 自动判断运行环境
    python data_probe.py --env windows-pc --out 结果
    python data_probe.py --quick         只跑每组最少的几项（调试用）
"""
from __future__ import annotations

import argparse
import datetime as dt
import getpass
import json
import os
import platform
import re
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
    BJ = ZoneInfo("Asia/Shanghai")
except Exception:  # Windows 上缺时区库时退回固定 +8
    BJ = dt.timezone(dt.timedelta(hours=8))

import pandas as pd

CALL_TIMEOUT = 120          # 单项测试最长等待秒数
PAUSE = 0.6                 # 两项测试之间停一下，避免被网站当成抓取
VERSION = "probe-1.3 (2026-12-09)"

# ---------------------------------------------------------------- 隐私：清洗出错信息


def _private_tokens() -> list[str]:
    toks = set()
    for fn in (getpass.getuser, socket.gethostname, lambda: os.path.expanduser("~"),
               lambda: os.environ.get("USERNAME", ""), lambda: os.environ.get("COMPUTERNAME", ""),
               lambda: os.environ.get("USERDOMAIN", ""), lambda: str(Path.cwd())):
        try:
            v = (fn() or "").strip()
        except Exception:
            continue
        if len(v) >= 3 and v.lower() not in {"runner", "root", "user", "admin", "localhost"}:
            toks.add(v)
    return sorted(toks, key=len, reverse=True)


PRIVATE = _private_tokens()
PATH_RX = [
    re.compile(r"[A-Za-z]:\\\\?Users\\\\?[^\\/\s'\"]+", re.I),
    re.compile(r"/(?:home|Users)/[^/\s'\"]+"),
    re.compile(r"\bDESKTOP-[A-Z0-9]+\b"),
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),          # IP 地址
]


def clean(text: str, limit: int = 300) -> str:
    s = str(text)
    for t in PRIVATE:
        s = s.replace(t, "<本机>")
    for rx in PATH_RX:
        s = rx.sub("<本机>", s)
    s = re.sub(r"\?[^\s'\")]*", "?…", s)                     # 网址里的长参数没有用，去掉
    s = re.sub(r"Max retries exceeded with url: \S+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:limit]


# ---------------------------------------------------------------- 小工具

DATE_COLS = ["日期", "date", "trade_date", "交易日期", "时间", "信用交易日期", "净值日期", "数据日期",
             "统计日期", "解禁时间", "上榜日", "公告日期", "交易日", "日期时间", "day", "calendar_date"]


def date_range(df: pd.DataFrame) -> tuple[str | None, str | None]:
    if df is None or len(df) == 0:
        return None, None
    for c in DATE_COLS:
        if c in df.columns:
            s = pd.to_datetime(df[c].astype(str), errors="coerce", format="mixed")
            s = s.dropna()
            if len(s):
                return s.min().strftime("%Y-%m-%d"), s.max().strftime("%Y-%m-%d")
    return None, None


def run_with_timeout(fn, timeout=CALL_TIMEOUT):
    box: dict = {}

    def target():
        try:
            box["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            box["error"] = e
            box["tb"] = traceback.format_exc(limit=2)

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        raise TimeoutError(f"超过 {timeout} 秒没有返回")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def bj_now() -> dt.datetime:
    return dt.datetime.now(BJ)


# ---------------------------------------------------------------- 结果登记

RESULTS: list[dict] = []
EXTRA: dict = {}
ONLY: set[str] = set()      # 只跑这些组（组名开头的编号）；空 = 全跑


def record(group, name, source, purpose, fn, *, quick=True, timeout=CALL_TIMEOUT):
    """fn() 返回 DataFrame，或 dict(rows=, first=, last=, note=, ok=)。"""
    if ARGS.quick and not quick:
        return None
    if ONLY and group.split(" ")[0] not in ONLY:
        return None
    i = len(RESULTS) + 1
    print(f"[{i:02d}] {group} · {name} …", end=" ", flush=True)
    t0 = time.time()
    item = {"group": group, "name": name, "source": source, "purpose": purpose}
    value = None
    try:
        value = run_with_timeout(fn, timeout)
        secs = time.time() - t0
        if isinstance(value, pd.DataFrame):
            first, last = date_range(value)
            info = {"rows": int(len(value)), "first": first, "last": last, "note": ""}
        elif isinstance(value, dict):
            info = {"rows": value.get("rows"), "first": value.get("first"), "last": value.get("last"),
                    "note": value.get("note", "")}
            if value.get("ok") is False:
                raise RuntimeError(value.get("note") or "返回内容不符合预期")
        else:
            info = {"rows": None, "first": None, "last": None, "note": clean(str(value)[:120])}
        status = "ok" if (info["rows"] is None or info["rows"] > 0) else "empty"
        item.update(info, status=status, seconds=round(secs, 1))
        print(("通过" if status == "ok" else "返回为空") + f"（{secs:.1f} 秒）")
    except Exception as e:  # noqa: BLE001
        secs = time.time() - t0
        item.update(status="timeout" if isinstance(e, TimeoutError) else "fail", seconds=round(secs, 1),
                    rows=None, first=None, last=None, note="",
                    error=clean(f"{type(e).__name__}: {e}"))
        print(f"失败（{secs:.1f} 秒）：{item['error'][:80]}")
    RESULTS.append(item)
    time.sleep(PAUSE)
    return value if item["status"] == "ok" else None


# ---------------------------------------------------------------- 交易日


def recent_trading_days():
    """返回最近一个已收盘的交易日，以及往前约 30、250 个交易日的日期（YYYYMMDD）。"""
    import akshare as ak
    now = bj_now()
    cutoff = now.date() if now.hour * 60 + now.minute >= 15 * 60 + 30 else now.date() - dt.timedelta(days=1)
    days = None
    try:
        cal = run_with_timeout(ak.calendar_trade_date_hist_sina, 60)
        days = sorted(pd.to_datetime(cal["trade_date"]).dt.date.tolist())
        EXTRA["calendar_source"] = "新浪交易日历"
    except Exception:
        pass
    if not days:
        d, days = cutoff, []
        while len(days) < 300:
            if d.weekday() < 5:
                days.append(d)
            d -= dt.timedelta(days=1)
        days = sorted(days)
        EXTRA["calendar_source"] = "按工作日推算（交易日历没取到）"
    past = [d for d in days if d <= cutoff]
    pick = lambda k: past[-k].strftime("%Y%m%d") if len(past) >= k else past[0].strftime("%Y%m%d")
    return pick(1), pick(2), pick(31), pick(251)


# ---------------------------------------------------------------- 各组测试


def tests(ak):
    today = bj_now().strftime("%Y%m%d")
    D1, D2, D30, D250 = recent_trading_days()
    EXTRA["prev_trading_day"] = D2
    EXTRA["recent_trading_day"] = D1
    dash = lambda d: f"{d[:4]}-{d[4:6]}-{d[6:]}"
    print(f"最近一个已收盘交易日：{D1}（{EXTRA['calendar_source']}）\n")

    # ===== 1. 全市场个股日线（宽度、涨跌停、等权指数都靠它） =====
    G = "1 个股日线"
    codes = record(G, "A股代码列表", "AkShare·交易所", "个股范围", ak.stock_info_a_code_name)
    record(G, "个股日线历史 000001（东方财富）", "东方财富", "个股日线主力来源",
           lambda: ak.stock_zh_a_hist_em(symbol="000001", period="daily", start_date="20050101", end_date=today))
    record(G, "个股日线历史 600000（新浪）", "新浪", "个股日线备用",
           lambda: ak.stock_zh_a_hist_sina(symbol="sh600000", start_date="20050101", end_date=today), quick=False)
    record(G, "个股日线历史 000001（腾讯）", "腾讯", "个股日线备用",
           lambda: ak.stock_zh_a_hist_tx(symbol="sz000001", start_date="20050101", end_date=today), quick=False)
    record(G, "上交所退市公司名单", "上交所", "回测含退市股", lambda: ak.stock_info_sh_delist(symbol="全部"), quick=False)
    record(G, "深交所退市公司名单", "深交所", "回测含退市股", lambda: ak.stock_info_sz_delist(symbol="终止上市公司"), quick=False)

    # 东方财富批量速度：抽 20 只
    if codes is not None and "code" in codes.columns:
        allc = sorted(c for c in codes["code"].astype(str) if c[:1] in "036")
        sample = allc[:: max(1, len(allc) // 20)][:20]

        def bulk_em():
            ok, t0, rows = 0, time.time(), 0
            for c in sample:
                try:
                    df = ak.stock_zh_a_hist_em(symbol=c, period="daily", start_date="20160101", end_date=today)
                    if df is not None and len(df):
                        ok += 1
                        rows += len(df)
                except Exception:
                    pass
                time.sleep(0.3)
            per = (time.time() - t0) / len(sample)
            EXTRA["bulk_em"] = {"tried": len(sample), "ok": ok, "sec_per_stock": round(per, 2),
                                "est_minutes_all": round(per * len(allc) / 60, 1), "n_all": len(allc)}
            return {"rows": rows, "note": f"{ok}/{len(sample)} 只成功，平均每只 {per:.1f} 秒；"
                                          f"拉全市场 {len(allc)} 只约 {per * len(allc) / 60:.0f} 分钟",
                    "ok": ok > 0}
        record(G, "批量速度：20 只个股 2016 年起日线（东方财富）", "东方财富", "估算拉全市场历史要多久", bulk_em, quick=False, timeout=360)

    # Baostock
    def bs_tests():
        import baostock as bs
        lg = bs.login()
        if lg.error_code != "0":
            return {"ok": False, "note": f"登录失败：{lg.error_msg}"}
        out = {}
        try:
            rs = bs.query_history_k_data_plus("sh.600000", "date,open,high,low,close,preclose,volume,amount,turn,tradestatus,isST",
                                              start_date="2005-01-01", end_date=dash(D1), frequency="d", adjustflag="3")
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            out["single"] = (len(rows), rows[0][0] if rows else None, rows[-1][0] if rows else None, rs.error_msg)
            day_stats = []
            for d in (dash(D1), "2016-01-04", "2010-01-04"):
                t0 = time.time()
                rs = bs.query_daily_history_k_AStock(date=d)
                n = 0
                while rs.error_code == "0" and rs.next():
                    n += 1
                day_stats.append((d, n, round(time.time() - t0, 1), rs.error_msg if rs.error_code != "0" else ""))
            out["day"] = day_stats
            rs = bs.query_stock_basic()
            basic = []
            while rs.error_code == "0" and rs.next():
                basic.append(rs.get_row_data())
            out["basic"] = len(basic)
            out["basic_delisted"] = sum(1 for r in basic if len(r) > 3 and r[3])
            rs = bs.query_all_stock(day="2016-01-04")
            n = 0
            while rs.error_code == "0" and rs.next():
                n += 1
            out["all_2016"] = n
        finally:
            bs.logout()
        return out

    def bs_single():
        o = EXTRA.setdefault("baostock", run_with_timeout(bs_tests, 180))
        if "single" not in o:
            return o
        n, f, l, msg = o["single"]
        return {"rows": n, "first": f, "last": l, "note": "" if n else msg, "ok": n > 0}

    def bs_day():
        o = EXTRA.get("baostock") or {}
        if "day" not in o:
            return {"ok": False, "note": o.get("note", "Baostock 未登录成功")}
        parts = [f"{d}：{n} 只（{s} 秒）" + (f" {m}" if m else "") for d, n, s, m in o["day"]]
        return {"rows": o["day"][0][1], "note": "；".join(parts), "ok": any(n for _, n, _, _ in o["day"])}

    def bs_basic():
        o = EXTRA.get("baostock") or {}
        if "basic" not in o:
            return {"ok": False, "note": o.get("note", "Baostock 未登录成功")}
        return {"rows": o["basic"], "note": f"含已退市 {o['basic_delisted']} 只；2016-01-04 当日证券列表 {o['all_2016']} 条"}

    record(G, "个股日线历史 600000（Baostock）", "Baostock", "个股日线备用、复权", bs_single, timeout=200)
    record(G, "某一天全市场日线一次取完（Baostock）", "Baostock", "按日批量取全市场，回测最省时", bs_day)
    record(G, "证券基本资料含退市日期（Baostock）", "Baostock", "按当时的股票范围回测，避免幸存者偏差", bs_basic)

    # ===== 2. 涨跌停与情绪 =====
    G = "2 涨跌停与情绪"
    for d, label in ((D1, "最近交易日"), (D30, "约 30 个交易日前"), (D250, "约 250 个交易日前"), ("20190102", "2019-01-02")):
        record(G, f"涨停股池 {label} {d}", "东方财富", "情绪周期：涨停家数、连板高度",
               (lambda d=d: ak.stock_zt_pool_em(date=d)), quick=(label == "最近交易日"))
    record(G, f"跌停股池 {D1}", "东方财富", "跌停家数、风险警报", lambda: ak.stock_zt_pool_dtgc_em(date=D1))
    record(G, f"炸板股池 {D1}", "东方财富", "炸板率", lambda: ak.stock_zt_pool_zbgc_em(date=D1), quick=False)
    record(G, f"昨日涨停今日表现 {D1}", "东方财富", "情绪周期 E 值", lambda: ak.stock_zt_pool_previous_em(date=D1), quick=False)
    record(G, "创新高新低家数统计", "乐咕乐股", "波段赚钱效应备用", lambda: ak.stock_a_high_low_statistics(symbol="all"), quick=False)
    record(G, "赚钱效应分析（当日）", "乐咕乐股", "核对自算的涨跌家数", ak.stock_market_activity_legu, quick=False)

    # ===== 3. 指数 =====
    G = "3 指数"
    for code, nm in (("000985", "中证全指"), ("000852", "中证1000"), ("932000", "中证2000"), ("000300", "沪深300"),
                     ("000016", "上证50"), ("000905", "中证500"), ("399006", "创业板指"), ("000688", "科创50")):
        record(G, f"{nm} {code} 日线（东方财富）", "东方财富", "大势背景、小盘底、顶部信号",
               (lambda code=code: ak.index_zh_hist_em(symbol=code, period="daily", start_date="19900101", end_date=today)),
               quick=code in ("000985", "932000"))
    record(G, "中证全指 sh000985 日线（新浪）", "新浪", "指数备用", lambda: ak.index_zh_daily_sina(symbol="sh000985"), quick=False)
    record(G, "中证2000 932000（中证指数官网）", "中证指数公司", "指数备用（只有收盘价）",
           lambda: ak.index_hist_csindex(symbol="932000", start_date="20100101", end_date=today), quick=False)
    record(G, "中证1000 成分股", "中证指数公司", "小盘底宽度", lambda: ak.index_stock_cons_csindex(symbol="000852"), quick=False)

    # ===== 4. 板块：主线看板 =====
    G = "4 板块"
    names = record(G, "东方财富概念板块列表", "东方财富", "主线候选", ak.stock_board_concept_name_em)
    if names is not None and "板块名称" in names.columns:
        allnames = names["板块名称"].astype(str).tolist()
        wish = ["人工智能", "芯片概念", "锂电池", "光伏设备", "华为概念", "机器人概念", "低空经济", "国企改革",
                "新能源车", "半导体概念", "白酒", "军工", "券商概念", "跨境电商", "算力概念", "DeepSeek概念"]
        picks = [n for n in wish if n in allnames]
        step = max(1, len(allnames) // 18)
        picks += [n for n in allnames[::step] if n not in picks]
        picks = picks[:6] if ARGS.quick else picks[:30]

        def concept_hist():
            firsts, ok = [], 0
            for n in picks:
                try:
                    df = ak.stock_board_concept_hist_em(symbol=n, period="daily", start_date="20000101", end_date=today, adjust="")
                    f, _ = date_range(df)
                    if f:
                        ok += 1
                        firsts.append((n, f))
                except Exception:
                    pass
                time.sleep(0.4)
            EXTRA["concept_first_dates"] = firsts
            if not firsts:
                return {"ok": False, "note": f"{len(picks)} 个板块都没取到"}
            ys = sorted(int(f[:4]) for _, f in firsts)
            share = lambda y: sum(1 for x in ys if x < y) / len(ys)
            note = (f"抽查 {len(picks)} 个，成功 {ok} 个；历史始于 2016 年以前的占 {share(2016):.0%}，"
                    f"2019 年以前 {share(2019):.0%}，2021 年以前 {share(2021):.0%}；起始年份中位数 {ys[len(ys) // 2]}")
            return {"rows": ok, "first": min(f for _, f in firsts), "note": note}
        record(G, "概念板块历史长度（东方财富，抽查）", "东方财富", "主线回测能回溯多远", concept_hist, timeout=420)
        if picks:
            record(G, f"概念板块当前成分股：{picks[0]}", "东方财富", "板块成分（只有当前，没有历史）",
                   lambda: ak.stock_board_concept_cons_em(symbol=picks[0]), quick=False)
    record(G, "东方财富行业板块列表", "东方财富", "主线候选", ak.stock_board_industry_name_em, quick=False)

    ths = record(G, "同花顺概念板块列表", "同花顺", "概念板块备用来源", ak.stock_board_concept_name_ths, quick=False)
    if ths is not None and len(ths):
        col = "name" if "name" in ths.columns else ths.columns[0]
        tnames = ths[col].astype(str).tolist()
        tp = [n for n in ("人工智能", "芯片概念", "锂电池", "机器人概念") if n in tnames] or tnames[:3]

        def ths_hist():
            firsts = []
            for n in tp[:2]:
                try:
                    df = ak.stock_board_concept_index_ths(symbol=n, start_date="20100101", end_date=today)
                    f, _ = date_range(df)
                    if f:
                        firsts.append(f"{n} {f}")
                except Exception:
                    pass
                time.sleep(0.5)
            return {"rows": len(firsts), "note": "；".join(firsts) or "都没取到", "ok": bool(firsts)}
        record(G, "同花顺概念指数历史长度（抽查）", "同花顺", "概念板块备用来源", ths_hist, quick=False, timeout=600)

    sw2 = record(G, "申万二级行业列表（当日分析表）", "申万宏源", "主线候选：申万二级",
                 lambda: ak.index_analysis_daily_sw(symbol="二级行业", start_date=D1, end_date=D1))
    sw_codes = []
    if sw2 is not None and len(sw2):
        col = next((c for c in sw2.columns if "代码" in str(c)), sw2.columns[0])
        sw_codes = sorted(set(sw2[col].astype(str)))
        EXTRA["sw2_count"] = len(sw_codes)

    def sw_hist():
        cs = sw_codes[:3] if sw_codes else ["801016", "801081", "801737"]
        out = []
        for c in cs:
            try:
                df = ak.index_hist_sw(symbol=c, period="day")
                f, l = date_range(df)
                out.append(f"{c}：{f} 至 {l}")
            except Exception as e:  # noqa: BLE001
                out.append(f"{c}：失败 {clean(type(e).__name__)}")
            time.sleep(0.5)
        return {"rows": len(cs), "note": "；".join(out), "ok": any("至" in x for x in out)}
    record(G, "申万二级行业指数历史（抽查 3 个）", "申万宏源", "主线回测", sw_hist)
    record(G, "个股申万行业分类变动历史", "申万宏源", "按当时的行业归属回测", ak.stock_industry_clf_hist_sw, quick=False)

    # ===== 5. 两融 =====
    G = "5 两融"
    record(G, "上交所融资融券汇总（2010 年起）", "上交所", "杠杆转向 T3、风险警报",
           lambda: ak.stock_margin_sse(start_date="20100101", end_date=today))
    record(G, f"深交所融资融券汇总 {D1}", "深交所", "杠杆转向 T3", lambda: ak.stock_margin_szse(date=D1))
    record(G, "深交所融资融券汇总 20160104（查历史某天）", "深交所", "深市两融能否按日回溯",
           lambda: ak.stock_margin_szse(date="20160104"), quick=False)
    record(G, "上海两融（金十）", "金十数据", "两融备用", ak.stock_margin_sse_js, quick=False)
    record(G, "深圳两融（金十）", "金十数据", "两融备用", ak.stock_margin_szse_js, quick=False)

    # ===== 6. ETF 份额：稳市资金 =====
    G = "6 ETF份额"
    record(G, "全部 ETF 实时行情含最新份额", "东方财富", "稳市资金：每天记下份额", ak.fund_etf_spot_em)
    for d in (D1, "20240205", "20231023"):
        record(G, f"上交所 ETF 份额 {d}", "上交所", "稳市资金：沪市 ETF 份额能否按日回溯",
               (lambda d=d: ak.fund_etf_scale_sse(date=d)), quick=(d == D1))
    record(G, "深交所 ETF 份额（只有最新）", "深交所", "稳市资金：深市 ETF 份额", ak.fund_etf_scale_szse)
    record(G, "沪深300ETF 510300 日线", "东方财富", "ETF 价格", lambda: ak.fund_etf_hist_em(symbol="510300", period="daily",
           start_date="20120101", end_date=today), quick=False)

    # ===== 7. 利率汇率 =====
    G = "7 利率汇率"
    s30 = (dt.datetime.strptime(D1, "%Y%m%d") - dt.timedelta(days=28)).strftime("%Y%m%d")
    record(G, "银行间回购定盘利率 FR007/FDR007（近一个月）", "外汇交易中心", "资金面：风险警报",
           lambda: ak.interest_rate_repo_hist_cm(start_date=s30, end_date=D1))
    record(G, "回购定盘利率历史查询", "外汇交易中心", "资金面历史", lambda: ak.interest_rate_repo_query_cm(symbol="回购定盘利率"), quick=False)
    record(G, "Shibor 隔夜（东方财富）", "东方财富", "资金面备用",
           lambda: ak.interest_rate_interbank_em(market="上海银行同业拆借市场", symbol="Shibor人民币", indicator="隔夜"), quick=False)
    record(G, "离岸人民币 USDCNH 日线", "东方财富", "汇率：风险警报、大势背景修正", lambda: ak.fx_hist_em(symbol="USDCNH"))
    record(G, "人民币汇率中间价", "外汇管理局", "汇率备用", ak.fx_central_parity_safe, quick=False)
    record(G, "中证1000股指期货主力 IM0", "新浪", "期货贴水（情绪参考）", lambda: ak.futures_main_sina(symbol="IM0"), quick=False)
    record(G, "沪深300股指期货主力 IF0", "新浪", "期货贴水（情绪参考）", lambda: ak.futures_main_sina(symbol="IF0"), quick=False)

    # ===== 8. 龙虎榜、解禁、公告 =====
    G = "8 龙虎榜解禁公告"
    s7 = (dt.datetime.strptime(D1, "%Y%m%d") - dt.timedelta(days=7)).strftime("%Y%m%d")
    e30 = (dt.datetime.strptime(D1, "%Y%m%d") + dt.timedelta(days=30)).strftime("%Y%m%d")
    record(G, "龙虎榜明细（近一周）", "东方财富", "主线龙头、游资动向", lambda: ak.stock_lhb_detail_em(start_date=s7, end_date=D1))
    record(G, "限售解禁汇总（未来 30 天）", "东方财富", "雷区提示：解禁",
           lambda: ak.stock_restricted_release_summary_em(symbol="全部股票", start_date=D1, end_date=e30))
    record(G, "限售解禁明细（未来 30 天）", "东方财富", "雷区提示：解禁",
           lambda: ak.stock_restricted_release_detail_em(start_date=D1, end_date=e30), quick=False)
    record(G, f"风险提示类公告 {D1}", "东方财富", "监管标注、ST 风险", lambda: ak.stock_notice_report(symbol="风险提示", date=D1), quick=False)
    record(G, "ST 股票列表", "东方财富", "个股范围剔除 ST", ak.stock_zh_a_st_em, quick=False)

    # ===== 9. 盘中实时（14:20 报告） =====
    G = "9 盘中实时"
    record(G, "全市场实时行情（东方财富）", "东方财富", "盘中报告：涨跌家数、板块", ak.stock_zh_a_spot_em)
    record(G, "全市场实时行情（腾讯）", "腾讯", "盘中备用", ak.stock_zh_a_spot_tx, quick=False)
    record(G, "全市场实时行情（新浪）", "新浪", "盘中备用", ak.stock_zh_a_spot_sina, quick=False)
    record(G, "重要指数实时", "东方财富", "盘中报告：指数", lambda: ak.index_zh_spot_em(symbol="沪深重要指数"))
    record(G, "行业资金流排名（今日）", "东方财富", "盘中报告：板块资金",
           lambda: ak.stock_fund_flow_sector_rank_em(indicator="今日", sector_type="行业资金流"))
    record(G, "概念资金流排名（今日）", "东方财富", "盘中报告：板块资金",
           lambda: ak.stock_fund_flow_sector_rank_em(indicator="今日", sector_type="概念资金流"), quick=False)
    record(G, "大盘资金流", "东方财富", "盘中报告", ak.stock_fund_flow_market_em, quick=False)
    record(G, "分时数据 000001 一分钟", "东方财富", "盘中 K 线反应",
           lambda: ak.stock_zh_a_hist_min_em(symbol="000001", period="1",
                                             start_date=f"{dash(D1)} 09:30:00", end_date=f"{dash(D1)} 15:00:00"), quick=False)


def alt_tests(ak, D1, D2):
    """第二轮加测：东方财富连不上时的替代来源。"""
    G = "12 替代来源（第二轮加测）"
    today = bj_now().strftime("%Y%m%d")

    def yahoo(tickers):
        def fn():
            import yfinance as yf
            out, ok, rows = [], 0, 0
            for t in tickers:
                try:
                    df = yf.Ticker(t).history(period="max", interval="1d", auto_adjust=False)
                    if df is not None and len(df):
                        ok += 1
                        rows += len(df)
                        out.append(f"{t}：{df.index.min():%Y-%m-%d} 至 {df.index.max():%Y-%m-%d}，{len(df)} 行")
                    else:
                        out.append(f"{t}：空")
                except Exception as e:  # noqa: BLE001
                    out.append(f"{t}：失败 {clean(type(e).__name__)}")
                time.sleep(1)
            return {"rows": rows, "note": "；".join(out), "ok": ok > 0}
        return fn
    record(G, "离岸人民币 CNH=X（Yahoo）", "Yahoo", "汇率：风险警报、大势背景修正", yahoo(["CNH=X"]), timeout=180)
    record(G, "A股指数和个股（Yahoo）", "Yahoo", "指数、个股日线备用",
           yahoo(["000001.SS", "399001.SZ", "000300.SS", "399006.SZ", "000852.SS", "600519.SS"]), timeout=300)

    def idx_multi(fn_name, symbols):
        def fn():
            f = getattr(ak, fn_name)
            out, ok = [], 0
            for sym in symbols:
                try:
                    df = f(symbol=sym)
                    a, b = date_range(df)
                    if a:
                        ok += 1
                    out.append(f"{sym}：{a} 至 {b}，{0 if df is None else len(df)} 行")
                except Exception as e:  # noqa: BLE001
                    out.append(f"{sym}：失败 {clean(type(e).__name__)}")
                time.sleep(0.8)
            return {"rows": ok, "note": "；".join(out), "ok": ok > 0}
        return fn
    record(G, "指数日线（腾讯）", "腾讯", "指数备用（含成交量）",
           idx_multi("index_zh_daily_tx", ["sh000985", "sh000852", "sz399006", "sh000300"]), timeout=300)
    record(G, "指数日线（新浪）", "新浪", "指数备用（含成交量）",
           idx_multi("index_zh_daily_sina", ["sh000852", "sz399006", "sh000300", "sh000905"]), timeout=300)

    record(G, "分时数据 上证指数 1 分钟（新浪）", "新浪", "盘中 K 线反应",
           lambda: ak.stock_zh_a_hist_min_sina(symbol="sh000001", period="1"))
    record(G, "分时数据 600519 5 分钟（新浪）", "新浪", "盘中 K 线反应",
           lambda: ak.stock_zh_a_hist_min_sina(symbol="sh600519", period="5"))

    record(G, "行业资金流（同花顺，即时）", "同花顺", "板块资金流备用",
           lambda: ak.stock_fund_flow_industry_ths(symbol="即时"), timeout=200)
    record(G, "概念资金流（同花顺，即时）", "同花顺", "板块资金流备用",
           lambda: ak.stock_fund_flow_concept_ths(symbol="即时"), timeout=200)
    record(G, "申万二级行业列表（乐咕乐股）", "乐咕乐股", "主线候选：申万二级", ak.index_second_info_sw)

    record(G, f"上交所 ETF 份额 前一交易日 {D2}", "上交所", "稳市资金：份额晚多久公布",
           lambda: ak.fund_etf_scale_sse(date=D2))
    record(G, f"深交所融资融券汇总 前一交易日 {D2}", "深交所", "两融晚多久公布",
           lambda: ak.stock_margin_szse(date=D2))

    def em_retry():
        time.sleep(60)
        df = ak.stock_zh_a_hist_em(symbol="600519", period="daily", start_date="20260101", end_date=today)
        return df
    record(G, "东方财富等 60 秒后再试一次（个股日线）", "东方财富", "分辨是被限流还是被封", em_retry, timeout=200)


UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36"}


def round3_tests(ak, D1):
    """第三轮：离岸人民币、上交所 ETF 份额公布时滞、同花顺概念历史、全市场批量下载、退市股历史。"""
    import requests
    G = "13 第三轮"
    today = bj_now().strftime("%Y%m%d")

    # ---- 离岸人民币：Yahoo 换代码、新浪外汇；在岸人民币作后备
    def yahoo_one(t):
        def fn():
            import yfinance as yf
            df = yf.Ticker(t).history(period="max", interval="1d", auto_adjust=False)
            if df is None or not len(df):
                return {"ok": False, "note": f"{t}：空"}
            return {"rows": len(df), "first": f"{df.index.min():%Y-%m-%d}", "last": f"{df.index.max():%Y-%m-%d}"}
        return fn
    record(G, "离岸人民币 USDCNH=X（Yahoo）", "Yahoo", "离岸人民币：方案一", yahoo_one("USDCNH=X"), timeout=120)
    record(G, "在岸人民币 CNY=X（Yahoo）", "Yahoo", "人民币汇率：后备", yahoo_one("CNY=X"), timeout=120)

    def sina_fx(sym):
        def fn():
            url = (f"https://vip.stock.finance.sina.com.cn/forex/api/jsonp.php/var%20_{sym}=/"
                   f"NewForexService.getDayKLine?symbol={sym}")
            r = requests.get(url, headers={**UA, "Referer": "https://finance.sina.com.cn/"}, timeout=30)
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", r.text)
            if not dates:
                return {"ok": False, "note": f"HTTP {r.status_code}，{len(r.text)} 字节，没有找到日期"}
            return {"rows": len(dates), "first": min(dates), "last": max(dates)}
        return fn
    record(G, "离岸人民币 fx_susdcnh 日线（新浪外汇）", "新浪", "离岸人民币：方案二", sina_fx("fx_susdcnh"))

    def fred(series):
        def fn():
            r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}", headers=UA, timeout=60)
            lines = [x for x in r.text.splitlines()[1:] if x and not x.endswith(",.") and not x.endswith(",")]
            if not lines:
                return {"ok": False, "note": f"HTTP {r.status_code}"}
            return {"rows": len(lines), "first": lines[0][:10], "last": lines[-1][:10]}
        return fn
    record(G, "在岸人民币 DEXCHUS（美联储 FRED）", "FRED", "人民币汇率回测：后备", fred("DEXCHUS"))
    record(G, "人民币外汇即期报价（外汇交易中心）", "外汇交易中心", "在岸人民币：每天的后备", ak.fx_spot_quote)

    # ---- 上交所 ETF 份额：往前查 8 个交易日，看晚几天公布；再看不带日期时给的是哪天
    try:
        cal = run_with_timeout(ak.calendar_trade_date_hist_sina, 60)
        days = [d.strftime("%Y%m%d") for d in sorted(pd.to_datetime(cal["trade_date"]).dt.date) if d.strftime("%Y%m%d") <= D1][-8:]
    except Exception:
        days = []

    def sse_lag():
        got, miss = [], []
        for d in reversed(days):
            try:
                df = ak.fund_etf_scale_sse(date=d)
                (got if df is not None and len(df) else miss).append(d)
            except Exception:
                miss.append(d)
            time.sleep(0.8)
        latest_ok = got[0] if got else None
        lag = days[::-1].index(latest_ok) if latest_ok else None
        EXTRA["sse_etf_latest"] = latest_ok
        note = (f"最近 {len(days)} 个交易日里有数据的：{', '.join(sorted(got)) or '无'}；没有的：{', '.join(sorted(miss)) or '无'}。"
                + (f"最新一天是 {latest_ok}，比最近交易日晚 {lag} 个交易日" if latest_ok else ""))
        return {"rows": len(got), "note": note, "ok": bool(got)}
    record(G, "上交所 ETF 份额公布时滞（最近 8 个交易日）", "上交所", "稳市资金能否每天更新", sse_lag, timeout=200)

    def sse_latest():
        params = {"isPagination": "true", "pageHelp.pageSize": "50", "pageHelp.pageNo": "1", "pageHelp.beginPage": "1",
                  "pageHelp.cacheSize": "1", "pageHelp.endPage": "1", "sqlId": "COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L"}
        r = requests.get("https://query.sse.com.cn/commonQuery.do", params=params,
                         headers={**UA, "Referer": "https://www.sse.com.cn/"}, timeout=30)
        res = r.json().get("result") or []
        ds = sorted({str(x.get("STAT_DATE", ""))[:10] for x in res if x.get("STAT_DATE")})
        return {"rows": len(res), "note": f"不带日期时返回的统计日期：{', '.join(ds) or '无'}", "ok": bool(res)}
    record(G, "上交所 ETF 份额（不带日期，取最新）", "上交所", "稳市资金能否每天更新", sse_latest)

    # 腾讯行情里 ETF 的总市值 ÷ 价格 = 份额，作为每天份额的后备
    def tx_etf():
        codes = ["sh510300", "sh510050", "sh512100", "sz159919", "sz159845", "sh588000"]
        r = requests.get("https://qt.gtimg.cn/q=" + ",".join(codes), headers=UA, timeout=20)
        r.encoding = "gbk"
        out = []
        for line in r.text.split(";"):
            if "~" not in line:
                continue
            f = line.split('"')[1].split("~") if '"' in line else []
            if len(f) < 74:
                out.append(f"字段只有 {len(f)} 个")
                continue
            try:
                price, mv = float(f[3]), float(f[45] or 0)
                shares = mv * 1e8 / price if price else 0
                out.append(f"{f[2]}：价格 {price}，总市值 {mv} 亿，推算份额 {shares / 1e8:.2f} 亿份；字段72/73 = {f[72]}/{f[73]}")
            except Exception as e:  # noqa: BLE001
                out.append(f"{f[2]}：解析失败 {type(e).__name__}")
        return {"rows": len(out), "note": "；".join(out), "ok": bool(out)}
    record(G, "腾讯行情推算 ETF 份额（6 只）", "腾讯", "稳市资金：每天份额的后备", tx_etf)

    def sse_510300():
        d = EXTRA.get("sse_etf_latest")
        if not d:
            return {"ok": False, "note": "上交所没有取到最近的份额，无法对照"}
        df = ak.fund_etf_scale_sse(date=d)
        row = df[df["基金代码"].astype(str) == "510300"]
        if not len(row):
            return {"ok": False, "note": "没有 510300"}
        return {"rows": 1, "note": f"{d} 上交所公布 510300 份额 {float(row['基金份额'].iloc[0]) / 1e8:.2f} 亿份（和上一项对照）"}
    record(G, "上交所公布的 510300 份额（对照）", "上交所", "检验腾讯推算的份额准不准", sse_510300)

    # ---- 同花顺概念：抽 20 个，看历史从哪年开始
    def ths_history():
        from bs4 import BeautifulSoup
        from akshare.stock.board import stock_board_concept_ths as m
        code_map = m._get_stock_board_concept_name_ths()
        names = list(code_map)
        wish = ["人工智能", "芯片概念", "锂电池", "机器人概念", "华为概念", "国企改革", "光伏概念", "新能源汽车", "军工", "低空经济"]
        picks = [n for n in wish if n in code_map]
        step = max(1, len(names) // 12)
        picks += [n for n in names[::step] if n not in picks]
        picks = picks[:20]
        js = m.py_mini_racer.MiniRacer()
        js.eval(m._get_file_content_ths("ths.js"))
        v = js.call("v")
        firsts, keys_seen, fails = [], set(), 0
        for n in picks:
            try:
                r = requests.get(f"https://q.10jqka.com.cn/gn/detail/code/{code_map[n]}/", headers=UA, timeout=30)
                inner = BeautifulSoup(r.text, "lxml").find("input", attrs={"id": "clid"})["value"]
                h = {**UA, "Referer": "http://q.10jqka.com.cn", "Cookie": f"v={v}"}
                r = requests.get(f"https://d.10jqka.com.cn/v4/line/bk_{inner}/01/last.js", headers=h, timeout=30)
                t = r.text
                obj = json.loads(t[t.find("{"): t.rfind("}") + 1])
                keys_seen.update(obj.keys())
                start = str(obj.get("start") or "")
                if not re.fullmatch(r"\d{8}", start):
                    start = ""
                    for y in range(2005, bj_now().year + 1):          # 没有 start 字段时逐年找第一年
                        r = requests.get(f"https://d.10jqka.com.cn/v4/line/bk_{inner}/01/{y}.js", headers=h, timeout=30)
                        m2 = re.search(r'"data":"(\d{8})', r.text)
                        if m2:
                            start = m2.group(1)
                            break
                        time.sleep(0.3)
                if start:
                    firsts.append((n, f"{start[:4]}-{start[4:6]}-{start[6:]}"))
                else:
                    fails += 1
            except Exception:
                fails += 1
            time.sleep(0.8)
        EXTRA["ths_concept_first_dates"] = firsts
        EXTRA["ths_last_js_keys"] = sorted(keys_seen)
        if not firsts:
            return {"ok": False, "note": f"{len(picks)} 个都没取到"}
        ys = sorted(int(f[:4]) for _, f in firsts)
        share = lambda y: sum(1 for x in ys if x < y) / len(ys)
        note = (f"共 {len(names)} 个概念，抽查 {len(picks)} 个，成功 {len(firsts)} 个；历史始于 2016 年以前的占 {share(2016):.0%}，"
                f"2019 年以前 {share(2019):.0%}，2021 年以前 {share(2021):.0%}；起始年份中位数 {ys[len(ys) // 2]}。"
                + "；".join(f"{n} {f}" for n, f in sorted(firsts, key=lambda x: x[1])))
        return {"rows": len(firsts), "first": min(f for _, f in firsts), "note": note}
    record(G, "同花顺概念板块历史长度（抽查 20 个）", "同花顺", "主线回测能回溯多远", ths_history, timeout=900)

    def ths_members():
        from bs4 import BeautifulSoup
        from akshare.stock.board import stock_board_concept_ths as m
        code_map = m._get_stock_board_concept_name_ths()
        n = "人工智能" if "人工智能" in code_map else next(iter(code_map))
        js = m.py_mini_racer.MiniRacer()
        js.eval(m._get_file_content_ths("ths.js"))
        h = {**UA, "Referer": "http://q.10jqka.com.cn", "Cookie": f"v={js.call('v')}"}
        r = requests.get(f"https://q.10jqka.com.cn/gn/detail/field/264648/order/desc/page/1/ajax/1/code/{code_map[n]}",
                         headers=h, timeout=30)
        soup = BeautifulSoup(r.text, "lxml")
        rows = soup.find_all("tr")
        pageinfo = soup.find("span", attrs={"class": "page_info"})
        return {"rows": max(0, len(rows) - 1), "note": f"{n} 第 1 页 {max(0, len(rows) - 1)} 只；页码 {pageinfo.text if pageinfo else '无'}",
                "ok": len(rows) > 1}
    record(G, "同花顺概念当前成分股（第 1 页）", "同花顺", "每天的题材标签", ths_members, timeout=200)

    # ---- 全市场批量下载速度（新浪、腾讯）、退市股历史、更早的指数
    def bulk(src):
        def fn():
            spot = EXTRA.get("tx_spot_codes")
            if spot is None:
                df = ak.stock_zh_a_spot_tx()
                col = "code" if "code" in df.columns else next(c for c in df.columns if "代码" in str(c))
                spot = sorted(str(x) for x in df[col])
                EXTRA["tx_spot_codes"] = spot
            allc = [c for c in spot if c[-6:][:1] in "036"]
            sample = allc[:: max(1, len(allc) // 20)][:20]
            ok, rows, t0 = 0, 0, time.time()
            for c in sample:
                c6 = c[-6:]
                sym = ("sh" if c6[0] == "6" else "sz") + c6
                try:
                    if src == "腾讯":
                        df = ak.stock_zh_a_hist_tx(symbol=sym, start_date="20160101", end_date=today)
                    else:
                        df = ak.stock_zh_a_hist_sina(symbol=sym, start_date="20160101", end_date=today)
                    if df is not None and len(df):
                        ok += 1
                        rows += len(df)
                except Exception:
                    pass
                time.sleep(0.5)
            per = (time.time() - t0) / max(1, len(sample))
            EXTRA[f"bulk_{src}"] = {"ok": ok, "tried": len(sample), "sec_per_stock": round(per, 2), "n_all": len(allc)}
            return {"rows": rows, "note": f"{ok}/{len(sample)} 只成功，平均每只 {per:.1f} 秒（含 0.5 秒间隔）；"
                                          f"全市场 {len(allc)} 只约 {per * len(allc) / 60:.0f} 分钟", "ok": ok > 0}
        return fn
    G14 = "14 第三轮补测"
    record(G14, "批量速度：20 只个股 2016 年起日线（腾讯）", "腾讯", "估算拉全市场历史要多久", bulk("腾讯"), timeout=600)
    record(G14, "批量速度：20 只个股 2016 年起日线（新浪）", "新浪", "估算拉全市场历史要多久", bulk("新浪"), timeout=600)

    def sse_depth():
        out, ok = [], 0
        for d in ("20150708", "20160104", "20180102", "20190102", "20200102", "20220104"):
            try:
                df = ak.fund_etf_scale_sse(date=d)
                n = 0 if df is None else len(df)
                ok += n > 0
                out.append(f"{d}：{n} 只")
            except Exception as e:  # noqa: BLE001
                out.append(f"{d}：无（{clean(type(e).__name__)}）")
            time.sleep(0.8)
        return {"rows": ok, "note": "；".join(out), "ok": ok > 0}
    record(G14, "上交所 ETF 份额历史能查到多早", "上交所", "稳市资金回测（2015、2018 等年份）", sse_depth, timeout=200)

    def delisted():
        df = ak.stock_info_sh_delist(symbol="沪市")
        col = next(c for c in df.columns if "代码" in str(c))
        codes = [str(x).zfill(6) for x in df[col]][:3]
        out, ok = [], 0
        for c in codes:
            for src, fn in (("腾讯", lambda c=c: ak.stock_zh_a_hist_tx(symbol="sh" + c, start_date="20050101", end_date=today)),
                            ("新浪", lambda c=c: ak.stock_zh_a_hist_sina(symbol="sh" + c, start_date="20050101", end_date=today))):
                try:
                    d = fn()
                    a, b = date_range(d)
                    out.append(f"{c}（{src}）：{a} 至 {b}" if a else f"{c}（{src}）：空")
                    ok += bool(a)
                except Exception as e:  # noqa: BLE001
                    out.append(f"{c}（{src}）：失败 {clean(type(e).__name__)}")
                time.sleep(0.5)
        return {"rows": ok, "note": "；".join(out), "ok": ok > 0}
    record(G, "已退市股票的历史日线（抽 3 只）", "腾讯/新浪", "回测含退市股、避免幸存者偏差", delisted, timeout=300)

    record(G, "中证全指 000985（中证指数官网，2005 年起）", "中证指数公司", "中证全指 2012 年以前的历史",
           lambda: ak.index_hist_csindex(symbol="000985", start_date="20050101", end_date=today))


def tushare_tests(D1):
    G = "10 Tushare（需要令牌）"
    token = os.environ.get("TUSHARE_TOKEN", "").strip()
    if not token:
        if ONLY and "10" not in ONLY:
            return
        RESULTS.append({"group": G, "name": "Tushare Pro", "source": "Tushare", "purpose": "付费备选",
                        "status": "skipped", "note": "没有设置令牌，跳过。是否购买等数据测试后再定。"})
        return
    try:
        import tushare as ts
    except Exception:
        RESULTS.append({"group": G, "name": "Tushare Pro", "source": "Tushare", "purpose": "付费备选",
                        "status": "skipped", "note": "没有安装 tushare 程序包，跳过。"})
        return
    pro = ts.pro_api(token)
    for nm, fn in (("交易日历", lambda: pro.trade_cal(exchange="SSE", start_date="20160101", end_date=D1)),
                   ("全市场日线（一天）", lambda: pro.daily(trade_date=D1)),
                   ("涨跌停列表（一天）", lambda: pro.limit_list_d(trade_date=D1)),
                   ("两融汇总", lambda: pro.margin(trade_date=D1)),
                   ("ETF 份额 510300", lambda: pro.fund_share(ts_code="510300.SH"))):
        record(G, nm, "Tushare", "付费备选", fn)


# ---------------------------------------------------------------- 网站直连


HOSTS = [
    ("push2.eastmoney.com", "https://push2.eastmoney.com/api/qt/clist/get?pn=1&pz=1&fs=m:1+t:2&fields=f12"),
    ("push2his.eastmoney.com", "https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.000001&klt=101&fqt=0&lmt=1&fields1=f1&fields2=f51"),
    ("datacenter-web.eastmoney.com", "https://datacenter-web.eastmoney.com/api/data/v1/get?reportName=RPT_MARGIN_MARGINTRADEDETAILS&columns=ALL&pageSize=1"),
    ("query.sse.com.cn（上交所）", "https://query.sse.com.cn/"),
    ("www.szse.cn（深交所）", "https://www.szse.cn/"),
    ("www.csindex.com.cn（中证指数）", "https://www.csindex.com.cn/"),
    ("www.swsresearch.com（申万）", "https://www.swsresearch.com/"),
    ("www.chinamoney.com.cn（外汇交易中心）", "https://www.chinamoney.com.cn/"),
    ("www.cffex.com.cn（中金所）", "http://www.cffex.com.cn/"),
    ("www.csrc.gov.cn（证监会）", "http://www.csrc.gov.cn/"),
    ("www.pbc.gov.cn（人民银行）", "http://www.pbc.gov.cn/"),
    ("hq.sinajs.cn（新浪行情）", "https://hq.sinajs.cn/list=sh000001"),
    ("qt.gtimg.cn（腾讯行情）", "https://qt.gtimg.cn/q=sh000001"),
    ("q.10jqka.com.cn（同花顺）", "https://q.10jqka.com.cn/"),
    ("legulegu.com（乐咕乐股）", "https://legulegu.com/"),
    ("api.tushare.pro", "https://api.tushare.pro/"),
]


def host_tests():
    import requests
    G = "11 网站直连"
    hdr = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
           "Referer": "https://finance.sina.com.cn/"}

    for name, url in HOSTS:
        def fn(url=url):
            r = requests.get(url, headers=hdr, timeout=15)
            return {"rows": None, "note": f"HTTP {r.status_code}，{len(r.content)} 字节",
                    "ok": r.status_code < 500 and r.status_code not in (401, 403, 451)}
        record(G, name, "直连", "看哪些网站从这里连得上", fn, quick=False)

    def baostock_port():
        s = socket.create_connection(("public-api.baostock.com", 10030), timeout=15)
        s.close()
        return {"rows": None, "note": "端口 10030 连得上"}
    record(G, "public-api.baostock.com:10030", "直连", "Baostock 服务器", baostock_port, quick=False)


# ---------------------------------------------------------------- 报告

STATUS_ZH = {"ok": "✅ 通过", "empty": "⚠️ 为空", "fail": "❌ 失败", "timeout": "❌ 超时", "skipped": "— 跳过"}


def write_outputs(out_dir: Path, env: str, started: dt.datetime, versions: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = started.strftime("%Y%m%d-%H%M")
    meta = {"env": env, "started_beijing": started.strftime("%Y-%m-%d %H:%M"),
            "finished_beijing": bj_now().strftime("%Y-%m-%d %H:%M"), "probe": VERSION, **versions,
            "recent_trading_day": EXTRA.get("recent_trading_day"), "prev_trading_day": EXTRA.get("prev_trading_day"),
            "calendar_source": EXTRA.get("calendar_source")}
    extra = {k: v for k, v in EXTRA.items() if k in ("bulk_em", "concept_first_dates", "sw2_count", "bulk_腾讯", "bulk_新浪",
                                                     "ths_concept_first_dates", "ths_last_js_keys", "sse_etf_latest")}
    bsx = EXTRA.get("baostock")
    if isinstance(bsx, dict):
        extra["baostock"] = {k: v for k, v in bsx.items() if k in ("day", "basic", "basic_delisted", "all_2016", "note")}
    payload = {"meta": meta, "results": RESULTS, "extra": extra}
    (out_dir / f"{env}_{stamp}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    n = {k: sum(1 for r in RESULTS if r["status"] == k) for k in STATUS_ZH}
    lines = [f"# A股数据可达性测试结果：{env}", "",
             f"- 运行时间（北京时间）：{meta['started_beijing']} 至 {meta['finished_beijing']}",
             f"- 最近一个已收盘交易日：{meta['recent_trading_day']}（{meta['calendar_source']}）",
             f"- 程序：{VERSION}；Python {versions['python']}；AkShare {versions['akshare']}；系统 {versions['os']}",
             f"- 合计 {len(RESULTS)} 项：通过 {n['ok']}，为空 {n['empty']}，失败 {n['fail'] + n['timeout']}，跳过 {n['skipped']}",
             "", "只含公开市场数据的测试情况，不含任何个人信息。", ""]
    group = None
    for r in RESULTS:
        if r["group"] != group:
            group = r["group"]
            lines += ["", f"## {group}", "", "| 测试项 | 来源 | 结果 | 行数 | 最早 | 最新 | 秒 | 说明 |", "|---|---|---|---|---|---|---|---|"]
        note = r.get("error") or r.get("note") or ""
        cells = [r["name"], r.get("source", ""), STATUS_ZH.get(r["status"], r["status"]),
                 "" if r.get("rows") is None else str(r["rows"]), r.get("first") or "", r.get("last") or "",
                 "" if r.get("seconds") is None else str(r["seconds"]), note.replace("|", "／")]
        lines.append("| " + " | ".join(cells) + " |")
    cf = EXTRA.get("concept_first_dates")
    if cf:
        lines += ["", "## 附：抽查的概念板块历史起点（东方财富）", ""]
        lines += [f"- {n}：{f}" for n, f in sorted(cf, key=lambda x: x[1])]
    md = "\n".join(lines) + "\n"
    (out_dir / f"{env}_{stamp}.md").write_text(md, encoding="utf-8")
    return out_dir / f"{env}_{stamp}.md"


# ---------------------------------------------------------------- 主程序


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="", help="只跑这些组，逗号分隔的组号，例如 2,9,13")
    ARGS = ap.parse_args()
    ONLY.update(x.strip() for x in ARGS.only.split(",") if x.strip())
    env = ARGS.env or ("github-actions" if os.environ.get("GITHUB_ACTIONS") == "true"
                       else "windows-pc" if os.name == "nt" else "other")
    out = Path(ARGS.out) if ARGS.out else Path(__file__).resolve().parents[1] / "results" / "probe"
    started = bj_now()
    print(f"A股数据可达性测试 · {VERSION} · 环境 {env} · 北京时间 {started:%Y-%m-%d %H:%M}\n")

    import akshare as ak
    versions = {"python": platform.python_version(), "akshare": getattr(ak, "__version__", "?"),
                "os": f"{platform.system()} {platform.release()}"}
    try:
        import baostock
        versions["baostock"] = getattr(baostock, "__version__", "?")
    except Exception:
        versions["baostock"] = "未安装"

    try:
        tests(ak)
    except Exception as e:  # noqa: BLE001 —— 任何意外都要把已有结果写出来
        RESULTS.append({"group": "程序", "name": "测试程序中途出错", "source": "", "purpose": "", "status": "fail",
                        "error": clean(f"{type(e).__name__}: {e}")})
    try:
        alt_tests(ak, EXTRA.get("recent_trading_day") or started.strftime("%Y%m%d"),
                  EXTRA.get("prev_trading_day") or started.strftime("%Y%m%d"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append({"group": "12 替代来源（第二轮加测）", "name": "加测中途出错", "source": "", "purpose": "",
                        "status": "fail", "error": clean(f"{type(e).__name__}: {e}")})
    try:
        round3_tests(ak, EXTRA.get("recent_trading_day") or started.strftime("%Y%m%d"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append({"group": "13 第三轮", "name": "第三轮中途出错", "source": "", "purpose": "",
                        "status": "fail", "error": clean(f"{type(e).__name__}: {e}")})
    try:
        tushare_tests(EXTRA.get("recent_trading_day") or started.strftime("%Y%m%d"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append({"group": "10 Tushare（需要令牌）", "name": "Tushare 测试出错", "source": "Tushare", "purpose": "",
                        "status": "fail", "error": clean(f"{type(e).__name__}: {e}")})
    host_tests()

    path = write_outputs(out, env, started, versions)
    ok = sum(1 for r in RESULTS if r["status"] == "ok")
    print(f"\n完成：{ok}/{len(RESULTS)} 项通过。结果文件：{path.name}（在 {path.parent.name} 文件夹里）")
    sys.stdout.flush()
    os._exit(0)   # 有卡住的后台线程时也直接结束


if __name__ == "__main__":
    main()
