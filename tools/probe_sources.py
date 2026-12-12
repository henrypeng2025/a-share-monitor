"""2026-12-12 一次性测试：找中证 2000、离岸人民币的当天数据源，量一下两融、ETF 份额取数要多久。

只读公开行情，结果写 results/probe/sources_<UTC时间>.md（只有行情片段和耗时，没有任何个人信息）。
用法：python tools/probe_sources.py
"""
from __future__ import annotations

import datetime as dt
import time
import traceback
from pathlib import Path

import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
OUT = Path(__file__).resolve().parents[1] / "results" / "probe"
lines: list[str] = []


def log(title: str, fn):
    t0 = time.time()
    try:
        r = fn()
        s = str(r).replace("\n", " ")[:400]
        lines.append(f"| {title} | 通过 | {time.time() - t0:.1f}s | `{s}` |")
    except Exception as e:  # noqa: BLE001
        lines.append(f"| {title} | 失败 | {time.time() - t0:.1f}s | `{type(e).__name__}: {str(e)[:200]}` |")
        traceback.print_exc()


def get(url, **kw):
    r = requests.get(url, headers={**UA, **kw.pop("headers", {})}, timeout=15, **kw)
    r.raise_for_status()
    return r.text


# 中证 2000：各家的代码写法都试一遍
for sym in ["sh932000", "sz932000", "csi932000", "s_sh932000"]:
    log(f"腾讯 {sym}", lambda s=sym: get("https://qt.gtimg.cn/q=" + s))
for sym in ["sh932000", "s_sh932000", "csi932000"]:
    log(f"新浪 {sym}", lambda s=sym: get("https://hq.sinajs.cn/list=" + s, headers={"Referer": "https://finance.sina.com.cn/"}))
log("东方财富 push2 实时 2.932000", lambda: get(
    "https://push2.eastmoney.com/api/qt/stock/get?secid=2.932000&fields=f43,f44,f45,f46,f47,f48,f57,f58,f60,f86"))
time.sleep(2)
log("东方财富 push2his 日线 2.932000", lambda: get(
    "https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=2.932000&klt=101&fqt=0&lmt=3"
    "&fields1=f1,f2,f3&fields2=f51,f52,f53,f54,f55,f56,f57"))


def csindex_last():
    import akshare as ak
    x = ak.index_hist_csindex(symbol="932000", start_date="20261201", end_date="20261212")
    return x.tail(2).to_dict("records")


log("中证官网 932000 日线（akshare）", csindex_last)


def em_spot():
    import akshare as ak
    x = ak.stock_zh_index_spot_em(symbol="中证系列指数")
    r = x[x["代码"].astype(str) == "932000"]
    return r.to_dict("records")


time.sleep(2)
log("东方财富 中证系列指数实时（akshare）", em_spot)

# 离岸人民币实时
log("新浪 fx_susdcnh 实时", lambda: get("https://hq.sinajs.cn/list=fx_susdcnh", headers={"Referer": "https://finance.sina.com.cn/"}))
log("腾讯 fxUSDCNH", lambda: get("https://qt.gtimg.cn/q=fxUSDCNH"))
time.sleep(2)
log("东方财富 push2 133.USDCNH", lambda: get(
    "https://push2.eastmoney.com/api/qt/stock/get?secid=133.USDCNH&fields=f43,f57,f58,f60,f86"))


# 两融、ETF 份额：量耗时（盘中要在 14:20 前写好）
def margin_sh():
    import akshare as ak
    x = ak.stock_margin_sse(start_date="20261201", end_date="20261211")
    return x.tail(2).to_dict("records")


def margin_sz():
    import akshare as ak
    x = ak.stock_margin_szse(date="20261211")
    return x.to_dict("records")


def etf():
    import akshare as ak
    x = ak.fund_etf_scale_sse(date="20261211")
    return f"{len(x)} 行，统计日期 {x.iloc[0].to_dict() if len(x) else None}"


log("上交所两融（akshare）", margin_sh)
log("深交所两融 12-11（akshare）", margin_sz)
log("上交所 ETF 份额 12-11（akshare）", etf)

OUT.mkdir(parents=True, exist_ok=True)
now = dt.datetime.now(dt.timezone.utc)
p = OUT / f"sources_{now:%Y%m%d-%H%M}.md"
p.write_text(f"# 数据源测试 {now:%Y-%m-%d %H:%M} UTC（GitHub Actions）\n\n| 项目 | 结果 | 耗时 | 返回片段 |\n|---|---|---|---|\n"
             + "\n".join(lines) + "\n", encoding="utf-8")
print(p.read_text(encoding="utf-8"))
