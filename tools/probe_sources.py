"""一次性测试（只在 Actions 页面手动运行）：中证 2000 当天行情的后备来源，和交易日历有没有 2027 年。

2026-12-12 第一版测过：腾讯、新浪都没有 932000，东方财富 push2 有；两融、ETF 份额耗时也量过（结果在 results/probe/）。
2026-12-26 改成现在这样：push2 上线后 10 次盘后有 3 次返回空（12-14、12-17、12-25），找后备来源并量各自的失败率。
只读公开行情，结果写 results/probe/sources_<UTC时间>.md（只有行情片段、成功次数和耗时，没有任何个人信息）。
"""
from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
OUT = Path(__file__).resolve().parents[1] / "results" / "probe"
lines: list[str] = []


def many(title: str, fn, n: int = 6, gap: float = 1.5):
    ok, last, err, t0 = 0, "", "", time.time()
    for _ in range(n):
        try:
            last = str(fn()).replace("\n", " ").replace("|", "/")[:260]
            ok += 1
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:120]}".replace("|", "/")
        time.sleep(gap)
    lines.append(f"| {title} | {ok}/{n} | {(time.time() - t0) / n - gap:.1f}s | `{last or err}` |{(' ' + err) if ok and err else ''}")


def em(host: str):
    def go():
        r = requests.get(f"https://{host}/api/qt/stock/get?secid=2.932000&fields=f43,f48,f57,f58,f60,f86", headers=UA, timeout=15)
        d = r.json().get("data") or {}
        if not d.get("f43"):
            raise ValueError("data 为空")
        return d
    return go


def raw(url: str, need: str = "", **h):
    def go():
        r = requests.get(url, headers={**UA, **h}, timeout=15)
        r.raise_for_status()
        t = r.content.decode("gbk" if "gtimg" in url else "utf-8", errors="replace")
        if need and need not in t:
            raise ValueError("没有要的内容：" + t[:120])
        return t
    return go


for h in ["push2.eastmoney.com", "push2delay.eastmoney.com", "1.push2.eastmoney.com", "48.push2.eastmoney.com", "82.push2.eastmoney.com"]:
    many(f"东方财富 {h}", em(h))
many("东方财富 push2his 日线", raw("https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=2.932000&klt=101&fqt=0&end=20500101&lmt=3"
                               "&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57", need="klines"))
many("东方财富 push2 ulist", raw("https://push2.eastmoney.com/api/qt/ulist.np/get?fltt=2&secids=2.932000&fields=f2,f3,f6,f12,f14,f18,f124", need="932000"))
many("东方财富 push2delay ulist", raw("https://push2delay.eastmoney.com/api/qt/ulist.np/get?fltt=2&secids=2.932000&fields=f2,f3,f6,f12,f14,f18,f124", need="932000"))
many("中证官网 当日指数表现", raw("https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=932000&startDate=20261221&endDate=20261226", need="tradeDate"), n=3)
many("中证官网 分时", raw("https://www.csindex.com.cn/csindex-home/perf/index-perf-oneday?indexCode=932000", need="932000"), n=3)
many("百度股市通", raw("https://finance.pae.baidu.com/vapi/v1/getquotation?srcid=5353&pointType=string&group=quotation_index_minute&query=932000&code=932000&market_type=ab&newFormat=1&name=&finClientType=pc", need="932000"), n=3)
# 跟踪中证 2000 的 ETF（腾讯行情，几乎不失败）：指数当天取不到时，用 ETF 涨跌幅估算
for s, nm in [("sh563300", "华泰柏瑞"), ("sz159531", "南方"), ("sz159532", "易方达"), ("sz159533", "富国/汇添富")]:
    many(f"腾讯 {s} {nm} 中证2000ETF", raw(f"https://qt.gtimg.cn/q={s}", need='~'), n=2, gap=0.5)


def cal():
    import akshare as ak
    x = ak.calendar_trade_date_hist_sina()
    d = sorted(str(v)[:10] for v in x.iloc[:, 0])
    return f"到 {d[-1]}；2027 年 {sum(v >= '2027' for v in d)} 天；最后 5 天 {d[-5:]}"


many("交易日历（新浪，akshare）", cal, n=1)

OUT.mkdir(parents=True, exist_ok=True)
now = dt.datetime.now(dt.timezone.utc)
p = OUT / f"sources_{now:%Y%m%d-%H%M}.md"
p.write_text(f"# 数据源测试 {now:%Y-%m-%d %H:%M} UTC（GitHub Actions）\n\n| 项目 | 成功次数 | 平均耗时 | 返回片段 |\n|---|---|---|---|\n"
             + "\n".join(lines) + "\n", encoding="utf-8")
print(p.read_text(encoding="utf-8"))
