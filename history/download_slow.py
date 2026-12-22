"""顶部第五次设计要用的慢指标：先看能不能免费取到、历史有多长（2026-12-22）。

只取三样，都是公开数据：
  pe    沪深 300 滚动市盈率（乐咕乐股）
  bond  中国 10 年期国债收益率（东方财富数据中心）
  sell  重要股东增减持明细（东方财富数据中心，2010 年起，按公告日）
写到 data/slow/（不进公开仓库，也不进每天管线用的缓存 data/cache/）。
公开仓库只留 results/probe/slow_*.md：行数、日期范围、每年条数。这一步不看指数之后的涨跌。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, UA, bj_now, clean, log, retry  # noqa: E402

SLOW = ROOT / "data" / "slow"
EM = "https://datacenter-web.eastmoney.com/api/data/v1/get"


def get_pe() -> pd.DataFrame:
    import akshare as ak
    d = retry(lambda: ak.stock_index_pe_lg(symbol="沪深300"))
    return pd.DataFrame({"date": pd.to_datetime(d["日期"]), "pe": pd.to_numeric(d["滚动市盈率"], errors="coerce")}).dropna()


def get_bond() -> pd.DataFrame:
    import akshare as ak
    fn = ak.bond_zh_us_yield_em
    d = retry(lambda: fn(start_date="20050101"))
    col = next(c for c in d.columns if "中国" in str(c) and "10年" in str(c) and "-" not in str(c))
    return pd.DataFrame({"date": pd.to_datetime(d["日期"]), "y10": pd.to_numeric(d[col], errors="coerce")}).dropna()


def get_ebs() -> pd.DataFrame:
    """乐咕乐股自己算的股债利差，只用来核对上面两样算出来的方向对不对。"""
    import akshare as ak
    d = retry(ak.stock_ebs_lg)
    return pd.DataFrame({"date": pd.to_datetime(d["日期"]), "ebs": pd.to_numeric(d["股债利差"], errors="coerce")}).dropna()


def get_sell() -> pd.DataFrame:
    """重要股东增减持：公告日、代码、方向、变动数量（万股）、占总股本比例（%）。"""
    import requests
    s = requests.Session()
    s.headers.update({**UA, "Referer": "https://data.eastmoney.com/executive/gdzjc.html"})
    base = {"sortColumns": "NOTICE_DATE,SECURITY_CODE,EITIME", "sortTypes": "-1,-1,-1", "pageSize": "500",
            "reportName": "RPT_SHARE_HOLDER_INCREASE", "columns": "ALL", "source": "WEB", "client": "WEB",
            "filter": "(NOTICE_DATE>='2009-01-01')"}

    def page(n):
        r = s.get(EM, params={**base, "pageNumber": str(n)}, timeout=40)
        r.raise_for_status()
        j = r.json()
        if not j.get("result"):
            raise RuntimeError(f"第 {n} 页没有结果：{j.get('message')}")
        return j["result"]

    first = retry(lambda: page(1))
    n = int(first["pages"])
    log(f"增减持共 {n} 页，列名：{sorted(first['data'][0].keys())}")
    rows = list(first["data"])
    for i in range(2, n + 1):
        rows += retry(lambda: page(i), tries=5)["data"]
        time.sleep(0.15)
        if i % 100 == 0:
            log(f"增减持 {i}/{n}")
    d = pd.DataFrame(rows)
    return d


def cover(name: str, d: pd.DataFrame, col: str) -> list[str]:
    s = pd.to_datetime(d[col], errors="coerce").dropna()
    by = s.dt.year.value_counts().sort_index()
    return [f"### {name}", "", f"- {len(d):,} 行，{s.min():%Y-%m-%d} 至 {s.max():%Y-%m-%d}",
            "- 每年行数：" + "，".join(f"{y} 年 {c:,}" for y, c in by.items()), ""]


def main() -> int:
    SLOW.mkdir(parents=True, exist_ok=True)
    L = ["# 慢指标数据测试（顶部第五次设计用）", "", f"时间（北京）：{bj_now():%Y-%m-%d %H:%M}。只看数据能不能取到、历史多长，不看指数涨跌。", ""]
    bad = 0
    got = {}
    for name, fn, col in (("沪深 300 滚动市盈率（乐咕乐股）", get_pe, "date"), ("10 年期国债收益率（东方财富）", get_bond, "date"),
                          ("股债利差（乐咕乐股，核对用）", get_ebs, "date"), ("重要股东增减持（东方财富）", get_sell, "NOTICE_DATE")):
        t = time.time()
        try:
            d = fn()
            key = fn.__name__[4:]
            for c in d.columns:
                if d[c].dtype == object:
                    d[c] = d[c].astype(str)
            d.to_parquet(SLOW / f"{key}.parquet", index=False)
            got[key] = d
            L += cover(name, d, col)
            if key == "sell":
                L += [f"- 列名：{', '.join(map(str, d.columns))}", "- 方向：" + "，".join(f"{k} {v:,}" for k, v in d["DIRECTION"].value_counts().items()), ""]
            L += [f"- 用时 {time.time() - t:.0f} 秒", ""]
        except Exception as e:  # noqa: BLE001
            bad += 1
            L += [f"### {name}", "", f"- ❌ 失败：{clean(e)}", ""]
    if {"pe", "bond", "ebs"} <= set(got):
        x = pd.merge_asof(got["pe"].sort_values("date"), got["bond"].sort_values("date"), on="date", tolerance=pd.Timedelta(days=10))
        x["erp"] = 100 / x["pe"] - x["y10"]
        x = x.merge(got["ebs"], on="date").dropna()
        L += [f"- 自己算的（1÷市盈率 − 国债收益率）和乐咕乐股的股债利差：{len(x):,} 天，相关系数 {x['erp'].corr(x['ebs']):.3f}", ""]
    out = ROOT / "results" / "probe" / f"slow_{bj_now():%Y%m%d-%H%M}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)
    return 1 if (bad and "--strict" in sys.argv) else 0


if __name__ == "__main__":
    sys.exit(main())
