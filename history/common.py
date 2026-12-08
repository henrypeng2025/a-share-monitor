"""第 3 步历史数据下载的公用部分。

只下载公开的市场数据。下载下来的原始数据只存在 GitHub Actions 的缓存里（data/cache/，不进公开仓库），
公开仓库里只放由它算出的汇总统计和数据检查结果。
"""
from __future__ import annotations

import datetime as dt
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
RESULTS = ROOT / "results" / "history"
START = "2009-01-01"          # 2010–2015 参考样本 + 一年预热
BJ = dt.timezone(dt.timedelta(hours=8))
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36"}


def bj_now() -> dt.datetime:
    return dt.datetime.now(BJ)


def log(msg: str) -> None:
    print(f"[{bj_now():%H:%M:%S}] {msg}", flush=True)


def clean(text: str, limit: int = 200) -> str:
    s = re.sub(r"\?[^\s'\")]*", "?…", str(text))
    s = re.sub(r"Max retries exceeded with url: \S+", "", s)
    s = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "<ip>", s)
    return re.sub(r"\s+", " ", s).strip()[:limit]


def retry(fn, tries: int = 3, wait: float = 3.0):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(wait * (i + 1))
    raise last


# ---------------------------------------------------------------- 股票范围


def universe() -> pd.DataFrame:
    """沪深主板、创业板、科创板的全部股票，含已退市。返回 code（6 位）、sym（sh/sz 前缀）、delisted。"""
    import akshare as ak
    rows = {}
    spot = retry(ak.stock_zh_a_spot_tx)
    col = "code" if "code" in spot.columns else next(c for c in spot.columns if "代码" in str(c))
    for c in spot[col].astype(str):
        rows[c[-6:]] = False
    for fn, kw in ((ak.stock_info_sh_delist, {"symbol": "全部"}), (ak.stock_info_sz_delist, {"symbol": "终止上市公司"})):
        try:
            df = retry(lambda: fn(**kw))
            c = next(x for x in df.columns if "代码" in str(x))
            for x in df[c].astype(str):
                x = x.strip().zfill(6)
                rows.setdefault(x, True)
        except Exception as e:  # noqa: BLE001
            log(f"退市名单取不到：{clean(e)}")
    out = pd.DataFrame([{"code": k, "delisted": v} for k, v in rows.items()])
    out = out[out["code"].str.match(r"^(60|68|00|30)\d{4}$")].copy()     # 只要沪深 A 股（不含北交所、B 股）
    out["sym"] = out["code"].map(lambda c: ("sh" if c[0] == "6" else "sz") + c)
    return out.sort_values("code").reset_index(drop=True)


# ---------------------------------------------------------------- 新浪日线（保留前收盘价）

_JS = None


def _js():
    global _JS
    if _JS is None:
        from akshare.stock.quote import stock_zh_a_sina as m
        _JS = m.py_mini_racer.MiniRacer()
        _JS.eval(m.hk_js_decode)
    return _JS


def fetch_sina(sym: str) -> pd.DataFrame | None:
    """新浪不复权日线 + 前收盘价（交易所给的，已考虑除权）+ 流通股本。返回 None 表示新浪没有这只股票。"""
    import requests
    from akshare.stock.quote import stock_zh_a_sina as m
    r = requests.get(m.zh_sina_a_stock_hist_url.format(sym), headers=UA, timeout=30)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    raw = r.text.split("=")[1].split(";")[0].replace('"', "")
    df = pd.DataFrame(_js().call("d", raw))
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    keep = [c for c in ("date", "open", "high", "low", "close", "prevclose", "volume", "amount") if c in df.columns]
    df = df[keep].drop_duplicates("date").sort_values("date")
    for c in keep[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["date"] >= START]
    # 流通股本（按变动日期记录，向后填到每个交易日）
    try:
        r2 = requests.get(m.zh_sina_a_stock_amount_url.format(sym, sym), headers=UA, timeout=30)
        t = r2.text
        if "[" in t:
            body = t[t.find("["): t.rfind("]") + 1]
            sh = pd.DataFrame(m.jsonish.loads(body), columns=["date", "amount"])
            sh["date"] = pd.to_datetime(sh["date"], errors="coerce")
            sh["float_shares"] = pd.to_numeric(sh["amount"], errors="coerce") * 10000
            sh = sh.dropna(subset=["date"]).sort_values("date")[["date", "float_shares"]]
            df = pd.merge_asof(df.sort_values("date"), sh, on="date", direction="backward")
    except Exception:  # noqa: BLE001
        pass
    if "float_shares" not in df.columns:
        df["float_shares"] = float("nan")
    # 后复权因子：新浪日线里没有前收盘价，用复权因子算收益率和除权后的前收盘价（第 3 步计算时用）
    try:
        import akshare as ak
        f = ak.stock_zh_a_hist_sina(symbol=sym, adjust="hfq-factor")
        f["date"] = pd.to_datetime(f["date"], errors="coerce")
        f["hfq_factor"] = pd.to_numeric(f["hfq_factor"], errors="coerce")
        f = f.dropna().sort_values("date")[["date", "hfq_factor"]]
        df = pd.merge_asof(df.sort_values("date"), f, on="date", direction="backward")
        df["hfq_factor"] = df["hfq_factor"].bfill()
    except Exception:  # noqa: BLE001
        df["hfq_factor"] = float("nan")
    df["src"] = "sina"
    return df


def fetch_tx(sym: str) -> pd.DataFrame | None:
    """腾讯不复权日线（后备）。没有前收盘价，用上一日收盘代替（除权日会有误差，src 标为 tx）。"""
    import akshare as ak
    df = ak.stock_zh_a_hist_tx(symbol=sym, start_date=START.replace("-", ""), end_date=bj_now().strftime("%Y%m%d"))
    if df is None or df.empty:
        return None
    df = df.rename(columns={"日期": "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ("open", "high", "low", "close", "volume", "amount"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values("date")
    df["prevclose"] = df["close"].shift(1)
    df["float_shares"] = float("nan")
    df["hfq_factor"] = float("nan")
    df["src"] = "tx"
    cols = ["date", "open", "high", "low", "close", "prevclose", "volume", "amount", "float_shares", "hfq_factor", "src"]
    return df[[c for c in cols if c in df.columns]]


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log(f"写入 {path.name}：{len(df)} 行")


if __name__ == "__main__":
    sys.exit("这是公用模块，不能直接运行")
