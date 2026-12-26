"""补齐两融历史里深市（和沪市）缺的交易日（用户 2026-12-22 同意，2026-12-26 做）。

历史来自金十，深市比沪市少约 200 天。这里按中证全指的交易日逐天对，缺的从深交所官网逐日取，沪市缺的从上交所取。
缺的补上；金十里前后跳变超过 4% 的日子也按深交所官网核对，对不上的以官网为准。取不到的列出来，不推算、不编。写进 misc_margin_sz_szse.parquet（和每天管线用的是同一个文件、同一种格式）。
检查：抽几天金十已有的日子，看深交所的数对不对得上；补完以后看每天的变化有没有跳。
输出 data/slow/margin_fill.json（只在这次运行里用）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in ("history", "validate", "daily"):
    sys.path.insert(0, str(ROOT / p))
import fetch as F  # noqa: E402
from common import UA, log, retry  # noqa: E402

URL = "https://www.szse.cn/api/report/ShowReport/data"
COLS = ["融资买入额", "融资余额", "融券卖出量", "融券余量", "融券余额", "融资融券余额"]


def szse(day: pd.Timestamp) -> dict | None:
    """深交所某一天的两融汇总（亿元）。返回里没有这一天的日期就当没取到。"""
    import requests

    def go():
        r = requests.get(URL, params={"SHOWTYPE": "JSON", "CATALOGID": "1837_xxpl", "txtDate": f"{day:%Y-%m-%d}", "tab1PAGENO": "1",
                                      "random": f"{np.random.rand():.12f}"},
                         headers={**UA, "Referer": "https://www.szse.cn/disclosure/margin/margin/index.html"}, timeout=(8, 12))
        r.raise_for_status()
        return r.json()

    j = retry(go, tries=3, wait=1.5)[0]
    if not j.get("data"):
        return None
    if f"{day:%Y-%m-%d}" not in json.dumps(j.get("metadata", {}), ensure_ascii=False):
        return None
    vals = [str(v).replace(",", "") for v in j["data"][0].values()]
    if len(vals) != len(COLS):
        raise RuntimeError(f"深交所返回 {len(vals)} 列，应为 {len(COLS)} 列")
    return dict(zip(COLS, vals))


def days_of(name: str, col: str) -> pd.DatetimeIndex:
    x = F._read(name)
    if not len(x):
        return pd.DatetimeIndex([])
    ok = pd.to_numeric(x["融资余额"], errors="coerce").notna()
    d = pd.to_datetime(x.loc[ok, col].astype(str).str.slice(0, 10), format="mixed", errors="coerce").dropna()
    return pd.DatetimeIndex(sorted(set(d.dt.normalize())))


def runs(days: list[pd.Timestamp], cal: pd.DatetimeIndex) -> list[str]:
    """把缺的日子按交易日连成段。"""
    pos = cal.get_indexer(days)
    out, i = [], 0
    while i < len(pos):
        k = i
        while k + 1 < len(pos) and pos[k + 1] == pos[k] + 1:
            k += 1
        a, b = days[i], days[k]
        out.append(f"{a:%Y-%m-%d}" if i == k else f"{a:%Y-%m-%d} 至 {b:%Y-%m-%d}（{k - i + 1} 天）")
        i = k + 1
    return out


def main() -> int:
    sh = days_of("margin_sh_jin10", "日期").union(days_of("margin_sh_sse", "信用交易日期"))
    sz = days_of("margin_sz_jin10", "日期").union(days_of("margin_sz_szse", "日期"))
    lo, hi = pd.Timestamp("2010-03-31"), min(sh.max(), sz.max())
    cal = pd.DatetimeIndex(F.trade_calendar())                    # 指数数据里混进了几个周末，以交易日历为准
    cal = cal[(cal >= lo) & (cal <= hi)]
    miss_sz, miss_sh = sorted(set(cal) - set(sz)), sorted(set(cal) - set(sh))
    log(f"交易日 {len(cal)}；深市缺 {len(miss_sz)}，沪市缺 {len(miss_sh)}")

    # 对一下口径：金十已有的日子里均匀抽 12 天
    jz = F._read("margin_sz_jin10")
    jz = pd.Series(pd.to_numeric(jz["融资余额"], errors="coerce").values, index=pd.to_datetime(jz["日期"])).dropna()
    jz = jz[~jz.index.duplicated()].sort_index()
    check = []
    for d in jz.index[np.linspace(len(jz) * 0.15, len(jz) - 1, 12).astype(int)]:
        v = szse(d)
        check.append({"date": f"{d:%Y-%m-%d}", "jin10": float(jz[d]), "szse_yi": None if v is None else float(v["融资余额"])})
        time.sleep(0.5)
    got = [c for c in check if c["szse_yi"]]
    ratio = [c["szse_yi"] * 1e8 / c["jin10"] for c in got]
    k = float(np.median(ratio)) if ratio else float("nan")       # 金十可能用元或别的单位，只看比例是不是同一个常数
    same = bool(ratio) and all(abs(r / k - 1) < 0.002 for r in ratio)
    log(f"口径核对：{len(got)}/{len(check)} 天取到，比例中位数 {k:.6g}，全部一致：{same}")
    if len(got) < 8 or not same:
        raise SystemExit(f"深交所和金十对不上，停止：{check}")

    # 金十里跳得不正常的日子（2012 年以来，和前后各一个交易日比都差 4% 以上），用官网的数核对
    r = jz[jz.index >= "2012-01-01"]
    odd = r.index[((r / r.shift(1) - 1).abs() > 0.04) | ((r / r.shift(-1) - 1).abs() > 0.04)]
    fixed = []
    rows, failed = [], []
    for d in odd:
        v = szse(d)
        if v and abs(float(v["融资余额"]) * 1e8 / jz[d] - 1) > 0.001:
            fixed.append({"date": f"{d:%Y-%m-%d}", "ratio_old_to_official": round(float(jz[d] / (float(v["融资余额"]) * 1e8)), 3)})
            rows.append({"日期": f"{d:%Y%m%d}", **v})
        time.sleep(0.5)
    n_fixed = len(rows)
    log(f"跳变核对 {len(odd)} 天，改正 {n_fixed} 天：{fixed}")
    for i, d in enumerate(miss_sz, 1):
        try:
            v = szse(d)
        except Exception as e:  # noqa: BLE001
            log(f"{d:%Y-%m-%d}：{type(e).__name__} {str(e)[:100]}")
            v = None
        if v is None or not (float(v["融资余额"]) > 0):
            failed.append(d)
            if len(failed) >= 8:                                  # 对方不通就早点停，别一天一天耗着
                raise SystemExit(f"深交所连不上（{len(failed)} 天没取到），停止，什么都不写")
        else:
            rows.append({"日期": f"{d:%Y%m%d}", **v})
        if i % 50 == 0:
            log(f"{i}/{len(miss_sz)}")
        time.sleep(0.5)
    if rows:
        F._append("margin_sz_szse", pd.DataFrame(rows), ["日期"], "日期")
    sh_added = 0
    if miss_sh:
        import akshare as ak
        for d in miss_sh:
            try:
                x = ak.stock_margin_sse(start_date=f"{d:%Y%m%d}", end_date=f"{d:%Y%m%d}")
                sh_added += F._append("margin_sh_sse", x, ["信用交易日期"], "信用交易日期")
            except Exception as e:  # noqa: BLE001
                log(f"沪市 {d:%Y-%m-%d}：{type(e).__name__}")
            time.sleep(0.5)

    from states import read_margin
    mg = read_margin()["bal"].reindex(cal)
    chg = mg.pct_change(fill_method=None).abs()
    late = chg[chg.index >= "2012-01-01"]                       # 2010–2011 刚开始，余额很小，每天变化本来就大
    jumps = {f"{d:%Y-%m-%d}": round(float(v), 3) for d, v in late[late > 0.06].items()}
    rep = {"calendar_days": len(cal), "through": f"{hi:%Y-%m-%d}", "missing_sz": len(miss_sz), "missing_sz_runs": runs(miss_sz, cal),
           "filled_sz": len(rows) - n_fixed, "odd_checked": len(odd), "corrected_sz": fixed, "failed_sz": [f"{d:%Y-%m-%d}" for d in failed], "missing_sh": [f"{d:%Y-%m-%d}" for d in miss_sh], "filled_sh": sh_added,
           "unit_check_days": len(got), "unit_check_ok": same, "days_without_balance_after": int(mg.isna().sum()),
           "max_daily_change_since_2012": round(float(late.max()), 4), "jumps_over_6pct": jumps,
           "filled_by_year": {str(y): int(n) for y, n in pd.Series([int(r["日期"][:4]) for r in rows[n_fixed:]]).value_counts().sort_index().items()} if len(rows) > n_fixed else {}}
    (ROOT / "data" / "slow").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "slow" / "margin_fill.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1), flush=True)
    if "--strict" in sys.argv and (failed or rep["days_without_balance_after"] or rep["max_daily_change_since_2012"] > 0.12):
        print("没补全或还有不正常的跳变：不写回缓存", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
