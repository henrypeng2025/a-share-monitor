"""深交所两融采集：第一次连接被断开也要取到；以前漏的要补；补不到的要报出来；当天没公布不算失败。"""
import sys
import types
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "daily"))
import fetch as F  # noqa: E402

CAL = list(pd.bdate_range("2026-12-01", "2026-12-25"))
COLS = ["融资买入额", "融资余额", "融券卖出量", "融券余量", "融券余额", "融资融券余额"]


def run(day, stored, broken=(), first_fails=True):
    store = {"margin_sh_sse": pd.DataFrame({"信用交易日期": ["20261201"], "融资余额": ["1"], "融资买入额": ["1"]}),
             "margin_sz_szse": pd.DataFrame({"日期": stored, **{c: ["7000"] * len(stored) for c in COLS}}),
             "margin_sz_jin10": pd.DataFrame()}
    calls = {"n": 0}

    def szse(date):
        calls["n"] += 1
        if first_fails and calls["n"] == 1:
            raise ConnectionResetError(104, "Connection reset by peer")
        if pd.Timestamp(date) >= day or f"{pd.Timestamp(date):%Y-%m-%d}" in broken:
            raise ValueError("Length mismatch")
        return pd.DataFrame({c: [7000.0] for c in COLS})

    ak = types.ModuleType("akshare")
    ak.stock_margin_sse = lambda start_date, end_date: pd.DataFrame({"信用交易日期": ["20261202"], "融资余额": ["1"], "融资买入额": ["1"]})
    ak.stock_margin_szse = szse
    sys.modules["akshare"] = ak
    F._read, F._write = lambda n: store.get(n, pd.DataFrame()).copy(), lambda n, d: store.__setitem__(n, d)
    F.time = types.SimpleNamespace(sleep=lambda s: None)
    import common
    common.time = types.SimpleNamespace(sleep=lambda s: None)
    fails = []
    F.update_margin(day, CAL, fails)
    return set(pd.to_datetime(store["margin_sz_szse"]["日期"]).dt.strftime("%m-%d")), fails


full = [f"{d:%Y-%m-%d}" for d in CAL]
got, fails = run(pd.Timestamp("2026-12-25"), [d for d in full[:-2]])                     # 只差前一天，第一次连接被断开
assert "12-24" in got and "12-25" not in got and not fails, (got, fails)
got, fails = run(pd.Timestamp("2026-12-25"), [d for d in full[:-1] if d[5:] not in ("12-14", "12-16", "12-18", "12-22")])   # 中间漏过的
assert {"12-14", "12-16", "12-18", "12-22"} <= got and not fails, (got, fails)
got, fails = run(pd.Timestamp("2026-12-25"), full[:-2], broken=("2026-12-24",))           # 真取不到要报
assert "12-24" not in got and fails == ["深交所两融没取到：12-24"], (got, fails)
print("test_update_margin 通过")
