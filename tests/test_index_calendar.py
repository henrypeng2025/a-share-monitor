"""中证 2000 三个来源的切换、2027 年交易日历的自测（不联网）：python tests/test_index_calendar.py"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "daily"))
import fetch as F  # noqa: E402

day = pd.Timestamp("2026-12-25")
ok = lambda ts: {"price": 2479.69, "prev": 2570.99, "amount": 1.0, "ts": pd.Timestamp(ts)}
calls = []


def fake(em, delay, cs):
    calls.clear()

    def em_quote(secid, host="push2"):
        calls.append(host)
        v = em if host == "push2" else delay
        if isinstance(v, Exception):
            raise v
        return v

    def cs_quote(code):
        calls.append("cs")
        if isinstance(cs, Exception):
            raise cs
        return cs
    F.em_quote, F.cs_quote = em_quote, cs_quote
    return F.index_today("932000", "2.932000", day, pause=0)


empty = ValueError("Expecting value: line 1 column 1 (char 0)")          # 12-14、12-17、12-25 的真实报错
assert fake(ok("2026-12-25 16:15"), empty, empty)[1] == "em_quote" and calls == ["push2"]
assert fake(empty, ok("2026-12-25 16:15"), empty)[1] == "em_delay"
assert fake(empty, empty, ok("2026-12-25 16:29:57"))[1] == "csindex_quote"
assert fake(None, ok("2026-12-24 16:15"), ok("2026-12-25 16:29:57"))[1] == "csindex_quote"      # 前一天的不能当今天的
r, why = fake(empty, ok("2026-12-24 16:15"), None)
assert r is None and "em_quote" in why and "2026-12-24" in why and "csindex_quote" in why and len(calls) == 6, (why, calls)

# 日历：新浪只到 2026-12-31 时补上 2027 年
cal = list(pd.bdate_range("2026-12-01", "2026-12-31"))
x = F.extend_calendar(cal)
s = set(x)
T = pd.Timestamp
assert x[: len(cal)] == cal and x[-1] == T("2027-12-31")
assert T("2027-01-01") not in s and T("2027-01-04") in s
assert T("2027-02-04") in s and not any(T(f"2027-02-{d:02d}") in s for d in range(5, 15)) and T("2027-02-15") in s
assert T("2027-10-08") in s and not any(T(f"2027-10-{d:02d}") in s for d in range(1, 8))
assert T("2027-06-09") not in s and T("2027-09-15") not in s and T("2027-05-06") in s and T("2027-04-06") in s
assert all(d.weekday() < 5 for d in x) and all(T(c).weekday() < 5 for c in F.CLOSED_2027)
assert F.is_trading_day(T("2027-01-01"), x) is False and F.is_trading_day(T("2027-01-04"), x) is True
full = list(pd.bdate_range("2026-12-01", "2027-12-31"))
assert F.extend_calendar(full) == full and F.extend_calendar([]) == []            # 新浪已经有 2027 年就不动
print("test_index_calendar：全部通过")
