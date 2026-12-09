"""闸门的自测：python tests/test_should_run.py（不依赖 pytest）。"""
import datetime as dt
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import should_run as S  # noqa: E402


def bj(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=S.BJ)


def run():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        d = lambda s: S.decide("schedule", "", "", bj(s), out)
        # 2026-12-10 是周四
        assert d("2026-12-10 08:40")["run"] is False
        x = d("2026-12-10 09:05")
        assert x["run"] and x["mode"] == "intraday" and x["until"] == S.at(dt.date(2026, 12, 10), dt.time(13, 50)), x
        x = d("2026-12-10 11:40")
        assert x["run"] and x["mode"] == "intraday" and x["until"] == S.at(dt.date(2026, 12, 10), dt.time(13, 50)), x
        x = d("2026-12-10 13:55")
        assert x["run"] and x["mode"] == "intraday" and x["until"] == 0, x
        x = d("2026-12-10 14:30")                               # 盘中时段过了：直接排盘后，等到 16:20
        assert x["run"] and x["mode"] == "close" and x["until"] == S.at(dt.date(2026, 12, 10), dt.time(16, 20)), x
        (out / "2026-12-10_intraday.json").write_text("{}")
        assert d("2026-12-10 13:55")["run"] is False
        x = d("2026-12-10 15:10")
        assert x["run"] and x["mode"] == "close" and x["until"] == S.at(dt.date(2026, 12, 10), dt.time(16, 20)), x
        x = d("2026-12-10 17:00")
        assert x["run"] and x["until"] == 0
        # 不完整：30 分钟内不重跑，之后重跑，满 4 次不再跑
        (out / "2026-12-10_close.json").write_text(json.dumps(
            {"data_through": "2026-12-09", "status": {"run_beijing": "2026-12-10 16:25", "attempt": 1}}))
        assert d("2026-12-10 16:40")["run"] is False
        assert d("2026-12-10 17:00")["run"] is True
        (out / "2026-12-10_close.json").write_text(json.dumps(
            {"data_through": "2026-12-09", "status": {"run_beijing": "2026-12-10 16:25", "attempt": 4}}))
        assert d("2026-12-10 18:00")["run"] is False
        # 完整
        (out / "2026-12-10_close.json").write_text(json.dumps({"data_through": "2026-12-10", "status": {}}))
        assert d("2026-12-10 17:00")["run"] is False
        # 次日凌晨补跑前一天；周一凌晨不补（前一天是周日）；周六凌晨补周五
        assert d("2026-12-11 02:00")["run"] is False            # 10 号已完整
        x = d("2026-12-12 02:00")                               # 周六凌晨，11 号（周五）没有
        assert x["run"] and x["mode"] == "close" and x["date"] == "2026-12-11" and x["until"] == 0, x
        assert d("2026-12-12 12:00")["run"] is False            # 周六白天
        assert d("2026-12-14 02:00")["run"] is False            # 周一凌晨
        # 周日
        x = d("2026-12-13 09:00")
        assert x["run"] and x["mode"] == "weekly" and x["date"] == "2026-12-13", x
        assert d("2026-12-13 19:00")["run"] is False
        (out / "2026-12-13_weekly.json").write_text("{}")
        assert d("2026-12-13 09:30")["run"] is False
        # 休市标记
        (out / "status.json").write_text(json.dumps({"date": "2027-01-01", "trading_day": False, "basis": "交易日历"}))
        assert d("2027-01-01 12:00")["run"] is False and d("2027-01-01 16:30")["run"] is False
        assert d("2027-01-02 03:00")["run"] is False            # 元旦当天休市，次日凌晨也不补
        # 说不准：一小时内不再看，一小时后再看
        (out / "status.json").write_text(json.dumps(
            {"date": "2027-02-11", "trading_day": None, "basis": "行情日期不是今天", "checked_beijing": "2027-02-11 13:52"}))
        assert d("2027-02-11 14:05")["run"] is False
        assert d("2027-02-11 15:30")["run"] is True
        # 手动
        x = S.decide("workflow_dispatch", "weekly", "", bj("2026-12-10 03:00"), out)
        assert x["run"] and x["mode"] == "weekly" and x["until"] == 0
        # 接力：盘中跑完后发起的盘后，等到 16:20
        x = S.decide("workflow_dispatch", "close", "2026-12-10", bj("2026-12-10 13:58"), out, until="16:20")
        assert x["run"] and x["mode"] == "close" and x["until"] == S.at(dt.date(2026, 12, 10), dt.time(16, 20)), x
    print("should_run 自测通过")


if __name__ == "__main__":
    run()
