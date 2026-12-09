"""定时采集的闸门：按北京时间判断这一次定时要不要真的运行、跑哪一种、要不要先等一会儿（只用标准库）。

为什么要有它：GitHub 的定时经常晚几十分钟到两小时，还会整次漏掉。
2026-12-09 实测：定在北京 14:25 的一次 16:23 才启动；定在 16:35、17:20 的两次一直没启动；
改成每 10 分钟一次以后，头一个多小时里一次也没启动。
所以 daily.yml 把启动时间排得很密，时段放得很宽，每次启动先到这里判断；不该跑的十几秒就结束。
只要上午 9 点到下午 2 点之间有一次定时真的启动了，当天的盘中和盘后就都有着落：
那一次等到 13:50 跑盘中，跑完由它自己再发起一次盘后（等到 16:20 取数），不再靠后面的定时。

时段（北京时间）：
  盘中  周一至周五 09:00–14:12  今天还没有盘中摘要就跑；13:50 之前启动的先等到 13:50 再取行情
  盘后  周一至周五 14:12–24:00  今天还没有完整的盘后摘要就跑；16:20 之前启动的先等到 16:20
  补跑  周二至周六 00:00–08:30  前一天的盘后摘要还没有或不完整就补跑（腾讯行情到次日开盘前都还是前一天的收盘数）
  周报  周日       08:00–17:45  今天还没有本周摘要就跑
休市日：update.py 按交易日历认定休市后写 results/daily/status.json，当天其余各次到这里直接结束。

防止重复和空转：
  - 已经有一次在跑或在等（查本工作流的运行记录）就不再启动第二次；
  - 最近 90 分钟里失败 3 次以上先停一停；
  - 盘后摘要不完整时隔 30 分钟再重跑，最多 4 次。

用法：python tools/should_run.py --event <事件名> [--mode ...] [--date ...] [--until HH:MM] [--auto true] [--repo owner/name] [--run-id N]
输出（写入 $GITHUB_OUTPUT，同时打印）：run=true|false、mode、date、until（要等到的时刻，Unix 秒；0 = 不等）、auto、reason
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

BJ = ZoneInfo("Asia/Shanghai")
T = dt.time
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "daily"

INTRADAY_FROM, INTRADAY_AT, INTRADAY_TO = T(9, 0), T(13, 50), T(14, 12)
CLOSE_AT = T(16, 20)             # 盘后时段从盘中时段结束（14:12）起算
LATE_TO = T(8, 30)
WEEKLY_FROM, WEEKLY_TO = T(8, 0), T(17, 45)
RETRY_GAP_MIN = 30        # 盘后摘要不完整时，隔多久再重跑
MAX_ATTEMPTS = 4          # 同一天的盘后最多跑几次
UNKNOWN_GAP_MIN = 60      # 交易日历没覆盖到、行情又不是今天的时，隔多久再看一次
FAIL_WINDOW_MIN, FAIL_MAX = 90, 3
ACTIVE = {"in_progress", "queued", "pending", "waiting", "requested"}


def load(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def mins_since(text: str, now: dt.datetime) -> float | None:
    try:
        t = dt.datetime.strptime(str(text)[:16], "%Y-%m-%d %H:%M").replace(tzinfo=BJ)
    except ValueError:
        return None
    return (now - t).total_seconds() / 60


def at(day: dt.date, t: dt.time) -> int:
    return int(dt.datetime.combine(day, t, tzinfo=BJ).timestamp())


def closed_today(day: dt.date, now: dt.datetime, out: Path) -> str | None:
    """这一天已经认定休市（或刚看过、还说不准）时返回原因。"""
    st = load(out / "status.json") or {}
    if st.get("date") != day.isoformat():
        return None
    if st.get("trading_day") is False:
        return f"{day} 休市（{st.get('basis', '交易日历')}）"
    if st.get("trading_day") is None and st.get("checked_beijing"):
        gap = mins_since(st["checked_beijing"], now)
        if gap is not None and 0 <= gap < UNKNOWN_GAP_MIN:
            return f"{day} 像是休市（{st.get('basis', '')}），{gap:.0f} 分钟前刚看过，稍后再看"
    return None


def want_close(day: dt.date, now: dt.datetime, out: Path, until: int) -> dict:
    why = closed_today(day, now, out)
    if why:
        return {"run": False, "reason": why}
    j = load(out / f"{day}_close.json")
    base = {"mode": "close", "date": day.isoformat(), "until": until}
    if j is None:
        return {"run": True, **base, "reason": f"{day} 还没有盘后摘要"}
    if j.get("data_through") == day.isoformat():
        return {"run": False, "reason": f"{day} 的盘后摘要已经完整"}
    st = j.get("status") or {}
    n = int(st.get("attempt") or 1)
    if n >= MAX_ATTEMPTS:
        return {"run": False, "reason": f"{day} 的盘后摘要不完整，已经跑过 {n} 次，不再重跑"}
    gap = mins_since(st.get("run_beijing", ""), now)
    if gap is not None and 0 <= gap < RETRY_GAP_MIN:
        return {"run": False, "reason": f"{day} 的盘后摘要不完整，{gap:.0f} 分钟前刚跑过，稍后再试"}
    return {"run": True, **base, "until": 0, "reason": f"{day} 的盘后摘要只到 {j.get('data_through')}，重跑"}


def decide(event: str, mode: str, date: str, now: dt.datetime, out: Path = OUT, until: str = "") -> dict:
    if event != "schedule":
        u = 0
        if until:
            try:
                hh, mm = until.split(":")
                u = at(now.date(), T(int(hh), int(mm)))
            except ValueError:
                u = 0
        return {"run": True, "mode": mode or "close", "date": date or "", "until": u,
                "reason": "手动或接力触发" + (f"，等到 {until}" if u else "，直接运行")}
    today, t, wd = now.date(), now.time(), now.weekday()
    if wd == 6:
        if WEEKLY_FROM <= t <= WEEKLY_TO:
            if (out / f"{today}_weekly.json").exists():
                return {"run": False, "reason": "本周摘要已经有了"}
            return {"run": True, "mode": "weekly", "date": today.isoformat(), "until": 0, "reason": "周日，写本周摘要"}
        return {"run": False, "reason": f"周日 {t:%H:%M} 不在周报时段"}
    if t < LATE_TO:
        prev = today - dt.timedelta(days=1)
        if prev.weekday() >= 5:
            return {"run": False, "reason": "前一天是周末"}
        d = want_close(prev, now, out, 0)
        if d["run"]:
            d["reason"] = "补跑：" + d["reason"]
        return d
    if wd >= 5:
        return {"run": False, "reason": "周六白天没有采集"}
    if INTRADAY_FROM <= t <= INTRADAY_TO:
        why = closed_today(today, now, out)
        if why:
            return {"run": False, "reason": why}
        if (out / f"{today}_intraday.json").exists():
            return {"run": False, "reason": "今天的盘中摘要已经有了"}
        until = at(today, INTRADAY_AT) if t < INTRADAY_AT else 0
        return {"run": True, "mode": "intraday", "date": today.isoformat(), "until": until,
                "reason": "今天还没有盘中摘要" + ("，先等到 13:50" if until else "")}
    if t > INTRADAY_TO:
        return want_close(today, now, out, at(today, CLOSE_AT) if t < CLOSE_AT else 0)
    return {"run": False, "reason": f"北京 {now:%a %H:%M} 不在任何采集时段"}


def other_runs(repo: str, run_id: str, now_utc: dt.datetime) -> str | None:
    """查本工作流最近的运行：有别的一次在跑或在等，或者最近连着失败，就返回原因。查不了就当没有。"""
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not (repo and token):
        return None
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/actions/workflows/daily.yml/runs?per_page=40",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            runs = json.loads(r.read().decode("utf-8")).get("workflow_runs", [])
    except Exception as e:  # noqa: BLE001
        print(f"查不了运行记录（{type(e).__name__}），按没有别的运行处理")
        return None
    fails = 0
    for x in runs:
        if str(x.get("id")) == str(run_id):
            continue
        try:
            age = (now_utc - dt.datetime.fromisoformat(x["created_at"].replace("Z", "+00:00"))).total_seconds() / 60
        except Exception:  # noqa: BLE001
            continue
        if x.get("status") in ACTIVE and 1.5 <= age <= 360:
            return f"已经有一次在跑或在等（{age:.0f} 分钟前启动）"
        if x.get("conclusion") == "failure" and age <= FAIL_WINDOW_MIN:
            fails += 1
    if fails >= FAIL_MAX:
        return f"最近 {FAIL_WINDOW_MIN} 分钟里失败了 {fails} 次，先停一停"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", default="manual")
    ap.add_argument("--mode", default="")
    ap.add_argument("--date", default="")
    ap.add_argument("--repo", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--until", default="")      # 手动或接力触发时：等到北京时间 HH:MM 再跑
    ap.add_argument("--auto", default="")       # 手动或接力触发时：true = 按定时的规矩跑（行情不对就报错、已有就不重复）
    a = ap.parse_args()
    v = os.environ.get("MONITOR_NOW_UTC", "").strip()
    now_utc = dt.datetime.fromisoformat(v.replace("Z", "+00:00")) if v else dt.datetime.now(dt.timezone.utc)
    d = decide(a.event, a.mode, a.date, now_utc.astimezone(BJ), until=a.until)
    if d["run"] and a.event == "schedule":
        why = other_runs(a.repo, a.run_id, now_utc)
        if why:
            d = {"run": False, "reason": why}
    lines = [f"run={'true' if d['run'] else 'false'}", f"mode={d.get('mode', '')}", f"date={d.get('date', '')}",
             f"until={d.get('until', 0)}", f"auto={'true' if (a.event == 'schedule' or a.auto == 'true') else 'false'}",
             f"reason={d['reason']}"]
    print(f"北京时间 {now_utc.astimezone(BJ):%Y-%m-%d %a %H:%M}")
    print("\n".join(lines))
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
