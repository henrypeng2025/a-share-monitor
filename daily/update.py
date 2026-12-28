"""每天运行（试运行阶段）：采集数据 → 算全市场统计、主线、各项状态 → 写出当天的数据摘要和报告草稿。

用法：python daily/update.py --mode close|intraday|weekly [--date YYYY-MM-DD] [--strict]
  close     盘后（北京 16:20 取数）：追加当天行情和其他数据，存回缓存，写盘后摘要
  intraday  盘中（北京 13:50 取数）：用当时的行情算一遍，写盘中摘要；不存回缓存
  close_backup  手动补跑用：当天盘后摘要已经完整就不跑，否则跑一次盘后
  weekly    周日：刷新申万行业归属和行业名称，写本周摘要
  --strict  定时启动时加上：行情日期不对或太旧就报错退出（让后面的时间点重跑），手动试跑不加
什么时候跑由 tools/should_run.py 判断（GitHub 的定时不准，启动时间排得很密；盘中跑完会接力发起盘后）。
休市日写 results/daily/status.json 后退出，当天其余各次不再启动，报告任务也据此知道今天休市。
原始数据只在 Actions 缓存里；仓库里只放 results/daily/ 下的汇总。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "daily"))
import fetch as F  # noqa: E402

OUT = ROOT / "results" / "daily"


def run(script: str, *args: str) -> None:
    F.log(f"运行 {script} {' '.join(args)}")
    subprocess.run([sys.executable, str(ROOT / script), *args], check=True)


def write_status(day: pd.Timestamp, **kw) -> None:
    """results/daily/status.json：这一天是不是交易日、盘中和盘后各在什么时候写好。闸门和报告任务都读它。"""
    p = OUT / "status.json"
    cur = {}
    if p.exists():
        try:
            cur = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            cur = {}
    if cur.get("date") != f"{day:%Y-%m-%d}":
        cur = {"date": f"{day:%Y-%m-%d}"}
    cur.update(kw)
    cur["checked_beijing"] = f"{F.now_bj():%Y-%m-%d %H:%M}"
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["close", "close_backup", "intraday", "weekly"])
    ap.add_argument("--date", default="")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    now = F.now_bj()
    day = pd.Timestamp(a.date) if a.date else pd.Timestamp(now.date())
    (F.CACHE / ".updated").unlink(missing_ok=True)       # 标记只表示“这一次更新过原始数据”，先清掉缓存里带来的旧标记
    if a.mode == "close_backup":
        # 备用的盘后：16:35 那次已经写出完整的当天盘后摘要就不再跑；没跑、失败或数据不全才补跑
        p = OUT / f"{day:%Y-%m-%d}_close.json"
        if p.exists():
            done = json.loads(p.read_text(encoding="utf-8"))
            if done.get("data_through") == f"{day:%Y-%m-%d}":
                F.log("今天的盘后摘要已经完整，备用这次不跑")
                return
        F.log("今天的盘后摘要没有或不完整，补跑")
        a.mode = "close"
    if a.strict:
        # 定时启动的几次可能同时到（GitHub 会把晚到的一起放出来），排在后面的那次到这里再看一眼，已经有了就不重复跑
        p = OUT / f"{day:%Y-%m-%d}_{a.mode}.json"
        if p.exists():
            try:
                done = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                done = {}
            if a.mode != "close" or done.get("data_through") == f"{day:%Y-%m-%d}":
                F.log(f"{p.name} 已经有了，这一次不跑")
                return
    fails: list[str] = []
    status: dict = {"mode": a.mode, "date": f"{day:%Y-%m-%d}", "run_beijing": f"{now:%Y-%m-%d %H:%M}"}
    marker = F.CACHE / ".updated"
    marker.unlink(missing_ok=True)

    if a.mode == "weekly":
        status["sw"] = F.update_sw(fails)
        try:
            F.sw_l2_names(fails)
        except Exception as e:  # noqa: BLE001
            fails.append(f"申万二级名称：{F.clean(e, 80)}")
        done = sorted(p.name[:10] for p in OUT.glob("????-??-??_close.json") if p.name[:10] <= f"{day:%Y-%m-%d}")
        if done:       # 周末再取一次指数：盘后没取到的那几个，中证官网这时已经有了（2026-12-26 起）
            try:
                status["index"] = F.update_index(pd.Timestamp(done[-1]), fails)
            except Exception as e:  # noqa: BLE001
                fails.append(f"周末补指数：{F.clean(e, 80)}")
        marker.write_text("weekly")
        status["fails"] = fails
        run("daily/digest.py", "--mode", "weekly", "--date", f"{day:%Y-%m-%d}", "--status", json.dumps(status, ensure_ascii=False))
        return

    try:
        cal = F.trade_calendar()
    except Exception as e:  # noqa: BLE001
        cal = []
        fails.append(f"交易日历：{F.clean(e, 80)}")
    cal_through = f"{cal[-1]:%Y-%m-%d}" if cal else None
    td = F.is_trading_day(day, cal)
    if td is False:
        F.log(f"{day:%Y-%m-%d} 不是交易日（交易日历），退出")
        write_status(day, trading_day=False, basis="交易日历", calendar_through=cal_through)
        return
    q = F.stock_quotes()
    qday = q["ts"].dropna().dt.normalize().mode()
    qday = qday.iloc[0] if len(qday) else None
    status["quote_time"] = f"{q['ts'].max():%Y-%m-%d %H:%M}" if len(q) else ""
    if qday is not None and qday != day:
        if td is None:
            # 交易日历没覆盖到这一天，行情也不是这一天的：多半是休市，先记下，一小时后还会再看一次
            F.log(f"{day:%Y-%m-%d}：交易日历没覆盖到，行情日期是 {qday:%Y-%m-%d}，按休市处理，退出")
            write_status(day, trading_day=None, basis=f"交易日历没覆盖到这一天，行情日期是 {qday:%Y-%m-%d}",
                         calendar_through=cal_through)
            return
        msg = f"交易日历说 {day:%Y-%m-%d} 是交易日，但行情日期是 {qday:%Y-%m-%d}"
        if a.strict:
            raise SystemExit(msg + "，停止（后面的时间点会重跑）")
        F.log(msg + "，退出")
        return
    if len(q) < 4000:
        raise SystemExit(f"腾讯行情只取到 {len(q)} 只，太少，停止（不写半截数据）")
    if a.mode == "close" and q["ts"].max().hour < 15:
        raise SystemExit("还没收盘的行情，停止")
    if a.mode == "intraday" and a.strict:
        age = (pd.Timestamp(now.replace(tzinfo=None)) - q["ts"].max()).total_seconds() / 60
        if age > 20:
            raise SystemExit(f"盘中行情是 {age:.0f} 分钟前的，太旧，停止（后面的时间点会重跑）")
    if a.mode == "close":
        prev = OUT / f"{day:%Y-%m-%d}_close.json"
        n = 0
        if prev.exists():
            try:
                n = int((json.loads(prev.read_text(encoding="utf-8")).get("status") or {}).get("attempt") or 1)
            except Exception:  # noqa: BLE001
                n = 1
        status["attempt"] = n + 1

    if not (ROOT / "data" / "manual" / "sw_l2_names.csv").exists():
        try:
            F.sw_l2_names(fails)
        except Exception as e:  # noqa: BLE001
            fails.append(f"申万二级名称：{F.clean(e, 80)}")

    q[["code", "name"]].to_parquet(F.CACHE / "names.parquet", index=False)
    status["stocks"] = F.append_stocks(q, day)
    if (status["stocks"].get("rows_today") or 0) < 4000:
        raise SystemExit(f"今天能用的个股行情只有 {status['stocks'].get('rows_today')} 只，太少，停止（不存回缓存）")
    status["index"] = F.update_index(day, fails)
    # 两融、上交所 ETF 份额前一交易日的数当天早上就公布了，盘中也取（2026-12-12 起；测过各只要几秒）。
    # 盘中取到的只用来写盘中摘要，不存回缓存；失败只记进 fails，不影响写摘要。
    for key, fn in (("margin", lambda: F.update_margin(day, cal, fails)), ("etf", lambda: F.update_etf(day, cal, fails)),
                    ("fx", lambda: F.update_fx(fails))):
        try:
            status[key] = fn()
        except Exception as e:  # noqa: BLE001
            fails.append(f"{key}：{F.clean(e, 80)}")
    if a.mode == "close":
        marker.write_text("close")
    status["us_level"] = F.us_level(fails)
    status["fails"] = fails
    run("validate/panel.py")
    run("validate/mainline.py")
    run("validate/states.py")
    run("daily/digest.py", "--mode", a.mode, "--date", f"{day:%Y-%m-%d}", "--status", json.dumps(status, ensure_ascii=False))
    if a.mode == "close":
        try:       # 账本只记录和对账，出错不影响摘要；没更新到的话周报会写明
            run("daily/ledger.py", "--date", f"{day:%Y-%m-%d}")
        except Exception as e:  # noqa: BLE001
            F.log(f"账本没写成：{F.clean(e, 120)}")
    write_status(day, trading_day=True, basis="行情", calendar_through=cal_through,
                 **{a.mode: {"quote_time": status["quote_time"], "written_beijing": f"{F.now_bj():%Y-%m-%d %H:%M}"}})


if __name__ == "__main__":
    main()
