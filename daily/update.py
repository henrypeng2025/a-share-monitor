"""每天运行（试运行阶段）：采集数据 → 算全市场统计、主线、各项状态 → 写出当天的数据摘要和报告草稿。

用法：python daily/update.py --mode close|intraday|weekly [--date YYYY-MM-DD]
  close     盘后（北京 16:35 左右跑）：追加当天行情和其他数据，存回缓存，写盘后摘要
  intraday  盘中（北京 14:05 左右跑）：用当时的行情算一遍，写盘中摘要；不存回缓存
  close_backup  备用（北京 17:20 左右）：16:35 那次没跑成或数据不全时补跑一次盘后
  weekly    周日：刷新申万行业归属和行业名称，写本周摘要
非交易日直接退出。原始数据只在 Actions 缓存里；仓库里只放 results/daily/ 下的汇总。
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["close", "close_backup", "intraday", "weekly"])
    ap.add_argument("--date", default="")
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
        marker.write_text("weekly")
        status["fails"] = fails
        run("daily/digest.py", "--mode", "weekly", "--date", f"{day:%Y-%m-%d}", "--status", json.dumps(status, ensure_ascii=False))
        return

    try:
        cal = F.trade_calendar()
    except Exception as e:  # noqa: BLE001
        cal = []
        fails.append(f"交易日历：{F.clean(e, 80)}")
    td = F.is_trading_day(day, cal)
    q = F.stock_quotes()
    qday = q["ts"].dropna().dt.normalize().mode()
    qday = qday.iloc[0] if len(qday) else None
    status["quote_time"] = f"{q['ts'].max():%Y-%m-%d %H:%M}" if len(q) else ""
    if td is False or (td is None and qday is not None and qday != day):
        F.log(f"{day:%Y-%m-%d} 不是交易日，退出")
        return
    if qday is not None and qday != day:
        F.log(f"行情日期是 {qday:%Y-%m-%d}，不是今天，退出")
        return
    if len(q) < 4000:
        raise SystemExit(f"腾讯行情只取到 {len(q)} 只，太少，停止（不写半截数据）")
    if a.mode == "close" and q["ts"].max().hour < 15:
        raise SystemExit("还没收盘的行情，停止")

    if not (ROOT / "data" / "manual" / "sw_l2_names.csv").exists():
        try:
            F.sw_l2_names(fails)
        except Exception as e:  # noqa: BLE001
            fails.append(f"申万二级名称：{F.clean(e, 80)}")

    q[["code", "name"]].to_parquet(F.CACHE / "names.parquet", index=False)
    status["stocks"] = F.append_stocks(q, day)
    status["index"] = F.update_index(day, fails)
    if a.mode == "close":
        status["margin"] = F.update_margin(day, cal, fails)
        status["etf"] = F.update_etf(day, cal, fails)
        status["fx"] = F.update_fx(fails)
        marker.write_text("close")
    status["us_level"] = F.us_level(fails)
    status["fails"] = fails
    run("validate/panel.py")
    run("validate/mainline.py")
    run("validate/states.py")
    run("daily/digest.py", "--mode", a.mode, "--date", f"{day:%Y-%m-%d}", "--status", json.dumps(status, ensure_ascii=False))


if __name__ == "__main__":
    main()
