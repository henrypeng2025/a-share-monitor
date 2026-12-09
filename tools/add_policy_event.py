"""往政策事件表（data/manual/policy_events.csv）加一条事件：先检查，再写入，可选提交并推送。

政策事件是全系统唯一的主观输入（判定规则第 8 节）。这个工具只改这一个文件，
写之前逐项检查，任何一项不合格就拒绝并说明原因，不写任何东西。

检查：
  日期     YYYY-MM-DD；不能晚于今天（北京时间）；默认不能早于 14 天前（补录更早的加 --allow-old）
  类别     货币、财政、资本市场、稳市资金、地产、重要会议、产业政策、外部 之一
  事件     4–150 个字，不能有换行
  分数     −2 到 +2 的整数
  降温     0 或 1；降温类（官媒连续喊话、查场外配资、上调融资保证金比例、IPO 明显加速）的分数必须 ≤ 0
  来源     https:// 开头的链接
  不重复   同一来源链接已录过、或同一天同一类别已有一条，都拒绝（同一政策的后续细则不重复计分）
  隐私     写完后跑 tools/privacy_check.py，不通过就恢复原文件

用法：
  python tools/add_policy_event.py --date 2026-12-10 --category 货币 --event "央行宣布降准 0.5 个百分点" \
      --score 1 --cooling 0 --source https://www.pbc.gov.cn/... [--dry-run] [--push]
  --dry-run  只检查，不写
  --push     写入后 git pull --rebase、提交并推送（只提交这一个文件）
退出码：0 写入（或 --dry-run 检查通过）；1 拒绝或出错
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "manual" / "policy_events.csv"
HEADER = ["date", "category", "event", "score", "cooling", "source"]
CATEGORIES = ["货币", "财政", "资本市场", "稳市资金", "地产", "重要会议", "产业政策", "外部"]
MAX_AGE_DAYS = 14


def today_beijing() -> dt.date:
    return dt.datetime.now(ZoneInfo("Asia/Shanghai")).date()


def read_rows(path: Path = CSV) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def check(row: dict, rows: list[dict], today: dt.date, allow_old: bool = False) -> list[str]:
    """返回不合格的原因列表；空列表表示可以写入。"""
    errs = []
    try:
        d = dt.date.fromisoformat(row["date"])
    except ValueError:
        return [f"日期格式不对：{row['date']}（要 YYYY-MM-DD）"]
    if d > today:
        errs.append(f"日期 {d} 晚于今天（北京 {today}）")
    if not allow_old and (today - d).days > MAX_AGE_DAYS:
        errs.append(f"日期 {d} 早于 {MAX_AGE_DAYS} 天前；确实要补录加 --allow-old")
    if row["category"] not in CATEGORIES:
        errs.append(f"类别“{row['category']}”不在清单里：{'、'.join(CATEGORIES)}")
    ev = row["event"]
    if "\n" in ev or "\r" in ev:
        errs.append("事件里有换行")
    if not 4 <= len(ev) <= 150:
        errs.append(f"事件要 4–150 个字，现在 {len(ev)} 个")
    try:
        s = int(row["score"])
        if not -2 <= s <= 2:
            errs.append(f"分数 {s} 不在 −2 到 +2")
    except ValueError:
        errs.append(f"分数不是整数：{row['score']}")
        s = None
    if row["cooling"] not in ("0", "1"):
        errs.append(f"降温只能是 0 或 1：{row['cooling']}")
    elif row["cooling"] == "1" and s is not None and s > 0:
        errs.append("降温类事件的分数不能是正的")
    src = row["source"]
    if not src.startswith("https://") or " " in src or len(src) < 12:
        errs.append(f"来源要 https:// 开头的完整链接：{src[:80]}")
    for r in rows:
        if r.get("source", "").strip() == src:
            errs.append(f"这个来源已录过：{r['date']} {r['event'][:40]}")
        elif r.get("date") == row["date"] and r.get("category") == row["category"]:
            errs.append(f"同一天同一类别已有一条：{r['date']} {r['category']} {r['event'][:40]}"
                        "（同一政策的后续细则不重复计分；确实是另一件事，换个更准确的类别或日期）")
    return errs


def render(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=HEADER, lineterminator="\n")
    w.writeheader()
    for r in sorted(rows, key=lambda r: r["date"]):
        w.writerow({k: r.get(k, "") for k in HEADER})
    return buf.getvalue()


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def push(row: dict) -> None:
    rel = str(CSV.relative_to(ROOT))
    msg = f"政策事件：{row['date']} {row['category']} {row['score']:+d}".replace("+0", "0")
    for attempt in range(3):
        c = git("-c", "user.name=Claude", "-c", "user.email=noreply@anthropic.com", "commit", "-m", msg, "--", rel)
        if c.returncode != 0 and "nothing to commit" not in c.stdout + c.stderr:
            raise SystemExit(f"提交失败：{(c.stdout + c.stderr)[:200]}")
        p = git("push", "origin", "HEAD:main")
        if p.returncode == 0:
            print("已推送")
            return
        r = git("pull", "--rebase", "origin", "main")
        if r.returncode != 0:
            git("rebase", "--abort")
            raise SystemExit(f"推送失败且无法合并远端改动：{(p.stderr + r.stderr)[:200]}")
        time.sleep(3 * (attempt + 1))
    raise SystemExit("推送失败 3 次，放弃；本地已提交，下次推送会带上")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--date", required=True)
    ap.add_argument("--category", required=True)
    ap.add_argument("--event", required=True)
    ap.add_argument("--score", required=True)
    ap.add_argument("--cooling", default="0")
    ap.add_argument("--source", required=True)
    ap.add_argument("--allow-old", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args(argv)
    row = {"date": a.date.strip(), "category": a.category.strip(), "event": a.event.strip().replace(",", "，"),
           "score": str(a.score).strip().replace("+", ""), "cooling": str(a.cooling).strip(), "source": a.source.strip()}

    if a.push:
        r = git("pull", "--rebase", "origin", "main")
        if r.returncode != 0:
            print(f"拉取最新版本失败：{r.stderr[:200]}")
            return 1
    rows = read_rows()
    errs = check(row, rows, today_beijing(), a.allow_old)
    if errs:
        print("拒绝，没有写入：")
        for e in errs:
            print(f"  - {e}")
        return 1
    if a.dry_run:
        print(f"检查通过（--dry-run，没有写入）：{row['date']} {row['category']} {row['event']}（{int(row['score']):+d}）")
        return 0

    old = CSV.read_text(encoding="utf-8") if CSV.exists() else None
    CSV.parent.mkdir(parents=True, exist_ok=True)
    CSV.write_text(render(rows + [row]), encoding="utf-8")
    pc = subprocess.run([sys.executable, str(ROOT / "tools" / "privacy_check.py"), str(CSV)],
                        capture_output=True, text=True)
    if pc.returncode != 0:
        if old is None:
            CSV.unlink()
        else:
            CSV.write_text(old, encoding="utf-8")
        print(f"隐私检查没通过，已恢复原文件：{(pc.stdout + pc.stderr)[:200]}")
        return 1
    print(f"已写入：{row['date']} {row['category']} {row['event']}（{int(row['score']):+d}，降温 {row['cooling']}）")
    if a.push:
        push({**row, "score": int(row["score"])})
    return 0


if __name__ == "__main__":
    sys.exit(main())
