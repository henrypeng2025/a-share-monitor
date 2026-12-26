"""底部阶段在摘要、周报和重大事项检查里怎么显示（只管写法，不改任何判定和战绩）。

2026-12-26 用户选 A：市场底确认之后，阶段保留写"市场底确认（近 20 个交易日出现过：日期）"，另写今天三项条件成立几项。
之前每天只按当天的条件写，融资余额一项卡在门槛上时，会今天"市场底确认"、明天又退回"政策底已现"，看着像判断在反复。
确认日 = 条件由不成立变成立的那一天，和历史战绩的算法一样。

摘要 JSON 的 bottom 里：stage 是显示用的阶段；stage_today 是只按当天条件算的阶段；confirm_days 是近 20 个交易日的确认日。
2026-12-25 及以前的旧摘要没有后两项，stage 是当天条件，这里按 market_bottom_last 推出来。
"""
from __future__ import annotations

import datetime as dt

HOLD = 20                         # 确认之后保留显示的交易日数（含确认当天）
OLD_DAYS = 28                     # 旧摘要没有交易日列表，用 28 个日历日近似 20 个交易日
CONFIRMED = "市场底确认"
STAGES = ["未见底", "恐慌已现", "政策底已现", CONFIRMED]
# 当天摘要写错、后来查明的（当天的文件保留原样）
FIXED = {"2026-12-22": ("政策底已现", "当天摘要用的深市两融缺了几天，写成“市场底确认”；补齐后重算，当天条件不够（2026-12-26 查明）")}


def _b(j: dict | None) -> dict:
    return (j or {}).get("bottom") or {}


def today_stage(j: dict | None) -> str | None:
    """只按当天条件算的阶段。"""
    d = (j or {}).get("data_through")
    if d in FIXED:
        return FIXED[d][0]
    return _b(j).get("stage_today") or _b(j).get("stage")


def confirm_days(j: dict | None, earlier: list[dict] | None = None) -> list[str]:
    """近 20 个交易日里的确认日（YYYY-MM-DD，从早到晚）。旧摘要用它自己和更早几份的 market_bottom_last 推。"""
    b = _b(j)
    if "confirm_days" in b:
        return list(b["confirm_days"] or [])
    end = (j or {}).get("data_through")
    if not end:
        return []
    got = {_b(x).get("market_bottom_last") for x in [*(earlier or []), j]} - {None}
    lo = (dt.date.fromisoformat(end) - dt.timedelta(days=OLD_DAYS)).isoformat()
    return sorted(d for d in got if lo < d <= end)


def short(j: dict | None, earlier: list[dict] | None = None) -> str | None:
    return CONFIRMED if confirm_days(j, earlier) else today_stage(j)


def text(stage: str | None, days: list[str]) -> str:
    """市场底确认（近 20 个交易日出现过：12-10、12-18）"""
    if stage == CONFIRMED and days:
        return f"{CONFIRMED}（近 {HOLD} 个交易日出现过：{'、'.join(d[5:] for d in days)}）"
    return stage or "—"
