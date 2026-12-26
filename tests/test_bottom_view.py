"""底部阶段的写法（2026-12-26 用户选 A）和“还差”几行的自测：python tests/test_bottom_view.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in ("tools", "daily"):
    sys.path.insert(0, str(ROOT / d))
import bottom_view as BV  # noqa: E402
import digest as DG  # noqa: E402
import highlight_check as HC  # noqa: E402


def j(date, stage, last=None, **kw):
    return {"date": date, "data_through": date, "bottom": {"stage": stage, "market_bottom_last": last, **kw},
            "top": {"tier2_trend_break": {}}, "decline": {}, "risk": {"level": "正常"}, "funds": {}}


# 旧摘要：没有 confirm_days，由 market_bottom_last 推；早几份的确认日也带上
d18, d25 = j("2026-12-18", "市场底确认", "2026-12-18"), j("2026-12-25", "政策底已现", "2026-12-18")
assert BV.confirm_days(d25) == ["2026-12-18"]
assert BV.confirm_days(d25, [j("2026-12-14", "市场底确认", "2026-12-10"), d18]) == ["2026-12-10", "2026-12-18"]
assert BV.short(d25) == "市场底确认" and BV.today_stage(d25) == "政策底已现"
assert BV.confirm_days(j("2027-02-20", "政策底已现", "2026-12-18")) == []          # 太久以前的不算
# 新摘要：以 confirm_days 为准，空就是没有
assert BV.short(j("2027-01-20", "政策底已现", "2026-12-18", confirm_days=[], stage_today="政策底已现")) == "政策底已现"
assert BV.text("市场底确认", ["2026-12-10", "2026-12-18"]) == "市场底确认（近 20 个交易日出现过：12-10、12-18）"
assert BV.text("政策底已现", []) == "政策底已现"
assert BV.today_stage(j("2026-12-22", "市场底确认", "2026-12-18")) == "政策底已现"      # 查明写错的那一天


def b(items, today, days=("2026-12-10", "2026-12-18"), since=None, gaps=None):
    s = BV.CONFIRMED if days else today
    return {"stage": s, "stage_text": BV.text(s, list(days)), "stage_today": today, "confirm_days": list(days), "since_confirm": since,
            "confirm_items": dict(zip("甲乙丙", items)), "gaps": gaps or {}}


x = "\n".join(DG.stage_lines(b((False, False, False), "政策底已现", since={"date": "2026-12-18", "days": 5, "ret": -0.0298, "trend_break_after": "2026-12-23"})))
assert "**市场底确认（近 20 个交易日出现过：12-10、12-18）**；今天三项条件成立 0 项（要两项），今天的条件不够" in x, x
assert "12-18 确认之后 5 个交易日，中证全指 -3.0%；**确认之后，12-23 又报出趋势转坏**" in x, x
x = "\n".join(DG.stage_lines(b((False, True, True), "市场底确认", since={"date": "2026-12-18", "days": 0, "ret": 0.0})))
assert "成立 2 项，够确认条件，今天是新的确认日" in x and "确认之后 0" not in x, x
x = "\n".join(DG.stage_lines(b((True, True, False), "未见底", days=())))
assert "**未见底**；今天三项条件成立 2 项，但近 60 个交易日没有出现过恐慌，不算确认" in x, x

# “还差”：已经达到的不再写还差（2026-12-18 的真实数字：第二项已成立）
g = {"index_to_ma60": 0.043, "amount_5_over_20": 0.85, "above20_now": 0.62, "above20_min20": 0.07, "margin_chg10": 0.005, "margin_chg_prior20": -0.033}
x = "\n".join(DG.gap_lines(b((False, True, True), "市场底确认", gaps=g)))
assert "第一项还差：中证全指还要涨 4.3% 才回到 60 日线；5 日均成交额是 20 日均的 0.85 倍（要 1.2 倍以上）" in x, x
assert "第二项已成立：站上 20 日线的个股现在 62.0%（已超过 60%），近 20 个交易日最低 7.0%（已低于 15%）" in x, x
assert "第三项已成立：融资余额近 10 个交易日 +0.50%" in x, x
g.update(above20_now=0.23, above20_min20=0.22, index_to_ma60=-0.01, amount_5_over_20=1.3)
x = "\n".join(DG.gap_lines(b((True, False, False), "政策底已现", gaps=g)))
assert "第一项已成立：中证全指已在 60 日线上方；5 日均成交额是 20 日均的 1.30 倍（已超过 1.2 倍）" in x, x
assert "第二项还差：站上 20 日线的个股现在 23.0%（要升到 60% 以上），近 20 个交易日最低 22.0%（最低要低于 15%）" in x, x

# 重大事项：保留期内条件时有时无不算阶段变化；新的确认日才算；确认日被撤销算【重大】，别的日子被改算只算【关注】
t = lambda c, p: [(e["level"], e["title"]) for e in HC.events(c, p, False)]
new = lambda d, today, days, last, **k: j(d, BV.CONFIRMED if days else today, last, confirm_days=days, stage_today=today, **k)
assert t(new("2026-12-28", "政策底已现", ["2026-12-10", "2026-12-18"], "2026-12-18"), d25) == []
assert t(new("2026-12-29", "市场底确认", ["2026-12-10", "2026-12-18", "2026-12-29"], "2026-12-29"),
         new("2026-12-28", "政策底已现", ["2026-12-10", "2026-12-18"], "2026-12-18")) == [("重大", "市场底确认")]
r = t(new("2027-01-20", "政策底已现", [], "2026-12-18"), new("2027-01-19", "政策底已现", ["2026-12-18"], "2026-12-18"))
assert r == [("关注", "底部阶段倒退：市场底确认 → 政策底已现")], r
rv = {"prev_date": "2026-12-29", "stage_then": "市场底确认", "stage_now": "政策底已现"}
r = t(new("2026-12-30", "政策底已现", ["2026-12-18"], "2026-12-18", review_prev=rv),
      new("2026-12-29", "市场底确认", ["2026-12-18", "2026-12-29"], "2026-12-29"))
assert r[0][0] == "重大" and "撤销" in r[0][1] and len(r) == 1, r
r = t(new("2026-12-30", "政策底已现", ["2026-12-18"], "2026-12-18", review_prev=rv),
      new("2026-12-29", "市场底确认", ["2026-12-18"], "2026-12-18"))
assert r[0][0] == "关注" and len(r) == 1, r
print("test_bottom_view：全部通过")
