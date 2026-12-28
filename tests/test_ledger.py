"""账本的自测（不联网，用造出来的数据）：python tests/test_ledger.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for d in ("daily", "validate"):
    sys.path.insert(0, str(ROOT / d))
import ledger as L  # noqa: E402
from top_tiers import first_passage  # noqa: E402

D = [f"{x:%Y-%m-%d}" for x in pd.bdate_range("2026-12-09", periods=90)]


def j(d, mb=None, pb="2026-10-19", new=False, hot=(), shock=False, cds=None):
    b = {"market_bottom_last": mb, "policy_bottom_last": pb}
    if cds is not None:
        b["confirm_days"] = cds
    return {"date": d, "data_through": d, "bottom": b, "shock": {"today": {"is_shock_day": shock}},
            "top": {"tier2_trend_break": {"new_today": new, "last_signal": d if new else None},
                    "tier1_mainline_overheat": [{"l2": k, "name": k} for k in hot]}}


# 找事件：上线前的不记；连续过热只记第一天，断一天再出现算新的一段；政策底看日期变了没有
days = [j(D[0], mb=D[0], hot=["A"]), j(D[1], mb=D[1], hot=["A"]), j(D[2], mb=D[1], hot=["A", "B"]), j(D[3], mb=D[1], new=True),
        j(D[4], mb=D[4], hot=["A"], shock=True), j(D[5], mb=D[4], pb=D[4])]
got = [(e["kind"], e["date"], e.get("l2")) for e in L.find_events(days)]
assert got == [("市场底确认", D[1], None), ("主线过热", D[2], "B"), ("趋势转坏", D[3], None), ("市场底确认", D[4], None), ("冲击日", D[4], None),
               ("主线过热", D[4], "A"), ("政策底", D[4], None)], got

# 先跌还是先涨：和历史检验的函数逐个核对
rng = np.random.default_rng(1)
for _ in range(300):
    v = np.cumprod(1 + rng.normal(0, 0.015, 40))
    want = first_passage(v)[0]
    assert {"先跌 5%": 1.0, "先涨 5%": 0.0, "都没碰到": None}[L.passage(v)] == (None if np.isnan(want) else want)
assert L.passage(np.array([1, 1.01, 1.02])) is None and L.passage(np.array([1, 0.94])) == "先跌 5%"
assert L.broke(np.array([1, 0.96])) is None and L.broke(np.array([1, 0.95])) is True and L.broke(np.r_[1, np.full(60, 0.96)]) is False

# 对账：没到期、满 20 日、满 60 日；记下的不再改
ix = pd.to_datetime(D[1:])
s = pd.Series(np.linspace(100, 188, 89), index=ix)               # 每天 +1 点
e = {"kind": "市场底确认", "date": D[1]}
L.settle(e, s[:10], None)
assert e["days"] == 9 and e["index_now"] == 0.09 and "index_r20" not in e and L.result(e) == "未到期，还差 51 个交易日", e
L.settle(e, s[:21], None)
assert e["index_r20"] == 0.2 and e.get("index_r60") is None and not L.closed(e)
L.settle(e, s[:70], None)
assert e["index_r60"] == 0.6 and L.closed(e) and L.result(e) == "涨了，应验"
L.settle(e, s * 2 - 100, None)                                    # 数据后来变了，满期的结果不动
assert e["index_r20"] == 0.2 and e["index_r60"] == 0.6
t = {"kind": "趋势转坏", "date": D[1]}
L.settle(t, s[:30], None)
assert L.result(t) == "还没再跌 5%，未到期，还差 31 个交易日"
L.settle(t, pd.Series([100, 94], index=ix[:2]), None)
assert L.result(t) == "又跌了 5% 以上，是真的"

# 强势股：选涨幅最大的 3 只；第二个交易日收盘起算；涨停、停牌注明；满 20 日后不再改
rows = pd.DataFrame({"code": list("abcde"), "r20": [0.1, 0.5, np.nan, 0.3, 0.2]})
top = L.pick_top3(rows, {"b": "乙"})
assert [(x["code"], x["name"]) for x in top] == [("b", "乙"), ("d", "d"), ("e", "e")]
h = {"kind": "主线过热", "date": D[1], "l2": "A", "name": "甲行业", "top3": top}
px = pd.concat([pd.DataFrame({"code": "b", "date": ix, "adj": np.r_[50, 10, np.full(87, 12.0)], "zt": np.r_[False, True, np.zeros(87, bool)]}),
                pd.DataFrame({"code": "d", "date": ix, "adj": 20.0, "zt": False}),
                pd.DataFrame({"code": "e", "date": ix[[0, 3, 4]], "adj": [10.0, 9.0, 9.5], "zt": False})])
L.settle_top3(h, px, s[:1])
assert "top3_start" not in h                                      # 报出当天还不起算
L.settle_top3(h, px, s[:5])
assert h["top3_start"] == D[2] and h["top3_days"] == 3 and not h["top3_done"]
b, d, x = h["top3"]
assert b["ret"] == 0.2 and b["note"] == "起算那天收盘涨停，买不进" and d["ret"] == 0 and d["vs_index"] == round(-3 / 101, 4), h
assert x["ret"] == -0.05 and x["note"] == "起算那天停牌", x        # 起算日停牌，用停牌前的 10
L.settle_top3(h, px, s[:22])
assert h["top3_days"] == 20 and h["top3_done"] and h["top3_index"] == round(20 / 101, 4) and h["top3"][2]["note"] == "起算那天停牌；期末停牌"
keep = dict(h["top3"][0])
L.settle_top3(h, px.assign(adj=1.0), s[:40])
assert h["top3"][0] == keep

# 复核后撤销；又找回来了就去掉标记
ev = [{"kind": "市场底确认", "date": D[1], "days": 3}, {"kind": "市场底确认", "date": D[4], "days": 0}]
L.mark_revoked(ev, j(D[5], cds=[D[1]]))
assert "revoked" not in ev[0] and ev[1]["revoked"] == D[5] and "撤销" in L.result(ev[1])
L.mark_revoked(ev, j(D[5], cds=[D[1], D[4]]))
assert "revoked" not in ev[1]

# 写出来：汇总、周报这一节、账本没跟上时要写明、没有账本时不报错
led = {"since": L.SINCE, "through": D[6], "events": [e, t, h], "closed_on": {f"{L.key(e)}|20": D[6], f"{L.key(h)}|top3": D[5]}}
w = "\n".join(L.weekly_lines(led, D[3], D[6]))
assert "本周到期：市场底确认" in w and "满 60 日的 1 次，其中上涨的 1 次" in w and "没跟上" not in w and "不是买入建议" in w, w
assert "没跟上本周最后一个交易日" in "\n".join(L.weekly_lines(led, D[3], D[8]))
assert "没有写出来" in "\n".join(L.weekly_lines(None, D[3], D[6]))
assert "不是买入建议" not in "\n".join(L.weekly_lines(led | {"closed_on": {}}, D[3], D[6]))      # 早就满期的强势股不再列表格
assert "冲击日：上线以来没有报出过" in L.render_all(led)
print("test_ledger：全部通过")
