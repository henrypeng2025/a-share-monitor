"""重大事项检查（只读，不联网，不改任何文件）。

用户 2026-12-15 要求：A 股报告里出现重大事情时在最前面 highlight。这个脚本只读 results/daily/ 里数据管线写好的
摘要（*_close.json、*_intraday.json），把"今天"和上一个交易日的盘后摘要比，找出变了什么，按两级列出：

  【重大】冲击日；市场底新确认，或第二天复核后撤销；顶部提示第二档（趋势转坏）新报出；这一轮下跌新跌满一档
          （10%、15%、20%……）；风险警报升到"踩踏"；美股监控系统规则等级新升到 L4 或 L5。
  【关注】某条主线新出现顶部提示第一档（主线过热）；底部阶段往前走一步（恐慌已现、政策底已现）；风险警报升到"警惕"；
          新出现疑似托底；大盘热度新到"大级别过热"；顶部提示第二档解除；底部阶段倒退。
  降低风险方向的变化另加【解除】标签。

政策事件（+2、−2、降温类）由报告当次录入，这个脚本看不到，由报告按指令自己补进框里。
市场底确认后，阶段保留 20 个交易日（2026-12-26 用户选 A，见 tools/bottom_view.py），期间当天条件够不够不算阶段变化；
确认日本身被复核撤销才算【重大】，确认日之后某一天的条件被改算只算【关注】。
只看变化：已经持续的状态（冲击评估期、趋势转坏生效中、下跌对照）列在"持续中"。
判定都沿用数据管线的现有规则，这里不新定任何数字。

用法（在仓库根目录）：
  python tools/highlight_check.py --mode close              # 盘后报告：今天盘后摘要和上一交易日盘后摘要比
  python tools/highlight_check.py --mode intraday           # 盘中报告：今天盘中摘要（临时值）和上一交易日盘后摘要比
  python tools/highlight_check.py --mode weekly             # 周报：本周每个交易日的事项回顾
  加 --date YYYY-MM-DD 可以按某一天回看（盘后、盘中用那天的摘要；周报用那个周日）。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT / "results" / "daily"
sys.path.insert(0, str(ROOT / "tools"))
import bottom_view as BV  # noqa: E402

STAGES = BV.STAGES
RISK = {"正常": 0, "警惕": 1, "踩踏": 2}
LV = {"L1": 1, "L2": 2, "L3": 3, "L4": 4, "L5": 5}


def load(name: str) -> dict | None:
    p = DAILY / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def close_dates() -> list[str]:
    return sorted(p.name[:10] for p in DAILY.glob("????-??-??_close.json"))


def prev_close(date: str) -> dict | None:
    ds = [d for d in close_dates() if d < date]
    return load(f"{ds[-1]}_close.json") if ds else None


def item(level, title, what, judge, rule, watch, tag=None):
    return {"level": level, "tag": tag, "title": title, "what": what, "judge": judge, "rule": rule, "watch": watch}


def g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k)
    return default if d is None else d


def events(cur: dict, prev: dict, provisional: bool) -> list[dict]:
    date, pdate = cur["date"], prev["date"]
    tmp = "（盘中临时值，以今晚的盘后报告为准）" if provisional else ""
    ev = []
    # 冲击日
    if g(cur, "shock", "today", "is_shock_day"):
        why = "；".join(g(cur, "shock", "today", "why", default=[])) or "见摘要“冲击评估”一节"
        ev.append(item("重大", "今天是冲击日" + tmp, f"北京 {date}：{why}", "按判定规则第 11 节达到冲击日标准",
                       "冲击之后没有稳定规律，只列事实（框里下面照摘要“冲击评估”一节逐条写）",
                       "冲击后 10 个交易日内每份报告都会跟踪"))
    # 市场底
    mb0, mb1 = g(prev, "bottom", "market_bottom_last"), g(cur, "bottom", "market_bottom_last")
    cds = BV.confirm_days(cur, [prev])
    if mb1 == date and mb0 != date:
        ev.append(item("重大", "市场底确认" + tmp, f"北京 {date}，" + (f"近 {BV.HOLD} 个交易日里第 {len(cds)} 次（{'、'.join(d[5:] for d in cds)}）" if len(cds) > 1 else
                                            f"底部阶段 {BV.short(prev)} → {BV.CONFIRMED}"),
                       "确认市场底的三项里至少两项成立（见摘要“底部”一节）", g(cur, "bottom", "record", default="历史战绩见摘要"),
                       "两融、上交所 ETF 份额第二天才公布，下一份盘后报告会用新数复核"))
    rv = g(cur, "bottom", "review_prev") or {}
    if rv and rv.get("stage_then") and rv.get("stage_now") and rv["stage_then"] != rv["stage_now"]:
        revoked = rv["stage_then"] == BV.CONFIRMED and mb0 == rv.get("prev_date") and mb1 != mb0      # 确认日本身被撤销
        ev.append(item("重大" if revoked else "关注", f"次日复核：{rv.get('prev_date')} 按当天条件的底部阶段由 {rv['stage_then']} 改为 {rv['stage_now']}"
                       + ("，那天的市场底确认撤销" if revoked else ""),
                       f"用新公布的两融（{rv.get('margin_now')}）、上交所 ETF 份额（{rv.get('etf_now')}）重算",
                       f"{rv.get('prev_date')} 的底部阶段 {rv['stage_then']} → {rv['stage_now']}",
                       "复核以新公布的数为准" + (f"；{'、'.join(d[5:] for d in cds)} 的市场底确认不受影响" if cds and not revoked else ""), "看报告“底部”一节"))
    # 底部阶段变化（不是当天新确认的市场底）
    s0, s1 = BV.short(prev), BV.short(cur, [prev])
    if s0 in STAGES and s1 in STAGES and s0 != s1 and not (mb1 == date and mb0 != date):
        fwd = STAGES.index(s1) > STAGES.index(s0)
        ev.append(item("关注", f"底部阶段{'往前走' if fwd else '倒退'}：{s0} → {s1}" + tmp,
                       f"北京 {date}" + (f"，近 {BV.HOLD} 个交易日没有新的市场底确认" if s0 == BV.CONFIRMED else ""),
                       f"底部阶段 {s0} → {s1}", "阶段顺序：未见底 → 恐慌已现 → 政策底已现 → 市场底确认",
                       "看报告“底部”一节里各项还差多少"))
    # 顶部提示第二档
    t2 = g(cur, "top", "tier2_trend_break") or {}
    if t2.get("new_today"):
        ev.append(item("重大", "顶部提示第二档·趋势转坏：报出" + tmp,
                       f"北京 {date}，距近 120 日高点 {t2.get('dd120_now', 0) * 100:.1f}%",
                       "第二档·趋势转坏报出", "两档顶部提示都没达到事先定的过关标准，只作提示（历史战绩照摘要原文）",
                       "解除进度见报告“顶部提示”一节"))
    if t2.get("last_reset") == date and g(prev, "top", "tier2_trend_break", "last_reset") != date:
        ev.append(item("关注", "顶部提示第二档·趋势转坏：解除" + tmp, f"北京 {date}，原因：{t2.get('last_reset_why') or '见摘要'}",
                       "第二档由生效变为解除", "只作提示的信号解除", "之后再次趋势转坏才会重新报出", tag="解除"))
    # 第一档主线过热：新出现的主线
    def names(d):
        out = []
        for x in g(d, "top", "tier1_mainline_overheat", default=[]) or []:
            out.append(x.get("name") if isinstance(x, dict) else str(x))
        return [n for n in out if n]
    new1 = [n for n in names(cur) if n not in names(prev)]
    if new1:
        ev.append(item("关注", f"顶部提示第一档·主线过热：{'、'.join(new1)}" + tmp, f"北京 {date}",
                       "主线热度 ≥ 0.90 且比近 60 日低点高 20% 以上", "两档顶部提示都没达到事先定的过关标准，只作提示（历史战绩照摘要原文）",
                       "看报告“主线”一节"))
    # 大级别过热
    if g(cur, "top", "big_overheat") and not g(prev, "top", "big_overheat"):
        ev.append(item("关注", "大盘热度：大级别过热" + tmp, f"北京 {date}，大盘热度 {g(cur, 'top', 'market_heat')}",
                       "大盘热度到大级别过热", "大盘最热时历史上多半还会再涨一段，不当卖点", "看报告“顶部提示”一节"))
    # 下跌新跌满一档
    r0, r1 = g(prev, "decline", "reached", default={}) or {}, g(cur, "decline", "reached", default={}) or {}
    for k in sorted(r1, key=lambda x: int(x)):
        if r1[k] == date and k not in r0:
            ev.append(item("重大", f"这一轮下跌跌满 {k}%" + tmp,
                           f"北京 {date}，高点 {g(cur, 'decline', 'peak_date')}，现在 {g(cur, 'decline', 'now', default=0) * 100:.1f}%",
                           f"进入下跌对照表“已经跌满 {k}%”这一行",
                           "“跌满 10% 并得到确认”这条规则检验没过关，只列事实和历史次数，样本很少只当参考",
                           "看报告“下跌对照”一节"))
    # 风险警报
    k0, k1 = g(prev, "risk", "level"), g(cur, "risk", "level")
    if k0 in RISK and k1 in RISK and k0 != k1:
        up = RISK[k1] > RISK[k0]
        trig = "；".join(str(x) for x in g(cur, "risk", "triggered_today", default=[]) or [])
        ev.append(item("重大" if up and k1 == "踩踏" else "关注", f"风险警报：{k0} → {k1}" + tmp,
                       f"北京 {date}" + (f"，触发：{trig}" if trig else ""), f"风险警报档位 {k0} → {k1}",
                       "逐条数值见报告“风险警报”一节", "看是否继续升档", tag=None if up else "解除"))
    # 疑似托底
    for key, nm in (("support_large_recent", "大盘"), ("support_small_recent", "小盘")):
        if g(cur, "funds", key) and not g(prev, "funds", key):
            ev.append(item("关注", f"上交所宽基 ETF 出现疑似托底（{nm}）", f"ETF 份额数据日期 {g(cur, 'funds', 'etf_as_of')}",
                           f"{nm}宽基 ETF 近 5 日净申购达到托底标准", "只是数据上的迹象，公开增持公告上网查",
                           "看报告“稳市资金”一节"))
    # 美股规则等级
    u0, u1 = g(prev, "status", "us_level", "rule_level"), g(cur, "status", "us_level", "rule_level")
    if u1 in LV and LV[u1] >= 4 and (u0 not in LV or LV[u0] < LV[u1]):
        ev.append(item("重大", f"美股监控系统规则等级升到 {u1}（之前 {u0 or '未知'}）",
                       f"美东 {g(cur, 'status', 'us_level', 'asof')}", "美股系统性风险进入高档",
                       "A 股这边只作外部风险背景，不改变 A 股的判定", "看报告“风险警报”一节"))
    ev.sort(key=lambda e: 0 if e["level"] == "重大" else 1)
    return ev


def ongoing(cur: dict) -> list[str]:
    out = []
    if g(cur, "shock", "active") and not g(cur, "shock", "today", "is_shock_day"):
        out.append("冲击评估期：照摘要最前面“冲击评估”一节逐条写进框里（标题照摘要）")
    t2 = g(cur, "top", "tier2_trend_break") or {}
    if t2.get("active"):
        out.append(f"顶部提示第二档·趋势转坏：生效中（{t2.get('last_signal')} 报出）")
    t1 = g(cur, "top", "tier1_mainline_overheat", default=[]) or []
    if t1:
        out.append("顶部提示第一档·主线过热：" + "、".join((x.get("name") if isinstance(x, dict) else str(x)) for x in t1))
    if g(cur, "decline", "active"):
        out.append(f"这一轮下跌：高点 {g(cur, 'decline', 'peak_date')}，最深 {g(cur, 'decline', 'deepest', default=0) * 100:.1f}%"
                   f"（{g(cur, 'decline', 'deepest_date')}），现在 {g(cur, 'decline', 'now', default=0) * 100:.1f}%")
    if g(cur, "risk", "level") in ("警惕", "踩踏"):
        out.append(f"风险警报：{g(cur, 'risk', 'level')}")
    return out


def fmt(e: dict) -> list[str]:
    head = f"【{e['level']}】" + (f"【{e['tag']}】" if e.get("tag") else "") + e["title"]
    return [head, f"  发生了什么：{e['what']}", f"  系统判断：{e['judge']}", f"  按已定规则：{e['rule']}", f"  接下来看：{e['watch']}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["close", "intraday", "weekly"])
    ap.add_argument("--date", default=None)
    a = ap.parse_args()
    today = a.date or dt.datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    L = []
    if a.mode == "weekly":
        w = load(f"{today}_weekly.json")
        d = dt.date.fromisoformat(today)
        monday = (d - dt.timedelta(days=d.weekday())).isoformat()
        days = (w or {}).get("days") or [x for x in close_dates() if monday <= x <= today]
        L.append(f"【重大事项检查】A股 周报　本周交易日 {'、'.join(days) if days else '无'}（每天的盘后摘要和前一个交易日比）")
        allev = []
        for x in days:
            cur, prev = load(f"{x}_close.json"), prev_close(x)
            if not cur or not prev:
                continue
            for e in events(cur, prev, False):
                e["title"] = f"{x}　" + e["title"]
                allev.append(e)
        allev.sort(key=lambda e: 0 if e["level"] == "重大" else 1)
        L.append("本周出现过的事项：" + ("" if allev else "无"))
        for e in allev:
            L += fmt(e)
        last = load(f"{days[-1]}_close.json") if days else None
        on = ongoing(last) if last else []
        L.append("周末仍在持续：" + ("" if on else "无"))
        L += ["  " + s for s in on]
        L.append(f"管线数据里有新的【重大】：{'是' if any(e['level'] == '重大' for e in allev) else '否'}")
        print("\n".join(L))
        return
    name = f"{today}_{'close' if a.mode == 'close' else 'intraday'}.json"
    cur, prev = load(name), prev_close(today)
    label = "盘后" if a.mode == "close" else "盘中"
    if not cur:
        print(f"【重大事项检查】A股 {label}：今天（北京 {today}）的摘要 {name} 还没有，无法判断。"
              "报告首页框里写“重大事项：无法判断（数据管线今天还没有出结果）”。")
        return
    if not prev:
        print(f"【重大事项检查】A股 {label}：找不到 {today} 之前的盘后摘要，无法比较。报告首页框里写“重大事项：无法判断”。")
        return
    ev = events(cur, prev, a.mode == "intraday")
    L.append(f"【重大事项检查】A股 {label}　北京 {today}（和上一交易日 {prev['date']} 的盘后摘要比）")
    L.append("新事项：" + ("" if ev else "无"))
    for e in ev:
        L += fmt(e)
    on = ongoing(cur)
    L.append("持续中：" + ("" if on else "无"))
    L += ["  " + s for s in on]
    issues = []
    if cur.get("data_through") != today:
        issues.append(f"摘要的数据只到 {cur.get('data_through')}，不是今天")
    L.append("【系统】" + ("；".join(issues) if issues else "无"))
    L.append(f"管线数据里有新的【重大】：{'是' if any(e['level'] == '重大' for e in ev) else '否'}")
    print("\n".join(L))


if __name__ == "__main__":
    main()
