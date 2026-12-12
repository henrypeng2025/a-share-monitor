"""2026-12-12 一次性统计：大势背景的政策和汇率修正（判定规则第 7 节）在 2010 年以来改掉了多少天。
读缓存里的历史数据，只写统计数字到 results/validation/bg_adjust_20261212.md。"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validate"))
import states as S  # noqa: E402

m = pd.read_parquet(S.CACHE / "market_daily.parquet")
idx = S.read_index("000985")
idx = idx[idx.index.isin(m.index)]
mm = m.reindex(idx.index)
cnh = S.read_cnh()
r = S.background_adjust(S.background(idx, mm), idx, S.policy_events(), cnh)
r = r[r.index >= "2010-01-01"]
hit = r["background_why"] != ""
by_year = r[hit].groupby(r[hit].index.year)["background_why"].value_counts().unstack(fill_value=0)
L = ["# 大势背景修正统计（2026-12-12）", "",
     f"样本：2010-01-01 至 {r.index.max():%Y-%m-%d}，共 {len(r)} 个交易日；其中原始判定为顺风的 {int((r['background_raw'] == '顺风').sum())} 天。",
     f"离岸人民币数据从 {cnh.index.min():%Y-%m-%d} 起；政策事件表 {len(S.policy_events())} 条（事后整理的历史事件只覆盖重要节点）。", "",
     f"被修正（顺风降为中性）的交易日：**{int(hit.sum())} 天**，占全部顺风日的 "
     f"{hit.sum() / max(1, (r['background_raw'] == '顺风').sum()):.1%}。", "",
     "按年份和原因：", "", by_year.to_markdown() if len(by_year) else "（没有）", "",
     f"最近一次被修正：{r[hit].index.max():%Y-%m-%d}" if hit.any() else "最近一次被修正：无",
     f"现在（{r.index.max():%Y-%m-%d}）：原始 {r['background_raw'].iloc[-1]}，修正后 {r['background'].iloc[-1]}，"
     f"政策分 60 日累计 {r['bg_policy60'].iloc[-1]:.2f}，离岸人民币 60 日变化 {r['bg_cnh60'].iloc[-1]:+.2%}"]
out = ROOT / "results" / "validation" / "bg_adjust_20261212.md"
out.write_text("\n".join(L) + "\n", encoding="utf-8")
print(out.read_text(encoding="utf-8"))
