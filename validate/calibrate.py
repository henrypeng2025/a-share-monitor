"""第 3 步：按频率校准情绪阶段的阈值（判定规则第 4 节末尾写定的做法）。

只看各阶段出现的频率，不看之后的涨跌：任何一个阶段占全部交易日的比例低于 5% 或高于 40%，就调整阈值。
在一个小网格里找“改动最少”的一组阈值，使五个阶段都落在 5%–40% 之间。
频率按 2010 年至今的全部交易日算（只用频率，不涉及收益，所以不会把检验样本“用掉”）。

输出：data/manual/emotion_params.json（states.py 读它），results/validation/emotion_calibration.md
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from states import CACHE, EMO_DEFAULT, ROOT, emotion, read_index  # noqa: E402

GRID = {
    "tc_B": [0.40, 0.35, 0.30, 0.25],        # 退潮：炸板率下限
    "ice_PZ": [0.20, 0.25, 0.30, 0.35],      # 冰点：涨停家数分位上限
    "ice_H": [3, 4],                         # 冰点：最高连板上限
    "ice_D": [20, 10],                       # 冰点：跌停家数下限
    "fer_E": [0.01, 0.015, 0.02, 0.03],      # 发酵：昨日涨停今日平均涨幅下限
    "fer_H": [4, 5, 6],                      # 发酵：最高连板下限
}
LO, HI = 0.05, 0.40
STAGES = ["冰点", "修复", "发酵", "高潮", "退潮"]


def freqs(m, prm):
    s = emotion(m, prm).dropna()
    return {k: float((s == k).mean()) for k in STAGES}


def main():
    m = pd.read_parquet(CACHE / "market_daily.parquet")
    idx = read_index("000985")
    m = m.reindex(idx.index[idx.index.isin(m.index)])
    m = m[m.index >= "2010-01-01"]
    base = freqs(m, EMO_DEFAULT)
    keys = list(GRID)
    best = None
    for combo in itertools.product(*[range(len(GRID[k])) for k in keys]):
        prm = {k: GRID[k][i] for k, i in zip(keys, combo)}
        f = freqs(m, prm)
        viol = sum(max(0, LO - v) + max(0, v - HI) for v in f.values())
        steps = sum(combo)
        key = (viol > 1e-12, round(viol, 4), steps, max(f.values()))
        if best is None or key < best[0]:
            best = (key, prm, f)
    _, prm, f = best
    ok = all(LO <= v <= HI for v in f.values())
    (ROOT / "data" / "manual").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "manual" / "emotion_params.json").write_text(json.dumps(
        {"note": "按频率校准（只看出现频率，不看涨跌），2010 年至今", "params": prm, "freq": f, "all_in_range": ok},
        ensure_ascii=False, indent=1), encoding="utf-8")
    out = ROOT / "results" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    names = {"tc_B": "退潮：炸板率 ≥", "ice_PZ": "冰点：涨停家数分位 ≤", "ice_H": "冰点：最高连板 ≤",
             "ice_D": "冰点：跌停家数 ≥", "fer_E": "发酵：昨日涨停股今日平均涨幅 ≥", "fer_H": "发酵：最高连板 ≥"}
    L = ["# 情绪阶段阈值的频率校准", "", "只看各阶段出现的频率（2010 年至今），不看之后的涨跌。目标：每个阶段占 5%–40%。", "",
         "| 阶段 | 原阈值下的频率 | 校准后的频率 |", "|---|---|---|"]
    L += [f"| {k} | {base[k]:.1%} | {f[k]:.1%} |" for k in STAGES]
    L += ["", "| 阈值 | 原值 | 校准后 |", "|---|---|---|"]
    L += [f"| {names[k]} | {EMO_DEFAULT[k]} | {prm[k]} |" for k in keys]
    L += ["", "五个阶段都落在 5%–40%：" + ("是" if ok else "否（网格里找不到，取最接近的一组，需要改规则本身）")]
    (out / "emotion_calibration.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
