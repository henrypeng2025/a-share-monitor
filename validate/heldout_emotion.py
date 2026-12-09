"""第 3 步：情绪阶段只留两个极端（冰点、高潮）的样本外检验，只用 2010–2015 年（用户 2026-12-09 同意）。

2016 年以后的结果里，冰点和高潮之后 5 天平均涨约 1%，其余三个阶段接近 0。这个规律是看了 2016 年以后的数据才发现的，
所以只在 2010–2015 年这段还没看过情绪阶段涨跌的历史上检验一次。假设和标准写在 PRE_REGISTERED 里，跑之前写定。
阈值用按频率校准后的值（data/manual/emotion_params.json），不再改。
输出：results/validation/heldout_emotion.md、heldout_emotion.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from states import CACHE, ROOT  # noqa: E402

RNG = np.random.default_rng(202612091)
N_PERM = 1000
H0, H1 = pd.Timestamp("2010-01-01"), pd.Timestamp("2015-12-31")
REF0 = pd.Timestamp("2016-01-01")
EXTREME = ("冰点", "高潮")

PRE_REGISTERED = """## 假设和过关标准（跑之前写定，2026-12-09）

- **E1 两个极端**：样本 2010-01-01 至 2015-12-31，阈值用频率校准后的值。
  比较情绪阶段为冰点或高潮的交易日，和其余三个阶段（修复、发酵、退潮）的交易日，之后 5 个交易日全市场等权的平均涨跌。
  过关：极端日减其余日大于 0；而且把“是不是极端日”这条序列整段随机错开 1000 次，差值同样大或更大的不超过 5%。
- 冰点、高潮各自和其余三个阶段的差，以及 10 日的同样统计，只报告，不判定。
- 2016 年至今的同样统计列在后面作对照（这个规律就是从那里看出来的），不参与判定。
- 过关：短线情绪只保留“冰点”“高潮”两个提示；不过关：情绪阶段从报告里拿掉。
"""


def fwd(s: pd.Series, h: int) -> pd.Series:
    return s.shift(-h) / s - 1


def diff_test(labels: pd.Series, ret: pd.Series, flag_states, perm: bool) -> dict:
    df = pd.DataFrame({"s": labels, "r": ret}).dropna()
    f = df["s"].isin(flag_states).values
    r = df["r"].values
    def stat(mask):
        return r[mask].mean() - r[~mask].mean() if mask.any() and (~mask).any() else np.nan
    obs = stat(f)
    out = {"days_flag": int(f.sum()), "days_other": int((~f).sum()),
           "mean_flag": round(float(r[f].mean()), 4) if f.any() else None,
           "mean_other": round(float(r[~f].mean()), 4) if (~f).any() else None,
           "diff": None if np.isnan(obs) else round(float(obs), 4)}
    if perm and not np.isnan(obs):
        n, cnt = len(f), 0
        for _ in range(N_PERM):
            k = int(RNG.integers(60, max(61, n - 60)))
            v = stat(np.roll(f, k))
            cnt += bool(not np.isnan(v) and v >= obs)
        out["p"] = cnt / N_PERM
    return out


def main():
    st = pd.read_parquet(CACHE / "states_daily.parquet")
    ew = st["ew_index"]
    lab = st["emotion"].where(st["emotion"].notna())
    r5, r10 = fwd(ew, 5), fwd(ew, 10)

    def win(s, lo, hi):
        return s[(s.index >= lo) & (s.index <= hi)]

    held = {"E1_5日": diff_test(win(lab, H0, H1), win(r5, H0, H1), EXTREME, True),
            "冰点_5日": diff_test(win(lab, H0, H1), win(r5, H0, H1), ("冰点",), False),
            "高潮_5日": diff_test(win(lab, H0, H1), win(r5, H0, H1), ("高潮",), False),
            "E1_10日": diff_test(win(lab, H0, H1), win(r10, H0, H1), EXTREME, False)}
    e1 = held["E1_5日"]
    e1["passed"] = bool(e1.get("diff") is not None and e1["diff"] > 0 and e1.get("p", 1) <= 0.05)
    ref = {"E1_5日": diff_test(win(lab, REF0, lab.index.max()), win(r5, REF0, lab.index.max()), EXTREME, True)}
    freq = win(lab, H0, H1).value_counts(normalize=True).round(3).to_dict()
    rep = {"freq_2010_2015": freq, "heldout": held, "ref_2016_now": ref}

    pct = lambda x: "" if x is None else f"{x:+.2%}"
    def row(name, v):
        return f"| {name} | {v['days_flag']} | {pct(v['mean_flag'])} | {pct(v['mean_other'])} | {pct(v['diff'])} | {f"{v['p']:.3f}" if 'p' in v else ''} |"
    L = ["# 第 3 步：情绪两个极端的样本外检验（2010–2015）", "", PRE_REGISTERED, "## 结果", "",
         "2010–2015 年各阶段出现频率：" + "，".join(f"{k} {v:.0%}" for k, v in freq.items()), "",
         "| 检验 | 极端日天数 | 极端日之后平均 | 其余日之后平均 | 差 | 随机检验 p |", "|---|---|---|---|---|---|",
         row("**E1 冰点或高潮，5 日（判定）**", held["E1_5日"]),
         row("冰点，5 日（只报告）", held["冰点_5日"]),
         row("高潮，5 日（只报告）", held["高潮_5日"]),
         row("冰点或高潮，10 日（只报告）", held["E1_10日"]),
         row("对照：2016 年至今，冰点或高潮，5 日", ref["E1_5日"]),
         "", "E1 结论：" + ("**过关**——短线情绪只保留冰点、高潮两个提示" if e1["passed"] else "不过关——情绪阶段从报告里拿掉")]
    out = ROOT / "results" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "heldout_emotion.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "heldout_emotion.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
