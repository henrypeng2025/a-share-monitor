"""大势背景修正（判定规则第 7 节）的自测：python tests/test_states_background.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validate"))
import states as S  # noqa: E402

rng = np.random.default_rng(0)
ix = pd.bdate_range("2025-01-01", periods=300)
idx = pd.Series(1000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(ix)))), index=ix)
bg = pd.Series("顺风", index=ix)
bg.iloc[::7] = "逆风"
bg.iloc[3::7] = "中性"
cnh_flat = pd.Series(7.0, index=ix)
no_ev = pd.DataFrame(columns=["date", "score", "cooling"])

# 1) 没有事件、人民币不动：一天都不改
r = S.background_adjust(bg, idx, no_ev, cnh_flat)
assert (r["background"] == bg).all() and (r["background_why"] == "").all()

# 2) 衰减：一条 −2 事件当天 −2，20 个交易日后 −1，60 个交易日后不再算
pol = S.policy_decayed(ix, pd.DataFrame({"date": [ix[100]], "score": [-2]}))
assert abs(pol.iloc[100] + 2) < 1e-9 and abs(pol.iloc[120] + 1) < 1e-9 and pol.iloc[160] == 0 and pol.iloc[99] == 0
# 周末公布的事件从下一个交易日算起
sat = ix[100] + pd.Timedelta(days=(5 - ix[100].weekday()) % 7 or 7)
pol_w = S.policy_decayed(ix, pd.DataFrame({"date": [sat], "score": [-2]}))
assert pol_w[pol_w != 0].index[0] > sat

# 3) 两条 −2 相隔 5 天：累计 ≤ −3 的那些天，顺风降为中性，逆风、中性不动
ev = pd.DataFrame({"date": [ix[150], ix[155]], "score": [-2, -2]})
r = S.background_adjust(bg, idx, ev, cnh_flat)
pol = r["bg_policy60"]
hit = (pol <= -3) & (bg == "顺风")
assert hit.any()
assert (r.loc[hit, "background"] == "中性").all()
assert (r.loc[bg == "逆风", "background"] == "逆风").all()
assert (r.loc[~hit, "background"] == bg[~hit]).all()
assert (r.loc[hit, "background_why"] != "").all()

# 4) 人民币 60 个交易日贬值超过 3%：顺风降为中性
cnh = pd.Series(np.r_[np.full(200, 7.0), np.linspace(7.0, 7.4, 100)], index=ix)
r = S.background_adjust(bg, idx, no_ev, cnh)
hit = (r["bg_cnh60"] > 0.03) & (bg == "顺风")
assert hit.any() and (r.loc[hit, "background"] == "中性").all()
assert r.loc[hit, "background_why"].str.contains("离岸人民币").all()

# 5) 人民币数据缺失：不改任何一天
r = S.background_adjust(bg, idx, no_ev, pd.Series(dtype=float, index=pd.DatetimeIndex([])))
assert (r["background"] == bg).all()

# 6) 读真实政策事件表不报错
S.policy_decayed(ix, S.policy_events())
print("大势背景修正自测通过")
