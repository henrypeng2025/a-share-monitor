"""合并各分片的个股日线，做数据检查，结果写到公开仓库的 results/history/（只有统计数字，没有行情本身）。

检查项：
  - 只数、行数、日期范围；新浪和腾讯各占多少；下载失败的代码
  - 每年的交易日数、平均每天有多少只股票；和新浪交易日历对照，缺哪些交易日
  - 某一天股票只数突然变少（比前后 20 天的中位数少 10% 以上）
  - 前收盘价：缺失比例；和上一日收盘不同的比例（除权日，正常约 1–2%）
  - 异常涨跌：单日涨跌超过 ±21%（新股首日以外）的行数，用来发现脏数据
  - 已知大跌日的跌幅 ≥ 9.5% 家数：2015-08-24、2016-01-04、2016-01-07、2018-10-11、2024-02-05，和当时的报道对照
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, RESULTS, bj_now, log, retry, write_parquet  # noqa: E402

KNOWN_DAYS = ["2015-08-24", "2016-01-04", "2016-01-07", "2018-10-11", "2020-02-03", "2024-02-05", "2025-04-07"]


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    shards = sorted(CACHE.glob("stocks_s*.parquet"))
    logs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(CACHE.glob("stocks_s*_log.json"))]
    frames = [pd.read_parquet(p) for p in shards]
    df = pd.concat([f for f in frames if len(f)], ignore_index=True) if frames else pd.DataFrame()
    rep = {"generated_beijing": f"{bj_now():%Y-%m-%d %H:%M}", "shards_found": len(shards), "shard_logs": logs}
    lines = ["# 第 3 步历史数据检查", "", f"生成时间（北京时间）：{rep['generated_beijing']}", "",
             "只含统计数字，不含行情数据本身。原始数据存放在 GitHub Actions 的缓存里，不在公开仓库。", ""]

    if df.empty:
        lines += ["**没有取到任何个股数据。**"]
    else:
        df["date"] = pd.to_datetime(df["date"])
        df = df.drop_duplicates(["code", "date"]).sort_values(["code", "date"]).reset_index(drop=True)
        write_parquet(df, CACHE / "stocks.parquet")
        tot = {k: sum(x.get(k, 0) for x in logs) for k in ("total", "sina", "tx", "none", "fail")}
        fails = sorted(c for x in logs for c in x.get("fail_codes", []))
        rep.update(rows=len(df), stocks=int(df["code"].nunique()), first=f"{df['date'].min():%Y-%m-%d}",
                   last=f"{df['date'].max():%Y-%m-%d}", counts=tot, fail_codes=fails)
        lines += ["## 总量", "",
                  f"- 股票范围 {tot['total']} 只：新浪 {tot['sina']}，改用腾讯 {tot['tx']}，"
                  f"新浪没有数据 {tot['none']}（多半是 2009 年以前退市的），下载失败 {tot['fail']}",
                  f"- 取到数据的股票 {rep['stocks']} 只，{rep['rows']:,} 行，{rep['first']} 至 {rep['last']}",
                  f"- 下载失败的代码：{', '.join(fails[:60]) or '无'}{' …' if len(fails) > 60 else ''}", ""]

        # 每年
        per_day = df.groupby("date")["code"].nunique()
        yr = per_day.groupby(per_day.index.year).agg(["count", "mean", "min", "max"])
        lines += ["## 每年", "", "| 年 | 交易日数 | 平均每天只数 | 最少 | 最多 |", "|---|---|---|---|---|"]
        lines += [f"| {y} | {int(r['count'])} | {r['mean']:.0f} | {int(r['min'])} | {int(r['max'])} |" for y, r in yr.iterrows()]
        rep["per_year"] = {int(y): {k: float(v) for k, v in r.items()} for y, r in yr.iterrows()}

        # 交易日历对照
        try:
            import akshare as ak
            cal = retry(ak.calendar_trade_date_hist_sina)
            cal = pd.to_datetime(cal["trade_date"])
            cal = cal[(cal >= df["date"].min()) & (cal <= df["date"].max())]
            missing = sorted(set(cal) - set(per_day.index))
            extra = sorted(set(per_day.index) - set(cal))
            rep["calendar_missing"] = [f"{d:%Y-%m-%d}" for d in missing]
            rep["calendar_extra"] = [f"{d:%Y-%m-%d}" for d in extra]
            lines += ["", f"- 和新浪交易日历对照：缺 {len(missing)} 个交易日"
                      f"{'（' + ', '.join(rep['calendar_missing'][:20]) + '）' if missing else ''}；"
                      f"多出 {len(extra)} 天{'（' + ', '.join(rep['calendar_extra'][:20]) + '）' if extra else ''}"]
        except Exception as e:  # noqa: BLE001
            lines += ["", f"- 交易日历没取到，未对照：{type(e).__name__}"]

        med = per_day.rolling(41, center=True, min_periods=10).median()
        dips = per_day[per_day < 0.9 * med]
        rep["dip_days"] = {f"{d:%Y-%m-%d}": int(v) for d, v in dips.items()}
        lines += [f"- 只数突然变少的日子（停牌潮或数据缺失；2015 年 7 月初的千股停牌属于前者）：{len(dips)} 天"
                  f"{'（' + ', '.join(f'{d:%Y-%m-%d} {v} 只' for d, v in list(dips.items())[:15]) + '）' if len(dips) else ''}", ""]

        # 前收盘价：新浪没有，用后复权因子推出除权后的前收盘价 = 上一日收盘 × 上一日因子 ÷ 当日因子
        g = df.groupby("code", sort=False)
        prev_close = g["close"].shift(1)
        fac = df["hfq_factor"] if "hfq_factor" in df.columns else pd.Series(float("nan"), index=df.index)
        prev_fac = fac.groupby(df["code"]).shift(1)
        derived = prev_close * prev_fac / fac
        if "prevclose" not in df.columns:
            df["prevclose"] = float("nan")
        df["prevclose"] = df["prevclose"].where(df["prevclose"] > 0, derived)
        df["prevclose"] = df["prevclose"].fillna(prev_close)            # 没有因子时退回上一日收盘
        exday = (prev_fac.notna() & fac.notna() & ((prev_fac / fac - 1).abs() > 1e-6))
        rep["factor_missing_share"] = float(fac.isna().mean())
        rep["exright_share"] = float(exday.mean())
        lines += ["## 复权与异常涨跌", "",
                  f"- 没有复权因子的行：{rep['factor_missing_share']:.2%}（这些行的收益率在除权日会有误差）",
                  f"- 除权除息日占比：{rep['exright_share']:.2%}（A 股大多一年分红一次，约 0.3–0.5%）"]
        ret = df["close"] / df["prevclose"] - 1
        first_day = g.cumcount() == 0
        wild = (ret.abs() > 0.21) & ~first_day
        rep["wild_rows"] = int(wild.sum())
        lines += [f"- 单日涨跌超过 ±21% 的行（每只股票第一天除外）：{rep['wild_rows']} 行"
                  "（科创板、创业板新股上市前 5 天不设涨跌幅，会有一些；数量多则说明有脏数据）", ""]

        # 已知大跌日
        df["ret"] = ret
        lines += ["## 已知大跌日核对", "", "| 日期 | 有数据的只数 | 跌幅 ≥ 9.5% | 跌幅 ≥ 5% | 上涨家数 |", "|---|---|---|---|---|"]
        rep["known_days"] = {}
        for d in KNOWN_DAYS:
            x = df[df["date"] == pd.Timestamp(d)]
            if not len(x):
                lines.append(f"| {d} | 0 |  |  |  |")
                continue
            r = {"n": int(len(x)), "down95": int((x["ret"] <= -0.095).sum()), "down5": int((x["ret"] <= -0.05).sum()),
                 "up": int((x["ret"] > 0).sum())}
            rep["known_days"][d] = r
            lines.append(f"| {d} | {r['n']} | {r['down95']} | {r['down5']} | {r['up']} |")
        lines += ["", "跌幅 ≥ 9.5% 大致等于主板跌停家数（2020 年 8 月以后创业板跌停是 20%，这里会少算），"
                  "用来和当时的公开报道对照，看数据有没有大面积缺失。", ""]

    # 其他数据
    lines += ["## 其他数据", "", "| 数据集 | 行数 | 起 | 止 | 列 |", "|---|---|---|---|---|"]
    rep["misc"] = {}
    for p in sorted(CACHE.glob("misc_*_log.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        rep["misc"][m["part"]] = m
        for name, info in m.get("datasets", {}).items():
            cols = "、".join(info.get("columns", [])[:14])
            lines.append(f"| {name} | {info.get('rows', 0):,} | {info.get('first', '')} | {info.get('last', '')} | {cols} |")
    fails = [(k, f) for k, m in rep["misc"].items() for f in m.get("fails", [])]
    if fails:
        lines += ["", "下载失败或缺漏：", ""] + [f"- {k}：{f}" for k, f in fails[:80]]
    (RESULTS / "data_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS / "data_check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log("数据检查写好了")


if __name__ == "__main__":
    main()
