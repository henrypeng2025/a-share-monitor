# 每天的数据摘要

每个交易日由 `.github/workflows/daily.yml` 自动生成：

- `YYYY-MM-DD_intraday.md / .json`：盘中（北京时间 13:50 的行情）
- `YYYY-MM-DD_close.md / .json`：盘后（16:20 取数）
- `YYYY-MM-DD_weekly.md / .json`：周日的本周摘要
- `latest_*.json`：最近一次
- `status.json`：某一天是不是交易日，盘中、盘后摘要各在什么时候写好（启动判断和报告任务都读它）
- `intraday_log.csv`：每天盘中那一刻的累计成交额等，用来和前一天同一时刻比

只有汇总数字和公开的行业、股票名称，没有任何个人信息；原始行情不在仓库里。
报告由定时任务根据这些摘要来写（指令在 docs/tasks/）。什么时候跑由 tools/should_run.py 判断。
