# 每天的数据摘要（试运行）

每个交易日由 `.github/workflows/daily.yml` 自动生成：

- `YYYY-MM-DD_intraday.md / .json`：盘中（北京时间 13:50 左右的行情）
- `YYYY-MM-DD_close.md / .json`：盘后
- `YYYY-MM-DD_weekly.md / .json`：周日的本周摘要
- `latest_*.json`：最近一次，供以后的报告任务读取

只有汇总数字和公开的行业、股票名称，没有任何个人信息；原始行情不在仓库里。
试运行阶段不发送给任何人；正式报告在美股第一期 12 月 20 日过关之后，由定时任务根据这些摘要来写。
