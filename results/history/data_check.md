# 第 3 步历史数据检查

生成时间（北京时间）：2026-12-09 01:53

只含统计数字，不含行情数据本身。原始数据存放在 GitHub Actions 的缓存里，不在公开仓库。

## 总量

- 股票范围 5564 只：新浪 5503，改用腾讯 0，新浪没有数据 61（多半是 2009 年以前退市的），下载失败 0
- 取到数据的股票 5503 只，14,682,867 行，2009-01-05 至 2026-12-08
- 下载失败的代码：无

## 每年

| 年 | 交易日数 | 平均每天只数 | 最少 | 最多 |
|---|---|---|---|---|
| 2009 | 244 | 1536 | 1437 | 1610 |
| 2010 | 242 | 1782 | 1612 | 1952 |
| 2011 | 244 | 2095 | 1954 | 2223 |
| 2012 | 243 | 2327 | 2167 | 2418 |
| 2013 | 238 | 2369 | 2335 | 2417 |
| 2014 | 245 | 2325 | 2288 | 2395 |
| 2015 | 244 | 2334 | 1339 | 2541 |
| 2016 | 244 | 2628 | 2506 | 2830 |
| 2017 | 244 | 3045 | 2828 | 3249 |
| 2018 | 243 | 3362 | 3142 | 3549 |
| 2019 | 244 | 3627 | 3552 | 3741 |
| 2020 | 243 | 3893 | 3740 | 4117 |
| 2021 | 244 | 4340 | 7 | 4592 |
| 2022 | 242 | 4737 | 4592 | 4898 |
| 2023 | 242 | 4998 | 4898 | 5089 |
| 2024 | 242 | 5096 | 5052 | 5114 |
| 2025 | 243 | 5136 | 5098 | 5171 |
| 2026 | 225 | 5195 | 5152 | 5221 |

- 和新浪交易日历对照：缺 0 个交易日；多出 1 天（2021-06-27）
- 只数突然变少的日子（停牌潮或数据缺失；2015 年 7 月初的千股停牌属于前者）：7 天（2015-07-07 2017 只, 2015-07-08 1465 只, 2015-07-09 1339 只, 2015-07-10 1395 只, 2015-07-13 1749 只, 2015-07-14 1999 只, 2021-06-27 7 只）

## 复权与异常涨跌

- 没有复权因子的行：0.01%（这些行的收益率在除权日会有误差）
- 除权除息日占比：0.33%（A 股大多一年分红一次，约 0.3–0.5%）
- 单日涨跌超过 ±21% 的行（每只股票第一天除外）：354 行（科创板、创业板新股上市前 5 天不设涨跌幅，会有一些；数量多则说明有脏数据）

## 已知大跌日核对

| 日期 | 有数据的只数 | 跌幅 ≥ 9.5% | 跌幅 ≥ 5% | 上涨家数 |
|---|---|---|---|---|
| 2015-08-24 | 2300 | 2187 | 2259 | 15 |
| 2016-01-04 | 2545 | 1801 | 2409 | 41 |
| 2016-01-07 | 2552 | 1972 | 2457 | 35 |
| 2018-10-11 | 3475 | 1431 | 2820 | 73 |
| 2020-02-03 | 3760 | 3162 | 3456 | 164 |
| 2024-02-05 | 5099 | 2696 | 3889 | 379 |
| 2025-04-07 | 5126 | 4245 | 4789 | 92 |

跌幅 ≥ 9.5% 大致等于主板跌停家数（2020 年 8 月以后创业板跌停是 20%，这里会少算），用来和当时的公开报道对照，看数据有没有大面积缺失。

## 其他数据

| 数据集 | 行数 | 起 | 止 | 列 |
|---|---|---|---|---|
| etf_sse_shares | 939,510 | 2015-07-01 | 2026-12-08 | 序号、基金代码、基金简称、ETF类型、统计日期、基金份额 |
| cnh_sina | 3,151 | 2014-11-07 | 2026-12-07 | date、open、low、high、close |
| cny_yahoo | 6,375 | 2001-06-25 | 2026-12-08 | Date、Open、High、Low、Close |
| repo_fixing_old | 2,290 | 2014-12-01 | 2024-01-31 | date、FR001、FR007、FR014、FDR001、FDR007、FDR014 |
| repo_fixing | 746 | 2023-12-08 | 2026-12-08 | date、FR001、FR007、FR014 |
| shibor_jin10 | 2,405 | 2015-05-08 | 2026-11-13 | 日期、O/N-定价、O/N-涨跌幅、1W-定价、1W-涨跌幅、2W-定价、2W-涨跌幅、1M-定价、1M-涨跌幅、3M-定价、3M-涨跌幅、6M-定价、6M-涨跌幅、9M-定价 |
| cny_central_parity | 8,103 | 1994-01-01 | 2026-12-08 | 日期、美元、欧元、日元、港元、英镑、澳元、新西兰元、新加坡元、瑞士法郎、加元、澳门元、林吉特、卢布 |
| index_csindex | 36,795 | 2005-01-01 | 2026-12-08 | index、日期、指数代码、指数中文全称、指数中文简称、指数英文全称、指数英文简称、开盘、最高、最低、收盘、涨跌、涨跌幅、成交量 |
| index_tx | 44,854 | 1990-12-19 | 2026-12-08 | index、date、open、close、high、low、volume、turnover、amount |
| margin_sh_jin10 | 4,027 | 2010-03-31 | 2026-11-05 | 日期、融资买入额、融资余额、融券卖出量、融券余量、融券余额、融资融券余额 |
| margin_sz_jin10 | 3,829 | 2010-03-31 | 2026-11-05 | 日期、融资买入额、融资余额、融券卖出量、融券余量、融券余额、融资融券余额 |
| margin_sh_sse | 3,887 | 2010-03-31 | 2026-12-07 | 信用交易日期、融资余额、融资买入额、融券余量、融券余量金额、融券卖出量、融资融券余额 |
| margin_sz_szse | 21 | 2026-11-09 | 2026-12-07 | 日期、融资买入额、融资余额、融券卖出量、融券余量、融券余额、融资融券余额 |
| sw_index | 568,735 | 1999-12-30 | 2026-11-27 | sw_code、level、代码、日期、收盘、开盘、最高、最低、成交量、成交额 |
| sw_list | 155 |  |  | level、指数代码、指数名称、昨收盘、今开盘、最新价、成交额、成交量、最高价、最低价 |
| sw_member_hist | 12,942 |  |  | symbol、start_date、industry_code、update_time |
| ths_concept | 495,682 | 2015-01-05 | 2026-12-08 | concept、ths_code、date、open、high、low、close、volume、amount |

下载失败或缺漏：

- etf：上交所 ETF 份额缺 2 天：20150929, 20180917
- ths：同花顺 阿里巴巴概念：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 丙烯酸：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 草甘膦：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 储能：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 动物疫苗：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 ETC：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 俄乌冲突概念：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 高端装备：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 共同富裕示范区：('Connection aborted.', RemoteDisconnected('Remote end closed connection without
- ths：同花顺 工业母机：('Connection aborted.', RemoteDisconnected('Remote end closed connection without
- ths：同花顺 国产操作系统：('Connection aborted.', RemoteDisconnected('Remote end closed connection without
- ths：同花顺 猴痘概念：('Connection aborted.', RemoteDisconnected('Remote end closed connection without
- ths：同花顺 换电概念：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 黄金概念：('Connection aborted.', RemoteDisconnected('Remote end closed connection without
- ths：同花顺 金属铅：('Connection aborted.', RemoteDisconnected('Remote end closed connection without
- ths：同花顺 军工信息化：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 冷链物流：('Connection aborted.', RemoteDisconnected('Remote end closed connection without
- ths：同花顺 两轮车：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 流感：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 毛发医疗：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 拼多多概念：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 染料：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 人形机器人：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 生物疫苗：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 水利：('Connection aborted.', RemoteDisconnected('Remote end closed connection without
- ths：同花顺 水泥概念：('Connection aborted.', RemoteDisconnected('Remote end closed connection without
- ths：同花顺 数字经济：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 数字孪生：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 数字水印：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 数字乡村：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 AI视频：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 ST板块：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 算力租赁：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 钛白粉概念：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 太赫兹：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 碳交易：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 碳纤维：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 特钢概念：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 特高压：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 腾讯概念：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 特色小镇：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 特斯拉概念：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 天津自贸区：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 同花顺漂亮100：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 同花顺中特估100：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 铜缆高速连接：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 统一大市场：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 TOPCON电池：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 MCU芯片：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 卫星导航：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 文化传媒概念：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 WiFi 6：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 物联网：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): Read timed out. (read tim
- ths：同花顺 语音技术：HTTPSConnectionPool(host='d.10jqka.com.cn', port=443): (Caused by SSLError(SSLEO
- ths：同花顺 华为盘古：('Connection aborted.', RemoteDisconnected('Remote end closed connection without
