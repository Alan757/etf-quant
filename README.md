# A股低频量化系统（五大策略实盘追踪 · 多源容灾 · 统一 SMTP 邮件推送）

本仓库提供一套面向**低频尾盘交易**的完整量化研究与自动模拟盘系统，已部署在 GitHub Actions + GitHub Pages：

- **在线看板（含「五大策略白话详解」）**：https://alan757.github.io/etf-quant/
  - 快捷直达：`#paper`（五策略实盘总览）｜`#guide`（白话详解与跟单手册）｜`#ah`（高股息 Top4 广度护盾）
- **独立高股息简版页**：https://alan757.github.io/etf-quant/ah_signals.html

---

## 一、五大核心策略总览

| 策略 | 定位 | 标的与底座 | 调仓节奏 | 初始资金 / 跟单建议 |
| :--- | :--- | :--- | :--- | :--- |
| **① 日频冠军 M1** | 敏捷多资产进攻 + 智能溢价替代 | 宽基/美股/黄金 ETF + 短融 ETF (`511360`) | 每日尾盘检查（平均 ~4.1 天动 1 次） | 100,000 元模拟盘（约 1 万可等比跟单） |
| **② 周频冠军 M4** | 自适应核卫（35% 核心 + 65% M1 卫星） | 同上，短融 ETF (`511360`) 防御底座 | 每周五 / 满 5 交易日检查（平均 ~6.8 天动 1 次） | 100,000 元模拟盘（约 1 万可等比跟单） |
| **③ 红利冠军 S15** | 中证红利拥挤度 + ML 双核 + PE 护盾 | 中证红利 ETF (`515180`) + 现金 | 日频信号（平均 ~6.3 天调 1 次） | 100,000 元模拟盘（约 1 万可等比跟单） |
| **④ 高股息 Top4(广度护盾)** | `V5 + 鳄鱼两精华` + MA120 市场广度护盾 + 贪心凑整 | A 股 7 大行业 20 龙头中选 **Top4**（Buf7 / 单行业 ≤2 只） | **每 20 交易日（月度）** + 广度护盾/排雷/超涨止盈 | **100,000 元模拟盘**（含印花税与除息入账；实盘 **3 万–5 万+** 可跟） |
| **⭐⑤ 双核组合 50/50** | 低相关跨资产合成（`r ≈ 0.26`，控回撤主力） | **50% ②周频冠军 M4 + 50% ④高股息 Top4(广度护盾)** | 随 ②、④ 同步合成曲线 | **无独立持仓**（仅提供合成收益曲线；实盘按总资金对半分跟单） |

> 注：历史回测指标（高股息同时披露真实含息与保守 `hfq` 双口径）、参数扰动、样本外表现与诚实风险边界均已完整收录于在线看板的 **「五大策略白话详解」** 与 `reports/` 目录。

---

## 二、核心目录结构

- `etf_quant/`：核心量化引擎
  - `config.py`：ETF 资产池配置（含短融 `511360` 防守底座、`515180` 中证红利 ETF、100,000 元模拟盘参数）。
  - `data_fetcher.py`：ETF 历史与实时盘口抓取（腾讯 + 新浪兜底 + 基于最后交易日的缓存 freshness 检查，免疫 CI `mtime` 重置）。
  - `all_weather.py`：双频全天候赛道（日频 M1 与周频 M4，含 35% 延迟执行压力测试）。
  - `csi_dividend.py`：中证红利全收益 (`H00922`) S0–S16 策略研究与实时 S15 信号。
  - `ah_data_fetcher.py`：A 股高股息 20 龙头数据引擎（**多源自动容灾 + `fund_meta.json` 日期元数据缓存**）。
  - `ah_signal_model.py`：`V5 + 鳄鱼两精华 · Top4/Cap2 + 市场广度护盾 (20交易日)` 选股模型、双口径 5 层反过拟合验证、事件检测与独立看板生成。
  - `paper_trader.py`：**4×10 万元实盘级模拟盘 + ⭐第5策略双核50/50合成曲线**（100 股整数手、余钱贪心凑整、买一/卖一盘口成交、个股卖出万 5 印花税与除息分红自动入账、相对纳指/沪深300 实时收益率对比）+ **纯 SMTP 统一五策略邮件引擎**。
  - `dashboard.py`：生成完全离线、零外部 CDN 依赖的 `docs/index.html`（6 标签页）。
- `scripts/`
  - `run_daily_paper.py`：每日四策略统一入口（3 ETF 模拟盘 + 故障隔离运行 AH 月度版 + 更新看板 + 统一发信）。
  - `run_ah_signals.py`：高股息 20 龙头独立运行/验证脚本（支持 `--validate`、`--dry-run`、`--test-email`）。
  - `setup_windows_task.ps1`：Windows 本机定时任务注册脚本（可选，无需依赖 GitHub）。
  - `build_*.py`：PDF 报告生成脚本（已导出至 `output/pdf/`）。
- `.github/workflows/daily_paper.yml`：4 个错峰幂等 cron（`14:33 / 14:44 / 14:53 / 15:23 BJT`，工作日周一至周五）+ 手动触发调试入口。

---

## 三、多源数据容灾链（专为海外 GitHub Actions 优化）

| 数据项 | 主源 | 备用源 1 | 备用源 2 | 兜底 |
| :--- | :--- | :--- | :--- | :--- |
| **10年期国债收益率 (`cn10y`)** | 东财 `datacenter-web` | **中国外汇交易中心官方 (`chinamoney.com.cn`)** | 东财行情备用域名 `push2his` | 本地缓存 |
| **A股历史分红** | 东财 `datacenter-web` | **新浪财经分红页** | **Yahoo Finance 美区接口 (`.SS`/`.SZ`)** | 本地缓存 |
| **A股季报财务** | 东财 `datacenter-web` | **东财 F10 独立域名 (`emweb`)** | **新浪财务指标页** | 本地缓存 |
| **实时行情 / 盘口** | 腾讯 `qt.gtimg.cn` | **新浪实时行情 (`hq.sinajs.cn`)** | — | 缓存收盘价 |

- 此外，`data/cache/ah/fund_meta.json` 用显式日期（而非文件 `st_mtime`）管理 7 天财报/分红刷新周期，避免 `actions/checkout` 重置时间戳导致 CI 长期不更新。
- **单源连续失败 2 次自动熔断 + 7 天周一～周五错峰刷新**：20 只龙头分红/财报按序号分摊至周一～周五（每天最多刷 4 只，12 天硬上限兜底）；任一数据源连续失败 2 次即触发熔断并立刻跳过剩余请求直走备用源/本地缓存，彻底避免超时拖垮整条流水线。
- 第四策略外层带独立 `try/except` 故障隔离：即便所有备用源同时异常，也不会影响前三套 ETF 记账与发信。

---

## 四、GitHub Actions & 纯 SMTP 邮件配置

### 1. 仓库 Secrets（`Settings → Secrets and variables → Actions`）
- `SMTP_HOST` / `SMTP_PORT`（`465` SSL 或 `587` STARTTLS）
- `SMTP_USER` / `SMTP_PASS`（授权码或应用专用密码） / `SMTP_TO`（支持逗号分隔多收件人）
- `NOTIFY_MODE`：`trades_only`（推荐）或 `always`
- `WEEKLY_HEARTBEAT`：`true`（每周五自动发送系统存活周报）
- `DASHBOARD_URL`：`https://alan757.github.io/etf-quant/`

### 2. 统一邮件触发规则（只发 1 封，不刷屏）
- 任一 **ETF 策略发生买卖成交**；
- 或 **高股息 20 龙头触发月度换股 / 鳄鱼超涨减半 / 基本面排雷清仓**；
- 或 **每周五存活心跳周报**；
- 或脚本异常时发送红色错误报警。
- 邮件顶部自动带**绿色（15:00 前准时尾盘）** / **红色（15:00 后延迟，提示次日 09:30 开盘补单）**横幅。

---

## 五、常用命令

```powershell
# 1. 本地运行每日四策略模拟盘并更新 docs/index.html（幂等）
python scripts/run_daily_paper.py

# 2. 预览含四策略的 SMTP 邮件 HTML（不改账本）
python scripts/run_daily_paper.py --test-email --preview-html tmp/pdfs/email_preview_4strat.html

# 3. 单独演练高股息 20 龙头月度版（不发信不写状态）
python scripts/run_ah_signals.py --dry-run

# 4. 重跑高股息 20 龙头 5 层反过拟合验证报告
python scripts/run_ah_signals.py --validate
```
