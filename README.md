# A股低频量化双方案实盘系统（🚀⑦ 低频双核 vs 💎⑧ 中频错峰 · 观察池 ①③④⑤）

[📊 实盘追踪看板](https://alan757.github.io/etf-quant/#paper) ｜ [⚖️ 双方案对比 (⑦ vs ⑧)](https://alan757.github.io/etf-quant/#ultra8) ｜ [🧩 底层双腿透视](https://alan757.github.io/etf-quant/#hs300) ｜ [📖 使用手册与风控](https://alan757.github.io/etf-quant/#guide) ｜ [🔭 观察池 ①③④⑤](https://alan757.github.io/etf-quant/#archive) ｜ [⚙️ Actions 运行日志](https://github.com/Alan757/etf-quant/actions)

本仓库提供一套面向**低频 / 中频尾盘交易**的完整量化研究与自动模拟盘系统，运行于 GitHub Public 免费 Actions + GitHub Pages（7 个独立 100,000 元模拟账户 + 3 条 50/50 合成曲线，聚焦 **🚀⑦ 低频双核** 与 **💎⑧ 中频错峰** 双主力方案）。

---

## 一、策略架构总览（主力双方案 + 观察池）

| 定位 | 策略 | 核心规则 | 调仓节奏 | 资金与执行建议 |
| :--- | :--- | :--- | :--- | :--- |
| **💎 主力旗舰（中频）** | **⑧ 双核 Ultra 中频错峰 50/50** | 50% `⑧-ETF`（核周五 + 卫三五错峰 · `6%` 防碎单 · 满额 35% 美金反波动核心）+ 50% `⑧-股票`（`Score/vol60` 加权 · 纯现金无长债） | 周三 / 周五尾盘看盘；周一/二/四锁仓；`60/40` 再平衡 | 合成曲线（无独立持仓）；ETF腿 1万起，股票腿 5–10万推荐 |
| **🚀 主力省心（低频）** | **⑦ 双核 Pro 50/50** | 50% `② 周频 M4`（`2%` 防碎单）+ 50% `⑥ HS300-Pro`（纯现金双盾） | **每周仅周五尾盘看 1 次**；`60/40` 再平衡 | 合成曲线（无独立持仓）；ETF腿 1万起，股票腿 5–10万推荐 |
| ⑧-ETF 腿 | **M4-Ultra 中频错峰** | 35% 美股+黄金反波动核心（周五）+ 65% M1 动量卫星（周三/五拆半）+ `511360` 防守 | 周三/五错峰（`max(2000元, 6%)` 防碎单） | 100,000 元模拟账户（约 1 万可跟） |
| ⑧-股票 腿 | **HS300-Ultra** | 复用 ⑥ 沪深300动态20池与纯现金双盾，Top4 升级为 `Score/vol60` 加权 | 每 20 交易日 + 1/5月换血（`10%` 防抖） | 100,000 元模拟账户（5–10 万推荐） |
| ② (⑦-ETF 腿) | **周频冠军 M4** | 35% 核心 + 65% M1 卫星 + `511360` 短融防守 | 周五 / 满 5 交易日（`max(2000元, 2%)` 防碎单） | 100,000 元模拟账户（约 1 万可跟） |
| ⑥ (⑦-股票 腿) | **沪深300高股息 Top4(Pro)** | 实时沪深300动态 Top20（1手≤3万）+ P1 回撤刹车（-12/-6%）+ F2 急杀熔断（22/16%） | 每 20 交易日 + 1/5月换血（纯现金无债） | 100,000 元模拟账户（5–10 万推荐） |
| 🔭 观察池 | **① 日频 M1 / ③ 红利 S15 / ④ 静态20 / ⭐⑤ 经典双核** | 日频动量、中证红利拥挤度波段、静态20龙头双护盾、②+④ 合成曲线 | 各自独立追踪，邮件置于虚线下方 | 后台持续记账与数据维护 |

> 历史多周期回测（8 年 / 12.5 年 / 19 年，含 **回撤修复天数** 与 **被套天数**）均按中国结算 **严格 FIFO 差异化红利税**（≤30天 20% / 31–365天 10% / >365天 0%）、真实交易成本测算，完整收录于在线看板 **「⚖️ 双方案对比」** 与 **「🔭 观察池 → 全8策略存档」**。

---

## 二、核心目录结构

- `etf_quant/`：核心量化引擎
  - `config.py` / `io_utils.py` / `data_health.py`：资产池、全局 `BJT` 时区、线程安全原子写（`atomic_to_csv` / `atomic_write_json`）、共享熔断器 `HostCircuitBreaker` 与数据健康追踪。
  - `data_fetcher.py`：15 只 ETF / 美股 / 指数多源抓取与缓存（腾讯 → 新浪 → 东财 / Yahoo 容灾）。
  - `all_weather.py` / `csi_dividend.py` / `strategy8_ultra.py`：M1/M4 全天候、S15 红利波段、以及策略 ⑧ 中频错峰与 `Score/vol60` 引擎。
  - `ah_data_fetcher.py` / `ah_signal_model.py`：策略 ④ 静态 20 龙头数据与选股模型。
  - `hs300_div_fetcher.py` / `hs300_div_model.py`：策略 ⑥ 沪深300动态 20 池数据与纯现金双盾模型。
  - `entry_index.py`：双核 ⑦/⑧ 通用推荐入市指数（0–100，一分双表）。
  - `paper_trader.py`：7×10 万元实盘模拟盘与三条 50/50 合成曲线（含 ETF/个股双口径除息入账、FIFO 红利税、灵活整数手凑整 `FLEX_ONE_LOT_MAX_RATIO=1.45`、60/40 再平衡预警）。
  - `email_builder.py`：轻量化响应式统一邮件渲染引擎（防 Gmail 102 KB 截断）。
  - `dashboard.py`：零外部 CDN 依赖的 **5-Tab 双主力实盘看板** 生成器（`docs/index.html`）。
- `scripts/`
  - `run_daily_paper.py`：每日 8 策略统一入口（支持 `--defer-email` / `--send-deferred-email` 实现先 push 后发信）。
  - `evening_backfill.py`：夜间选择性缓存自愈脚本（16:17 / 20:43 BJT，零修改账户账本）。
  - `run_ah_signals.py`：策略 ④ 独立运行/验证工具。
- `.github/workflows/`
  - `daily_paper.yml`：`cron-job.org` 14:44 BJT 主触发 + 14:52 / 15:24 BJT 原生兜底（预检早退 + 3× rebase 重试 + push 成功后发邮件）。
  - `evening_backfill.yml`：16:17 / 20:43 BJT 夜间自愈工作流。
- `tests/`：8 个全量测试套件（含混沌容灾、数据健康告警、夜间自愈、HS300/⑦、M4/结构图、入市指数、策略 ⑧ 500 轮压测与端到端周期测试）。

---

## 三、常用命令

```powershell
# 1. 本地运行每日 8 策略模拟盘并更新 docs/index.html（幂等）
python scripts/run_daily_paper.py

# 2. 预览含 8 策略与 ⑧ 详情的 SMTP 邮件 HTML（不改账本）
python scripts/run_daily_paper.py --test-email --preview-html scratch/email_preview_8strat.html

# 3. 运行全量单元测试
python -m unittest discover -s tests -v

# 4. 可选环境变量 / GitHub Variables
# - HS300_EXCLUDE_STAR_CHINEXT = true  （策略⑥仅买主板，默认 false）
# - NOTIFY_OBSERVER_TRADES     = false （关闭仅观察池调仓的即时邮件，仍保留周五周报汇总，默认 true）
```
