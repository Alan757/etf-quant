# A股 ETF 低频尾盘量化系统（V1–V5 多因子回测 + 1万元模拟盘 + 每日收益看板）

本系统面向**“允许空仓/债券停泊 + 仅在大机会重仓 + 每日 14:45 尾盘决策”**的低频量化需求，提供 10 大经典与原创量化因子、5 类策略家族（V1–V5）的严格样本外回测竞技、自适应 QDII 溢价风控、10,000 元实盘级模拟盘账本、防延迟自动调度与零依赖可视化看板。

---

## 一、核心目录结构

- `etf_quant/`：核心量化引擎
  - `config.py`：12 只 ETF 配置（10 只高流动性进攻标的：沪深300、中证500、中证1000、创业板、红利、证券、中概互联、纳指、标普500、黄金；+ 城投债 ETF `511220` 作为防守停泊底座；+ 上证50 作为国家队观测代理），以及自适应 QDII 溢价风控参数。
  - `data_fetcher.py`：腾讯历史日线 + 新浪/东财后复权自动兜底 + 纳指多只同类 ETF 实时溢价比价。
  - `indicators.py`：10 大因果向量化因子库（多周期加权动量、Sortino 下行波动调整动量、Kaufman 效率比 ER、乖离率过热惩罚、量价配合度、光大证券 RSRS 右偏标准分、CTA 波动率、QDII 相对溢价率、V2 国家队/大资金托底与缩量衰竭指标）。
  - `strategies.py`：V1–V5 五套独立策略（经典量价、国家队增强、多因子低换手、RSRS+波动控仓、全因子融合+城投债底座）。
  - `backtest.py`：尾盘成交 + 次日开盘成交双模式回测引擎（已计入万 1 佣金 + 单边万 5 滑点）。
  - `optimizer.py`：训练集+验证集网格寻优、邻域稳健性过滤、未参与调参的样本外 OOS 评估、纳指溢价敏感性诊断，自动导出 `configs/best_strategy.json`。
  - `paper_trader.py`：10,000 元模拟盘账本（100 股整数手限制、买一/卖一盘口成交、QDII 溢价风控、纳指同类最低溢价监测、交易日自动识别、幂等保护与手机推送）。
  - `dashboard.py`：生成零外部依赖的响应式交互看板 `docs/index.html`。
- `scripts/run_research.py`：拉取全量历史数据、运行 V1–V5 回测对比、导出最优策略与 `reports/backtest_report.md`。
- `scripts/run_daily_paper.py`：每日 14:45 模拟盘自动运行脚本（支持 `--wait-until 14:45` 与 `--reset`）。
- `.github/workflows/daily_paper.yml`：GitHub Actions 定时任务（已内置防延迟等待机制）。
- `scripts/setup_windows_task.ps1`：Windows 本机零延迟定时任务注册脚本（**无需 GitHub 也能全自动运行**）。

---

## 二、每天如何看收益曲线？（本地直接看 vs 可选 GitHub 云端看）

### 方式 A：纯本地零配置（无需 GitHub，最直接）
1. 在本机 PowerShell 中右键运行一次 `scripts/setup_windows_task.ps1`，系统会在每周一至周五 **14:45** 自动跑完模拟盘（如想配合微信/飞书推送，把环境变量配置好即可）。
2. 双击打开 [docs/index.html](docs/index.html)，即可直接在浏览器查看每日收益曲线、持仓明细、纳指溢价对比与 V1–V5 十年回测对比图（完全离线可用）。

### 方式 B：上传到你自己的 GitHub 后用手机看（3 步启用）
由于你尚未授权或绑定 GitHub 远程仓库，本机代码还没有推送到 GitHub。若以后希望用手机网页看曲线且不开电脑：
1. 在 GitHub 新建一个仓库，把本目录推送上去：
   ```powershell
   git init
   git add .
   git commit -m "init etf quant system"
   git remote add origin https://github.com/<你的用户名>/<你的仓库名>.git
   git push -u origin main
   ```
2. 在 GitHub 仓库页面：**Settings → Pages** 中将 Branch 设为 `main`、文件夹设为 `/docs` 并保存；在 **Settings → Actions → General** 中勾选 **Read and write permissions**。
3. （可选）在 **Settings → Secrets and variables → Actions** 添加 `FEISHU_WEBHOOK` / `DINGTALK_WEBHOOK` / `PUSHPLUS_TOKEN` / `SERVERCHAN_KEY`，每天 14:46 手机会自动收到收益日报与心跳通知。

---

## 三、常用命令

```powershell
# 1. 重新训练并对比 V1-V5 策略，导出最优策略与回测报告
python scripts/run_research.py

# 2. 手动运行今日 1 万元模拟盘并更新 docs/index.html
python scripts/run_daily_paper.py

# 3. 重置 1 万元模拟盘并从今天重新开始记录
python scripts/run_daily_paper.py --reset
```
