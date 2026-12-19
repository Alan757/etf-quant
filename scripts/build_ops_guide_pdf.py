"""Build concise 2-page A4-portrait Chinese cheat-sheet PDF for GitHub ops & anti-overfitting."""

from __future__ import annotations

import html
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = ROOT / "tmp" / "pdfs"
OUT_DIR = ROOT / "output" / "pdf"
OUT_PDF = OUT_DIR / "github_ops_and_methodology_guide.pdf"
HTML_PATH = TMP_DIR / "ops_guide.html"
BJT = timezone(timedelta(hours=8))


def _ascii_dash(s: str) -> str:
    return (
        s.replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2011", "-")
        .replace("\u2212", "-")
        .replace("–", "-")
        .replace("—", "-")
    )


def _find_browser() -> str:
    for p in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if Path(p).exists():
            return p
    raise FileNotFoundError("Neither Chrome nor Edge found.")


def _page_footer(num: int, total: int, note: str) -> str:
    return f"""
    <div class="p-foot">
      <span>{html.escape(_ascii_dash(note))}</span>
      <span>第 {num} / {total} 页</span>
    </div>"""


def build_html() -> str:
    now_str = datetime.now(BJT).strftime("%Y-%m-%d %H:%M")
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>三策略 GitHub 实盘运维与防过拟合速查卡</title>
<style>
  @page {{ size: A4 portrait; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Microsoft YaHei", "SimHei", "PingFang SC", sans-serif;
    background: #ffffff;
    color: #0f172a;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .page {{
    width: 210mm;
    height: 297mm;
    padding: 10mm 11.5mm 12mm 11.5mm;
    position: relative;
    page-break-after: always;
    overflow: hidden;
    background: #ffffff;
  }}
  .page:last-child {{ page-break-after: auto; }}

  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #ffffff;
    border-radius: 7px;
    padding: 11px 15px;
    margin-bottom: 9px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .hero h1 {{ font-size: 16.5pt; font-weight: 700; margin-bottom: 3px; letter-spacing: 0.3px; }}
  .hero .sub {{ font-size: 8.3pt; color: #cbd5e1; }}
  .hero-meta {{ text-align: right; font-size: 7.4pt; color: #e2e8f0; line-height: 1.5; }}

  .p-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1.5px solid #1e293b;
    padding-bottom: 4px;
    margin-bottom: 8px;
  }}
  .p-kicker {{
    display: inline-block;
    background: #0f172a;
    color: #fff;
    font-size: 7.2pt;
    font-weight: 700;
    padding: 1.5px 6px;
    border-radius: 3px;
    margin-right: 6px;
    vertical-align: middle;
  }}
  .p-title {{ font-size: 12.2pt; font-weight: 700; vertical-align: middle; }}
  .p-head-right {{ font-size: 7.6pt; color: #475569; }}

  .p-foot {{
    position: absolute;
    left: 11.5mm;
    right: 11.5mm;
    bottom: 6mm;
    display: flex;
    justify-content: space-between;
    font-size: 7pt;
    color: #64748b;
    border-top: 0.6px solid #cbd5e1;
    padding-top: 3px;
  }}

  .sec {{
    font-size: 9.8pt;
    font-weight: 700;
    color: #0f172a;
    border-left: 3.5px solid #1e3a5f;
    padding-left: 6px;
    margin: 9px 0 5px 0;
  }}
  .sec.green {{ border-left-color: #059669; }}
  .sec.blue {{ border-left-color: #0284c7; }}
  .sec.amber {{ border-left-color: #d97706; }}
  .sec.red {{ border-left-color: #dc2626; }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.45pt;
    margin-bottom: 6px;
  }}
  th, td {{
    border: 0.6px solid #cbd5e1;
    padding: 3.8px 5.5px;
    text-align: left;
    vertical-align: top;
    line-height: 1.38;
  }}
  th {{
    background: #1e293b;
    color: #fff;
    font-weight: 700;
    font-size: 7.25pt;
    text-align: center;
  }}
  td.c {{ text-align: center; white-space: nowrap; }}
  tr.alt td {{ background: #f8fafc; }}
  tr.hi-green td {{ background: #ecfdf5; }}
  tr.hi-blue td {{ background: #f0f9ff; }}
  tr.hi-red td {{ background: #fef2f2; }}

  .grid-2 {{ display: flex; gap: 8px; margin-bottom: 6px; }}
  .grid-3 {{ display: flex; gap: 7px; margin-bottom: 6px; }}
  .card {{
    flex: 1;
    border: 0.8px solid #cbd5e1;
    border-radius: 6px;
    padding: 7px 9.5px;
    background: #f8fafc;
    font-size: 7.5pt;
    line-height: 1.46;
  }}
  .card.blue {{ border-top: 3px solid #0284c7; background: #f8fcff; }}
  .card.green {{ border-top: 3px solid #059669; background: #f7fdfb; }}
  .card.amber {{ border-top: 3px solid #d97706; background: #fffdf5; }}
  .card.red {{ border-top: 3px solid #dc2626; background: #fffafa; }}
  .card h3 {{ font-size: 8.5pt; font-weight: 700; color: #0f172a; margin-bottom: 3px; }}
  .card ul, .card ol {{ padding-left: 14px; }}
  .card li {{ margin-bottom: 2px; }}

  .step-strip {{
    display: flex;
    gap: 6px;
    margin-bottom: 7px;
  }}
  .step-box {{
    flex: 1;
    border: 0.8px solid #cbd5e1;
    border-top: 3px solid #1e3a5f;
    border-radius: 5px;
    padding: 6.5px 8px;
    background: #f8fafc;
    font-size: 7.3pt;
    line-height: 1.44;
  }}
  .step-box b.st {{ display: block; font-size: 8.1pt; color: #0f172a; margin-bottom: 2.5px; }}
  .mono {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7pt;
    background: #e2e8f0;
    padding: 0.5px 3px;
    border-radius: 2px;
  }}
  .callout {{
    background: #f1f5f9;
    border: 0.8px solid #cbd5e1;
    border-left: 3.5px solid #0284c7;
    border-radius: 5px;
    padding: 6.5px 10px;
    font-size: 7.45pt;
    line-height: 1.46;
    margin: 5px 0 6px 0;
  }}
  .callout.amber {{ background: #fffbeb; border-color: #fde68a; border-left-color: #d97706; }}
  .kpi-row {{ display: flex; gap: 7px; margin: 5px 0 7px 0; }}
  .kpi {{
    flex: 1;
    background: #f0f9ff;
    border: 0.8px solid #bae6fd;
    border-radius: 5px;
    padding: 6px 8px;
    text-align: center;
  }}
  .kpi .lbl {{ font-size: 6.9pt; color: #475569; }}
  .kpi .val {{ font-size: 11.2pt; font-weight: 700; color: #0c4a6e; margin-top: 1px; }}
  .kpi .sub {{ font-size: 6.7pt; color: #64748b; }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="page">
  <div class="hero">
    <div>
      <h1>三策略 GitHub 实盘运维与防过拟合速查卡</h1>
      <div class="sub">日频冠军 M1 | 周频冠军 M4 | 中证红利冠军 S15 - 各 100,000 元真实盘面模拟 + 纯 SMTP 邮件提醒</div>
    </div>
    <div class="hero-meta">
      <div>仓库: <b>Alan757/etf-quant</b></div>
      <div>看板: alan757.github.io/etf-quant</div>
      <div>主定时: 14:43 BJT (零等待方案B)</div>
      <div>生成时间: {now_str} BJT</div>
    </div>
  </div>

  <div class="sec green">一、上线与收尾清单 (代码已推送至 main, 网页端仅剩 3 步设置)</div>
  <div class="step-strip">
    <div class="step-box">
      <b class="st">1. 准备邮箱授权码</b>
      QQ邮箱: 设置 -&gt; 账户 -&gt; 开启 <b>POP3/SMTP</b> 获取 16 位授权码。<br/>
      163: <span class="mono">smtp.163.com</span><br/>
      Gmail: 应用专用密码 <span class="mono">smtp.gmail.com</span>
    </div>
    <div class="step-box">
      <b class="st">2. 开写回权限 &amp; Pages</b>
      <b>Actions -&gt; General:</b> 选 <span class="mono">Read and write permissions</span> 并保存。<br/>
      <b>Pages:</b> Branch 选 <span class="mono">main</span>, 目录选 <span class="mono">/docs</span> 并保存。
    </div>
    <div class="step-box">
      <b class="st">3. 填写 SMTP Secrets</b>
      在 <b>Settings -&gt; Secrets -&gt; Actions</b> 添加:<br/>
      <span class="mono">SMTP_HOST</span> <span class="mono">SMTP_USER</span><br/>
      <span class="mono">SMTP_PASS</span> <span class="mono">SMTP_TO</span><br/>
      推荐加 <span class="mono">DASHBOARD_URL</span>
    </div>
    <div class="step-box">
      <b class="st">4. 一键测试验证</b>
      进入 <b>Actions -&gt; Run workflow</b>, 将 <span class="mono">test_email</span> 设为 <span class="mono">true</span> 运行。<br/>
      约 1 分钟收信确认(如进垃圾箱请设白名单), 账本不会被修改。
    </div>
  </div>

  <div class="sec blue">二、SMTP 邮件触发矩阵与正文内容</div>
  <table>
    <thead>
      <tr>
        <th style="width:28%">触发场景</th>
        <th style="width:12%">是否发信</th>
        <th style="width:60%">邮件标题格式与关键提示</th>
      </tr>
    </thead>
    <tbody>
      <tr class="hi-green">
        <td><b>周一至四, 有买卖调仓 (15:00前)</b></td>
        <td class="c"><b>发信</b></td>
        <td><span class="mono">[ETF调仓指令] 日期 | ...</span> 绿条提示 15:00 前限价单执行。</td>
      </tr>
      <tr class="hi-red">
        <td><b>有买卖调仓, 但延迟过 15:00</b></td>
        <td class="c"><b>发信</b></td>
        <td><span class="mono">[已过收盘-次日开盘补单] 日期 | ...</span> 红条提示下一交易日 09:30 开盘集合竞价/前5分钟补单, 切勿追高。</td>
      </tr>
      <tr class="alt">
        <td><b>周一至四, 三策略全部无操作</b></td>
        <td class="c">不发</td>
        <td>默认 <span class="mono">NOTIFY_MODE=trades_only</span> 静默记账并更新看板, 拒绝刷屏 (改为 <span class="mono">always</span> 则每天发)。</td>
      </tr>
      <tr class="hi-blue">
        <td><b>每周五收盘 (无论有无调仓)</b></td>
        <td class="c"><b>发信</b></td>
        <td><span class="mono">[ETF周报-系统正常] 日期 | ...</span> 周五存活心跳周报, 含 60 天防休眠提醒。</td>
      </tr>
      <tr>
        <td><b>法定节假日 / 周末 / 重复兜底</b></td>
        <td class="c">不发</td>
        <td>识别 <span class="mono">quote_date != 今日</span> 或已记账 (<span class="mono">SKIPPED_ALREADY_RECORDED</span>) 直接退出。</td>
      </tr>
      <tr class="hi-red">
        <td><b>行情全挂 / 脏数据 / 程序异常</b></td>
        <td class="c"><b>立即发</b></td>
        <td><span class="mono">[ETF监控异常] 日期 | 请检查日志</span> 附报错摘要与堆栈, 防止无声故障。</td>
      </tr>
    </tbody>
  </table>

  <div class="card blue" style="margin-bottom:7px;">
    <h3>每封邮件固定包含的 4 块核心信息 (纯文本 + HTML 双格式, 零外链大图防进垃圾箱)</h3>
    <ol>
      <li><b>顶部状态与实时溢价:</b> 北京时间、行情源 (<span class="mono">tencent</span> / <span class="mono">sina</span>)、纳指 <span class="mono">513100</span> vs 标普 <span class="mono">513500</span> 实时溢价差、右上角「打开在线看板」直达按钮。</li>
      <li><b>调仓前后仓位与买卖指令 (仅展开今日有操作的策略):</b> 操作前仓位 -&gt; 红买/绿卖明细 (10万股数、盘口价、金额、<b>1万元等比参考金额</b>、佣金、已实现盈亏) -&gt; 涨跌停未成交提示 (如有) -&gt; 操作后仓位 + 触发理由。</li>
      <li><b>三大核心策略 vs 纳指 / 沪深300 实时收益率对比总表 (同起点 100,000 元):</b> 对比 <span class="mono">M1</span> / <span class="mono">M4</span> / <span class="mono">S15</span> 及 5 条基准 (<span class="mono">513100</span> / <span class="mono">IXIC</span> / <span class="mono">510300</span> / <span class="mono">515180</span> / <span class="mono">513500</span>), 列出当前资产、累计实时收益率、当日涨跌、<b>相对纳指ETF超额</b>、<b>相对沪深300超额</b>、当前回撤与持仓。</li>
      <li><b>周五存活心跳 (仅周五):</b> 确认自动化正常运行, 并提醒每 1-2 个月顺手点一次仓库或手动跑测试, 避免 GitHub 60 天休眠。</li>
    </ol>
  </div>

  <div class="sec">三、查看图表与历史记录的 3 种方式</div>
  <div class="grid-3">
    <div class="card green">
      <h3>方式 1: 在线看板 (最推荐)</h3>
      <p>手机/电脑直接打开 <span class="mono">alan757.github.io/etf-quant</span>, 免登录自动更新:</p>
      <ul>
        <li><b>Tab 1:</b> 三策略 vs 5基准实时曲线 (可悬停查值、开关基准)、持仓+1万参考、操作明细与判定档案。</li>
        <li><b>Tab 2-4:</b> V1-V7 回测、中证红利 16 策略、全天候双频研究。</li>
      </ul>
    </div>
    <div class="card blue">
      <h3>方式 2: 本地离线查看</h3>
      <p>双击打开项目内 <span class="mono">docs/index.html</span> (零外部网络依赖, 离线秒开)。</p>
      <p style="margin-top:4px;">想把 GitHub 跑出的最新净值和 CSV 账本同步回本地, 在目录执行一次 <span class="mono">git pull</span> 再刷新网页即可。</p>
    </div>
    <div class="card amber">
      <h3>方式 3: 静态图与 PDF</h3>
      <p>仓库网页可直接浏览高清图与两份完整报告:</p>
      <ul>
        <li><span class="mono">reports/*_timeline.png</span></li>
        <li><span class="mono">reports/all_weather_arena.png</span></li>
        <li><span class="mono">etf_quant_champions_report.pdf</span></li>
        <li><span class="mono">three_strategies_logic_manual.pdf</span></li>
      </ul>
    </div>
  </div>

  <div class="callout">
    <b>日常运维一句话总结:</b> 正常交易日不用管它; <b>收到邮件看操作指令和前后仓位, 想看折线图点右上角按钮进 Pages 看板</b>。
  </div>

  {_page_footer(1, 2, "Alan757/etf-quant | 默认仅监听核心三策略 (M1 / M4 / S15) | SMTP 授权码仅存于 GitHub Secrets")}
</div>

<!-- ==================== PAGE 2 ==================== -->
<div class="page">
  <div class="p-head">
    <div class="p-head-left">
      <span class="p-kicker">稳定性与方法论</span>
      <span class="p-title">GitHub Actions 额度评估、数据口径与防过拟合机制</span>
    </div>
    <div class="p-head-right">方案 B (14:43 BJT 零等待)</div>
  </div>

  <div class="sec blue">四、GitHub Actions 耗时、额度评估与 7 道防失败机制</div>
  <div class="kpi-row">
    <div class="kpi"><div class="lbl">主任务定时 (BJT)</div><div class="val">14:43</div><div class="sub">零等待直接执行 (方案B)</div></div>
    <div class="kpi"><div class="lbl">幂等兜底定时 (BJT)</div><div class="val">15:37</div><div class="sub">主任务丢失时自动补录</div></div>
    <div class="kpi"><div class="lbl">单次预计耗时</div><div class="val">~1 分钟</div><div class="sub">超时硬限 10 分钟</div></div>
    <div class="kpi"><div class="lbl">月度额度消耗 (21天)</div><div class="val">~40 分钟</div><div class="sub">Public 无限 / Private 仅占 2%</div></div>
  </div>
  <p style="font-size:7.3pt;color:#475569;margin-bottom:5px;">
    注: 原先 14:07 唤醒干等 38 分钟至 14:45 预计月耗 ~840 分钟 (占私有免费额度 42% 且长挂易被节点回收); 切换为<b>方案 B (14:43 零等待)</b>后大幅压低超时与断连风险, 若遇极端排队过 15:00 则自动红条提示次日开盘补单。
  </p>

  <div class="grid-2">
    <div class="card blue">
      <h3>防故障机制 (1-4)</h3>
      <ul>
        <li><b>1. 双定时容错:</b> 14:43 主任务 + 15:37 兜底任务, 主任务成功时兜底靠幂等性 5 秒退出且不重发邮件。</li>
        <li><b>2. 串行并发锁 + 变基推送:</b> <span class="mono">concurrency: daily-paper-trade</span> 防双写 CSV; <span class="mono">pull --rebase --autostash</span> 防推送冲突。</li>
        <li><b>3. 双实时行情源切换:</b> 腾讯 <span class="mono">qt.gtimg.cn</span> 重试 3 次失败自动切新浪 <span class="mono">hq.sinajs.cn</span> (带 Referer)。</li>
        <li><b>4. 脏数据闸门:</b> 下单前校验核心 ETF <span class="mono">price &gt; 0</span> 且单日涨跌幅 <span class="mono">&lt;= 15%</span>, 异常直接阻断并告警。</li>
      </ul>
    </div>
    <div class="card green">
      <h3>防故障机制 (5-7)</h3>
      <ul>
        <li><b>5. 日期新鲜度 + 缓存兜底:</b> 修复 <span class="mono">checkout</span> 重置文件 <span class="mono">mtime</span> 导致的旧缓存 bug; 改按最后一行交易日校验, 海外超时回退本地缓存。</li>
        <li><b>6. 节假日快速跳过:</b> 校验 <span class="mono">quote_date == 今日</span>, 周末与法定节假日 5 秒退出、不记账、不发信。</li>
        <li><b>7. SMTP 容错与异常告警:</b> 兼容 465 SSL / 587 STARTTLS, 3 次退避重试; 发信失败不阻断账本提交; 未捕获异常立即发告警邮件。</li>
      </ul>
    </div>
  </div>

  <div class="sec">五、每日尾盘抓取数据的时间口径 (T = 当天 14:43 BJT)</div>
  <table>
    <thead>
      <tr>
        <th style="width:29%">数据项</th>
        <th style="width:17%">实际日期口径</th>
        <th style="width:54%">来源说明与对实盘的影响</th>
      </tr>
    </thead>
    <tbody>
      <tr class="hi-green">
        <td><b>15只ETF 现价/盘口/成交额</b></td>
        <td class="c"><b>当天 T 实时</b></td>
        <td>腾讯/新浪实时接口, M1 与 M4 全部均线、Slope*R2、RSRS、下行波动与成交价 100% 实时。</td>
      </tr>
      <tr class="hi-green">
        <td><b>513100 / 513500 溢价率</b></td>
        <td class="c"><b>当天 T 实时</b></td>
        <td>当天 14:43 现价 vs 盘中 IOPV 或今晨美股刚收盘最新净值, 与券商盘面实时溢价一致。</td>
      </tr>
      <tr class="hi-green">
        <td><b>S15 价格类指标 (MA/BIAS20)</b></td>
        <td class="c"><b>当天 T 实时</b></td>
        <td>用 515180 与 510300 当天实时涨跌推算 T 日点位, 暴跌破位当天即可触发 PE 护盾。</td>
      </tr>
      <tr class="alt">
        <td><b>S15 官方 PE-TTM / 拥挤度</b></td>
        <td class="c"><b>前一天 T-1</b></td>
        <td>中证官网 17:00-18:00 才公布当日官方值; 3年/250日分位变化极慢, 差1天影响微弱。</td>
      </tr>
      <tr>
        <td><b>4条 A股ETF 基准</b></td>
        <td class="c"><b>当天 T 实时</b></td>
        <td>513100 / 513500 / 510300 / 515180 同分同秒实时对比。</td>
      </tr>
      <tr class="alt">
        <td><b>纳斯达克综指基准 (IXIC)</b></td>
        <td class="c"><b>今晨刚收盘</b></td>
        <td>14:43 美股尚未开盘, 取最近美股交易日官方收盘价, 无未来信息。</td>
      </tr>
    </tbody>
  </table>

  <div class="sec amber">六、M1 与 M4 训练与筛选中的 6 道防过拟合防线 &amp; 2 个局限</div>
  <div class="grid-2">
    <div class="card amber">
      <h3>6 道防过拟合防线 (all_weather.py)</h3>
      <ol>
        <li><b>单家族内部零 OOS 窥视:</b> 寻优锁死在 2017-06 至 2024-06, 2024-07 至 2026-12 (2.5年) 盲测不可见。</li>
        <li><b>3-Block 时序 CV + 最差块惩罚:</b> 切为 B1(17-19)/B2(20-22)/B3(23-24H1), 得分 = <span class="mono">0.55*均值 + 0.30*最差块 + 0.15*验证次日开盘</span>。</li>
        <li><b>邻域高原平滑:</b> <span class="mono">0.55*自身 + 0.45*相邻均值</span>, 淘汰参数孤岛尖峰。</li>
        <li><b>极低自由度网格:</b> 每家族每频率仅搜 <b>8 组 (2x2x2)</b> 粗粒度参数; 其余规则由经济学先验固定; 回撤修复与操频仅作展示不入分。</li>
        <li><b>零未来函数 + 12项硬门禁:</b> 2024-10-08 截断误差 <b>0.0</b>; 35% 随机延迟次日开盘 P50 与 100% 次日开盘均跑赢纳指 IXIC。</li>
        <li><b>事后配对检验佐证:</b> 6年「半年再训练 vs 冻结」t 检验均不显著 (M4: p=0.932, M1: p=0.505), 印证参数处于宽高原。</li>
      </ol>
    </div>
    <div class="card red">
      <h3>仍需正视的 2 个局限 (诚实校准)</h3>
      <ul>
        <li><b>1. 跨家族横向选冠用到了 OOS:</b> 虽然单家族内部零 OOS 窥视, 但在 M1-M5 决出赛道冠军时综合了 OOS、全期与熊市下限。缓解证据: 周频 <b>5/5</b> 家族、日频 <b>4/5</b> 家族全部通过 12 项硬门禁, M1/M3/M4 全期年化集中于 18.1%-19.4%, 非独苗运气。</li>
        <li><b>2. 结构设计含历史经验先验:</b> 如「513100-&gt;513500 智能溢价替代」与「短融 511360 底座」是在观察近年市场结构后提出的改进。真正零后见之明的最终检验, 正是你刚上线 GitHub 的<b>未来每日真实盘面样本外跟踪</b>。</li>
      </ul>
      <div style="margin-top:6px;padding:5px 7px;background:#ffffff;border:0.6px solid #fecaca;border-radius:4px;font-size:7.1pt;color:#7f1d1d;">
        <b>合理预期锚点:</b> 周频 M4 长期参考年化 12%-18% / 回撤 -16% 至 -22%; 红利 S15 参考年化 9%-13% / 回撤 -18% 至 -25%。请留足安全边际。
      </div>
    </div>
  </div>

  <div class="callout amber">
    <b>提醒:</b> 本文档仅供个人量化策略运维与研究复盘使用, 不构成任何实盘投资建议。若需调整策略参数或增加新功能, 请先在本地回测验证后再推送至 GitHub。
  </div>

  {_page_footer(2, 2, "Alan757/etf-quant | 源码参考: .github/workflows/daily_paper.yml, etf_quant/all_weather.py, etf_quant/paper_trader.py")}
</div>

</body>
</html>
"""
    return _ascii_dash(doc)


def main() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(build_html(), encoding="utf-8")
    browser = _find_browser()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        HTML_PATH.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0 or not OUT_PDF.exists():
        raise RuntimeError(f"PDF print failed (rc={res.returncode}): {res.stderr}")
    print(f"Generated PDF: {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
