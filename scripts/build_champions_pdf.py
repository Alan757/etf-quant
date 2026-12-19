"""Build polished 5-page A4-landscape Chinese PDF report of the three champion strategies + V6 audit."""

from __future__ import annotations

import base64
import html
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = ROOT / "tmp" / "pdfs"
OUT_DIR = ROOT / "output" / "pdf"
OUT_PDF = OUT_DIR / "etf_quant_champions_report.pdf"
HTML_PATH = TMP_DIR / "champions_report.html"


def _b64_png(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Missing required chart: {path}")
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _fmt_pct(v: float, digits: int = 2, signed: bool = False) -> str:
    p = float(v) * 100.0
    if signed:
        return f"{p:+.{digits}f}%"
    return f"{p:.{digits}f}%"


def _fmt_rec(m: dict) -> str:
    r = int(m.get("max_dd_recovery_days", 0))
    if r == 0:
        return "0天"
    if m.get("max_dd_recovered", r > 0) and r > 0:
        return f"{r}天"
    return f"未收回(已{int(m.get('max_dd_elapsed_days', 0))}天)"


def _fmt_op(m: dict) -> str:
    ops = int(m.get("op_count", 0))
    if ops <= 0:
        return "不操作"
    return f"{float(m.get('avg_days_per_op', 0.0)):.1f}天"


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
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    raise FileNotFoundError("Neither Chrome nor Edge executable found for PDF printing.")


def _page_header(title: str, subtitle: str) -> str:
    return f"""
    <div class="p-head">
      <div class="p-head-left">
        <span class="p-kicker">A股 ETF 尾盘低频量化研究</span>
        <span class="p-title">{html.escape(_ascii_dash(title))}</span>
      </div>
      <div class="p-head-right">{html.escape(_ascii_dash(subtitle))}</div>
    </div>"""


def _page_footer(page_num: int, total: int, note: str = "最大回撤修复与平均操作间隔仅作展示参考, 不参与任何评分或选优") -> str:
    return f"""
    <div class="p-foot">
      <span>{html.escape(_ascii_dash(note))}</span>
      <span>第 {page_num} / {total} 页</span>
    </div>"""


def build_html() -> str:
    aw = json.loads((ROOT / "reports" / "all_weather_results.json").read_text(encoding="utf-8"))
    best_aw = json.loads((ROOT / "configs" / "best_all_weather.json").read_text(encoding="utf-8"))
    cd = json.loads((ROOT / "reports" / "csi_dividend_results.json").read_text(encoding="utf-8"))

    dw = aw["models"]["daily"][aw["winners"]["daily"]["family"]]
    ww = aw["models"]["weekly"][aw["winners"]["weekly"]["family"]]
    v6 = aw["baseline_v6_511360"]
    ix = aw["benchmarks"]["ixic"]
    nq = aw["benchmarks"]["nq_513100"]

    s15 = cd["strategies"]["s15"]
    s15_f = s15["metrics_close"]["full"]
    s15_o = s15["metrics_close"]["oos"]
    s15_oo = s15["metrics_next_open"]["oos"]
    s0_f = cd["strategies"]["s0"]["metrics_close"]["full"]
    s0_o = cd["strategies"]["s0"]["metrics_close"]["oos"]
    s15_last_date = cd["dates"][-1]
    s15_last_h = float(cd["s_best_weights"]["H00922"][-1]) * 100.0
    s15_last_c = float(cd["s_best_weights"]["CASH"][-1]) * 100.0
    s15_holding_txt = f"中证红利(H00922) {s15_last_h:.0f}% + 现金 {s15_last_c:.0f}%"
    s15_corr = cd["correlations_vs_v4"]["s_best_vs_v4"]

    img_daily = _b64_png(ROOT / "reports" / "daily_winner_m1_timeline.png")
    img_weekly = _b64_png(ROOT / "reports" / "weekly_winner_m4_timeline.png")
    img_div = _b64_png(ROOT / "reports" / "csi_dividend_arena.png")
    img_arena = _b64_png(ROOT / "reports" / "all_weather_arena.png")

    # Full comparison table rows on Page 1
    comp_rows = [
        (
            "日频冠军 M1",
            "2017-06 至 2026-12",
            "12项全过",
            _fmt_pct(dw["full"]["cagr"]),
            _fmt_pct(dw["full"]["max_drawdown"]),
            f"{dw['full']['sharpe']:.2f}",
            f"{dw['full']['calmar']:.2f}",
            _fmt_pct(dw["oos"]["cagr"]),
            _fmt_pct(dw["oos"]["max_drawdown"]),
            _fmt_pct(dw["delay_35"]["oos_cagr_p50"]),
            _fmt_pct(dw["next_open_oos"]["cagr"]),
            _fmt_rec(dw["full"]),
            _fmt_op(dw["full"]),
            "row-hi-red",
        ),
        (
            "周频冠军 M4",
            "2017-06 至 2026-12",
            "12项全过",
            _fmt_pct(ww["full"]["cagr"]),
            _fmt_pct(ww["full"]["max_drawdown"]),
            f"{ww['full']['sharpe']:.2f}",
            f"{ww['full']['calmar']:.2f}",
            _fmt_pct(ww["oos"]["cagr"]),
            _fmt_pct(ww["oos"]["max_drawdown"]),
            _fmt_pct(ww["delay_35"]["oos_cagr_p50"]),
            _fmt_pct(ww["next_open_oos"]["cagr"]),
            _fmt_rec(ww["full"]),
            _fmt_op(ww["full"]),
            "row-hi-blue",
        ),
        (
            "红利冠军 S15",
            "2014-06 至 2026-12",
            "8项胜S0",
            _fmt_pct(s15_f["cagr"]),
            _fmt_pct(s15_f["max_drawdown"]),
            f"{s15_f['sharpe']:.2f}",
            f"{s15_f['calmar']:.2f}",
            _fmt_pct(s15_o["cagr"]),
            _fmt_pct(s15_o["max_drawdown"]),
            "-",
            _fmt_pct(s15_oo["cagr"]),
            _fmt_rec(s15_f),
            _fmt_op(s15_f),
            "row-hi-green",
        ),
        (
            "上版参考 V6_511360",
            "2017-06 至 2026-12",
            "参考",
            _fmt_pct(v6["full"]["cagr"]),
            _fmt_pct(v6["full"]["max_drawdown"]),
            f"{v6['full']['sharpe']:.2f}",
            f"{v6['full']['calmar']:.2f}",
            _fmt_pct(v6["oos"]["cagr"]),
            _fmt_pct(v6["oos"]["max_drawdown"]),
            _fmt_pct(v6["delay_35"]["oos_cagr_p50"]),
            _fmt_pct(v6["next_open_oos"]["cagr"]),
            _fmt_rec(v6["full"]),
            _fmt_op(v6["full"]),
            "",
        ),
        (
            "静态纳指 IXIC",
            "2017-06 至 2026-12",
            "长期基准",
            _fmt_pct(ix["full"]["cagr"]),
            _fmt_pct(ix["full"]["max_drawdown"]),
            f"{ix['full']['sharpe']:.2f}",
            f"{ix['full']['calmar']:.2f}",
            _fmt_pct(ix["oos"]["cagr"]),
            _fmt_pct(ix["oos"]["max_drawdown"]),
            "-",
            "-",
            _fmt_rec(ix["full"]),
            "买入持有",
            "row-muted",
        ),
        (
            "静态红利 S0 (H00922)",
            "2014-06 至 2026-12",
            "红利基准",
            _fmt_pct(s0_f["cagr"]),
            _fmt_pct(s0_f["max_drawdown"]),
            f"{s0_f['sharpe']:.2f}",
            f"{s0_f['calmar']:.2f}",
            _fmt_pct(s0_o["cagr"]),
            _fmt_pct(s0_o["max_drawdown"]),
            "-",
            _fmt_pct(s0_o["cagr"]),
            _fmt_rec(s0_f),
            "买入持有",
            "row-muted",
        ),
    ]
    comp_html = "\n".join(
        f"""<tr class="{r[13]}">
          <td class="left"><b>{html.escape(r[0])}</b></td>
          <td class="center">{html.escape(r[1])}</td>
          <td class="center">{html.escape(r[2])}</td>
          <td>{r[3]}</td><td class="neg">{r[4]}</td><td>{r[5]}</td><td>{r[6]}</td>
          <td>{r[7]}</td><td class="neg">{r[8]}</td><td>{r[9]}</td><td>{r[10]}</td>
          <td>{r[11]}</td><td>{r[12]}</td>
        </tr>"""
        for r in comp_rows
    )

    reg_keys = ["r_2018_bear", "r_19_21_bull", "r_2022_bear", "r_23_24h1_val", "r_oos"]
    def _reg_cell(d: dict) -> str:
        ret = float(d["total_return"])
        cls = "pos" if ret >= 0 else "neg"
        return f'<span class="{cls}">{_fmt_pct(ret, 1, True)}</span> / {_fmt_pct(d["max_drawdown"], 1)}'

    reg_html = "\n".join(
        f"""<tr>
          <td class="left"><b>{html.escape(_ascii_dash(ix['regimes'][k]['label']))}</b></td>
          <td>{_reg_cell(dw['regimes'][k])}</td>
          <td>{_reg_cell(ww['regimes'][k])}</td>
          <td>{_reg_cell(v6['regimes'][k])}</td>
          <td>{_reg_cell(ix['regimes'][k])}</td>
          <td>{_reg_cell(nq['regimes'][k])}</td>
        </tr>"""
        for k in reg_keys
    )

    # Extra stress rows for page 5
    d_s2 = _fmt_pct(dw["slippage_2x_full"]["cagr"])
    w_s2 = _fmt_pct(ww["slippage_2x_full"]["cagr"])
    d_p10 = _fmt_pct(dw["delay_35"]["oos_cagr_p10"])
    w_p10 = _fmt_pct(ww["delay_35"]["oos_cagr_p10"])
    d_fp50 = _fmt_pct(dw["delay_35"]["full_cagr_p50"])
    w_fp50 = _fmt_pct(ww["delay_35"]["full_cagr_p50"])

    generated_at = _ascii_dash(aw["generated_at"])
    latest_date = _ascii_dash(aw["latest_date"])

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>三大冠军策略研究与持仓结构报告</title>
<style>
  @page {{
    size: A4 landscape;
    margin: 0;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Microsoft YaHei", "SimHei", "PingFang SC", sans-serif;
    background: #ffffff;
    color: #0f172a;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .page {{
    width: 297mm;
    height: 210mm;
    padding: 9mm 11mm 9mm 11mm;
    position: relative;
    page-break-after: always;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    background: #ffffff;
  }}
  .page:last-child {{ page-break-after: auto; }}

  /* Header & Footer */
  .p-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1.5px solid #1e293b;
    padding-bottom: 4px;
    margin-bottom: 7px;
    flex: 0 0 auto;
  }}
  .p-kicker {{
    display: inline-block;
    background: #0f172a;
    color: #ffffff;
    font-size: 7.5pt;
    font-weight: 700;
    padding: 1.5px 6px;
    border-radius: 3px;
    margin-right: 7px;
    vertical-align: middle;
    letter-spacing: 0.3px;
  }}
  .p-title {{
    font-size: 13pt;
    font-weight: 700;
    color: #0f172a;
    vertical-align: middle;
  }}
  .p-head-right {{
    font-size: 8pt;
    color: #475569;
  }}
  .p-foot {{
    position: absolute;
    left: 11mm;
    right: 11mm;
    bottom: 5.5mm;
    display: flex;
    justify-content: space-between;
    font-size: 7.2pt;
    color: #64748b;
    border-top: 0.6px solid #cbd5e1;
    padding-top: 3px;
  }}

  /* Cover Hero on Page 1 */
  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #ffffff;
    border-radius: 7px;
    padding: 11px 16px;
    margin-bottom: 9px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .hero h1 {{
    font-size: 18pt;
    font-weight: 700;
    letter-spacing: 0.5px;
    margin-bottom: 3px;
  }}
  .hero .sub {{
    font-size: 8.8pt;
    color: #cbd5e1;
  }}
  .hero-meta {{
    text-align: right;
    font-size: 7.8pt;
    color: #e2e8f0;
    line-height: 1.55;
  }}

  /* KPI Cards */
  .kpi-row {{
    display: flex;
    gap: 8px;
    margin-bottom: 9px;
  }}
  .kpi-card {{
    flex: 1;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 8px 10px;
    background: #f8fafc;
  }}
  .kpi-card.red {{ border-top: 3px solid #ef4444; }}
  .kpi-card.blue {{ border-top: 3px solid #0284c7; }}
  .kpi-card.green {{ border-top: 3px solid #10b981; }}
  .kpi-tag {{
    font-size: 7.6pt;
    font-weight: 700;
    color: #475569;
    margin-bottom: 2px;
  }}
  .kpi-name {{
    font-size: 10.2pt;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 4px;
  }}
  .kpi-main {{
    font-size: 12.2pt;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 3px;
  }}
  .kpi-sub {{
    font-size: 7.6pt;
    color: #334155;
    line-height: 1.45;
  }}
  .kpi-hold {{
    margin-top: 4px;
    padding-top: 4px;
    border-top: 0.6px dashed #cbd5e1;
    font-size: 7.6pt;
    color: #0f172a;
  }}

  /* Section Titles */
  .sec-title {{
    font-size: 9.8pt;
    font-weight: 700;
    color: #0f172a;
    border-left: 3px solid #1e3a5f;
    padding-left: 6px;
    margin: 7px 0 4px 0;
  }}

  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.5pt;
    margin-bottom: 5px;
  }}
  th, td {{
    border: 0.6px solid #cbd5e1;
    padding: 3.6px 4.5px;
    text-align: right;
    white-space: nowrap;
  }}
  th {{
    background: #1e293b;
    color: #ffffff;
    font-weight: 700;
    text-align: center;
    font-size: 7.1pt;
  }}
  td.left {{ text-align: left; }}
  td.center {{ text-align: center; }}
  tr.row-hi-red td {{ background: #fef2f2; }}
  tr.row-hi-blue td {{ background: #f0f9ff; }}
  tr.row-hi-green td {{ background: #ecfdf5; }}
  tr.row-muted td {{ background: #f1f5f9; color: #334155; }}
  .pos {{ color: #b91c1c; font-weight: 700; }}
  .neg {{ color: #15803d; font-weight: 700; }}

  /* Note strip */
  .note-box {{
    background: #f1f5f9;
    border: 0.8px solid #cbd5e1;
    border-left: 3.5px solid #475569;
    border-radius: 4px;
    padding: 6px 10px;
    font-size: 7.5pt;
    color: #1e293b;
    line-height: 1.5;
    margin-top: 6px;
  }}

  /* Chart pages */
  .metric-strip {{
    display: flex;
    gap: 6px;
    margin-bottom: 5px;
    flex: 0 0 auto;
  }}
  .ms-item {{
    flex: 1;
    background: #f8fafc;
    border: 0.7px solid #cbd5e1;
    border-radius: 4px;
    padding: 3.5px 6px;
    text-align: center;
  }}
  .ms-item .lbl {{ font-size: 6.7pt; color: #64748b; }}
  .ms-item .val {{ font-size: 8.6pt; font-weight: 700; color: #0f172a; margin-top: 1px; }}
  .chart-frame {{
    flex: 1 1 auto;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 0;
    padding-bottom: 4mm;
  }}
  .chart-frame img {{
    max-width: 100%;
    max-height: 100%;
    width: auto;
    height: auto;
    object-fit: contain;
    border: 0.5px solid #e2e8f0;
    border-radius: 3px;
  }}

  /* Page 5 layout */
  .p5-chart {{
    height: 125mm;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 5px;
  }}
  .p5-chart img {{
    max-width: 100%;
    max-height: 100%;
    width: auto;
    height: auto;
    object-fit: contain;
    border: 0.5px solid #e2e8f0;
    border-radius: 3px;
  }}
  .two-col {{
    display: flex;
    gap: 8px;
    flex: 1 1 auto;
    padding-bottom: 4.5mm;
  }}
  .info-card {{
    flex: 1;
    background: #f8fafc;
    border: 0.8px solid #cbd5e1;
    border-radius: 6px;
    padding: 7px 10px;
    font-size: 7.4pt;
    line-height: 1.5;
    color: #1e293b;
  }}
  .info-card.blue-top {{ border-top: 3px solid #0284c7; }}
  .info-card.amber-top {{ border-top: 3px solid #d97706; }}
  .info-card h3 {{
    font-size: 8.8pt;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 4px;
  }}
  .info-card ul {{ padding-left: 14px; }}
  .info-card li {{ margin-bottom: 2.5px; }}
</style>
</head>
<body>

<!-- PAGE 1: EXECUTIVE SUMMARY -->
<div class="page">
  <div class="hero">
    <div>
      <h1>三大冠军策略研究与历史持仓报告</h1>
      <div class="sub">日频冠军 (M1) + 周频冠军 (M4) + 中证红利冠军 (S15) | 含延迟压力测试与 V6_511360 过拟合审计</div>
    </div>
    <div class="hero-meta">
      <div>数据截止: <b>{latest_date}</b></div>
      <div>报告生成: {generated_at}</div>
      <div>防过拟合: 3-Block 时序 CV + 邻域高原平滑</div>
      <div>安全底座: 短融ETF(511360, 上市&gt;=2020-09-25)</div>
    </div>
  </div>

  <div class="kpi-row">
    <div class="kpi-card red">
      <div class="kpi-tag">日频尾盘冠军 · 12项硬门禁全过</div>
      <div class="kpi-name">{html.escape(_ascii_dash(dw['name']))}</div>
      <div class="kpi-main">全期 {_fmt_pct(dw['full']['cagr'])} / 回撤 {_fmt_pct(dw['full']['max_drawdown'])}</div>
      <div class="kpi-sub">OOS: {_fmt_pct(dw['oos']['cagr'])} (回撤 {_fmt_pct(dw['oos']['max_drawdown'])}) | 夏普 {dw['full']['sharpe']:.2f} | 卡玛 {dw['full']['calmar']:.2f}<br/>35%延迟OOS P50: {_fmt_pct(dw['delay_35']['oos_cagr_p50'])} | 操频(展示): {_fmt_op(dw['full'])}</div>
      <div class="kpi-hold"><b>最新持仓 ({dw['latest_date']}):</b> {html.escape(_ascii_dash(dw['latest_holding']))}</div>
    </div>
    <div class="kpi-card blue">
      <div class="kpi-tag">周频冠军 (一周一次) · 12项硬门禁全过</div>
      <div class="kpi-name">{html.escape(_ascii_dash(ww['name']))}</div>
      <div class="kpi-main">全期 {_fmt_pct(ww['full']['cagr'])} / 回撤 {_fmt_pct(ww['full']['max_drawdown'])}</div>
      <div class="kpi-sub">OOS: {_fmt_pct(ww['oos']['cagr'])} (回撤 {_fmt_pct(ww['oos']['max_drawdown'])}) | 夏普 {ww['full']['sharpe']:.2f} | 卡玛 {ww['full']['calmar']:.2f}<br/>35%延迟OOS P50: {_fmt_pct(ww['delay_35']['oos_cagr_p50'])} | 操频(展示): {_fmt_op(ww['full'])}</div>
      <div class="kpi-hold"><b>最新持仓 ({ww['latest_date']}):</b> {html.escape(_ascii_dash(ww['latest_holding']))}</div>
    </div>
    <div class="kpi-card green">
      <div class="kpi-tag">中证红利全收益冠军 · 8项门禁胜 S0</div>
      <div class="kpi-name">S15 高持仓ML与拥挤度双核+PE护盾</div>
      <div class="kpi-main">12.5年 {_fmt_pct(s15_f['cagr'])} / 回撤 {_fmt_pct(s15_f['max_drawdown'])}</div>
      <div class="kpi-sub">OOS: {_fmt_pct(s15_o['cagr'])} (回撤 {_fmt_pct(s15_o['max_drawdown'])}) | 夏普 {s15_f['sharpe']:.2f} | 卡玛 {s15_f['calmar']:.2f}<br/>vs V6相关性: {s15_corr:.3f} | 操频(展示): {_fmt_op(s15_f)}</div>
      <div class="kpi-hold"><b>最新持仓 ({s15_last_date}):</b> {html.escape(s15_holding_txt)}</div>
    </div>
  </div>

  <div class="sec-title">一、三大冠军策略与基准核心绩效总览</div>
  <table>
    <thead>
      <tr>
        <th style="width:14%">策略</th>
        <th>回测区间</th>
        <th>硬门禁</th>
        <th>全期年化</th>
        <th>全期回撤</th>
        <th>夏普</th>
        <th>卡玛</th>
        <th>OOS年化</th>
        <th>OOS回撤</th>
        <th>35%延迟OOS</th>
        <th>次日开盘OOS</th>
        <th>回撤修复(展示)</th>
        <th>平均操频(展示)</th>
      </tr>
    </thead>
    <tbody>
      {comp_html}
    </tbody>
  </table>

  <div class="sec-title">二、多资产牛熊五阶段表现对比 (区间累计收益 / 最大回撤)</div>
  <table>
    <thead>
      <tr>
        <th style="width:16%">市场阶段</th>
        <th>日频冠军 (M1)</th>
        <th>周频冠军 (M4)</th>
        <th>V6_511360 (上版参考)</th>
        <th>静态纳指 (IXIC)</th>
        <th>纳指ETF (513100, 含溢价)</th>
      </tr>
    </thead>
    <tbody>
      {reg_html}
    </tbody>
  </table>

  <div class="note-box">
    <b>方法论与防过拟合说明:</b> (1) 全天候双频 (M1-M5) 严格在 <b>2017-06-01 至 2024-06-30</b> 内执行 3-Block 时序交叉验证 (B1: 2017-19, B2: 2020-22, B3: 2023-24H1) + 邻域高原平滑, <b>零 OOS 窥视</b>;
    (2) 所有策略在 2024-10-08 截断因果验证中 <b>max_abs_diff = 0.00e+00</b>, 严禁任何未来函数;
    (3) 防御底座统一采用短融ETF(511360), 上市门禁严格设定为 <b>2020-09-25</b>, 此前只允许持现金;
    (4) 周频决策采用严格因果规则 (周五或距上次决策满5个交易日), 并使用伯努利 35% 随机延迟次日开盘蒙特卡洛 (30条路径) 检验实盘晚看信号的稳健性;
    (5) <b>最大回撤修复天数</b>与<b>平均操作间隔</b>仅作展示参考, 不参与任何评分或寻优。
  </div>

  {_page_footer(1, 5)}
</div>

<!-- PAGE 2: DAILY CHAMPION M1 -->
<div class="page">
  {_page_header("日频冠军: " + dw["name"], "回测 2017-06 至 2026-12 | 因果零未来函数")}
  <div class="metric-strip">
    <div class="ms-item"><div class="lbl">全期年化</div><div class="val">{_fmt_pct(dw['full']['cagr'])}</div></div>
    <div class="ms-item"><div class="lbl">全期回撤</div><div class="val neg">{_fmt_pct(dw['full']['max_drawdown'])}</div></div>
    <div class="ms-item"><div class="lbl">夏普 / 卡玛</div><div class="val">{dw['full']['sharpe']:.2f} / {dw['full']['calmar']:.2f}</div></div>
    <div class="ms-item"><div class="lbl">OOS 年化 / 回撤</div><div class="val">{_fmt_pct(dw['oos']['cagr'])} / {_fmt_pct(dw['oos']['max_drawdown'])}</div></div>
    <div class="ms-item"><div class="lbl">35%延迟全期 / OOS P50</div><div class="val">{d_fp50} / {_fmt_pct(dw['delay_35']['oos_cagr_p50'])}</div></div>
    <div class="ms-item"><div class="lbl">双倍滑点全期</div><div class="val">{d_s2}</div></div>
    <div class="ms-item"><div class="lbl">回撤修复 / 操频(展示)</div><div class="val">{_fmt_rec(dw['full'])} / {_fmt_op(dw['full'])}</div></div>
  </div>
  <div class="chart-frame">
    <img src="{img_daily}" alt="日频冠军 M1 净值与持仓泳道图" />
  </div>
  {_page_footer(2, 5, "说明: M1 结合 Slope*R2 + RSRS + 下行波动控仓 + 513100/513500 智能溢价替代 + 短融底座 (511360)")}
</div>

<!-- PAGE 3: WEEKLY CHAMPION M4 -->
<div class="page">
  {_page_header("周频冠军 (一周一次): " + ww["name"], "回测 2017-06 至 2026-12 | 因果零未来函数")}
  <div class="metric-strip">
    <div class="ms-item"><div class="lbl">全期年化</div><div class="val">{_fmt_pct(ww['full']['cagr'])}</div></div>
    <div class="ms-item"><div class="lbl">全期回撤</div><div class="val neg">{_fmt_pct(ww['full']['max_drawdown'])}</div></div>
    <div class="ms-item"><div class="lbl">夏普 / 卡玛</div><div class="val">{ww['full']['sharpe']:.2f} / {ww['full']['calmar']:.2f}</div></div>
    <div class="ms-item"><div class="lbl">OOS 年化 / 回撤</div><div class="val">{_fmt_pct(ww['oos']['cagr'])} / {_fmt_pct(ww['oos']['max_drawdown'])}</div></div>
    <div class="ms-item"><div class="lbl">35%延迟全期 / OOS P50</div><div class="val">{w_fp50} / {_fmt_pct(ww['delay_35']['oos_cagr_p50'])}</div></div>
    <div class="ms-item"><div class="lbl">双倍滑点全期</div><div class="val">{w_s2}</div></div>
    <div class="ms-item"><div class="lbl">回撤修复 / 操频(展示)</div><div class="val">{_fmt_rec(ww['full'])} / {_fmt_op(ww['full'])}</div></div>
  </div>
  <div class="chart-frame">
    <img src="{img_weekly}" alt="周频冠军 M4 净值与持仓泳道图" />
  </div>
  {_page_footer(3, 5, "说明: M4 采用 35% 自适应美股核心 (513100/513500/黄金/短融) + 65% M1 趋势卫星, 周频执行大幅降低滑点敏感度")}
</div>

<!-- PAGE 4: CSI DIVIDEND CHAMPION S15 -->
<div class="page">
  {_page_header("中证红利冠军: S15 高持仓ML与拥挤度双核+PE护盾", "12.5年长周期 2014-06 至 2026-12 | 标的 H00922 全收益")}
  <div class="metric-strip">
    <div class="ms-item"><div class="lbl">12.5年年化 (S0: 12.90%)</div><div class="val">{_fmt_pct(s15_f['cagr'])}</div></div>
    <div class="ms-item"><div class="lbl">12.5年回撤 (S0: -45.66%)</div><div class="val neg">{_fmt_pct(s15_f['max_drawdown'])}</div></div>
    <div class="ms-item"><div class="lbl">夏普 / 卡玛</div><div class="val">{s15_f['sharpe']:.2f} / {s15_f['calmar']:.2f}</div></div>
    <div class="ms-item"><div class="lbl">OOS 年化 / 回撤</div><div class="val">{_fmt_pct(s15_o['cagr'])} / {_fmt_pct(s15_o['max_drawdown'])}</div></div>
    <div class="ms-item"><div class="lbl">次日开盘 OOS 年化</div><div class="val">{_fmt_pct(s15_oo['cagr'])}</div></div>
    <div class="ms-item"><div class="lbl">vs V6 相关性</div><div class="val">{s15_corr:.3f}</div></div>
    <div class="ms-item"><div class="lbl">回撤修复 / 操频(展示)</div><div class="val">{_fmt_rec(s15_f)} / {_fmt_op(s15_f)}</div></div>
  </div>
  <div class="chart-frame">
    <img src="{img_div}" alt="中证红利冠军 S15 净值、仓位与信号图" />
  </div>
  {_page_footer(4, 5, "说明: S15 平均持有 H00922 约 80.4%, 现金约 19.6%; 最新持仓 (" + s15_last_date + "): " + s15_holding_txt)}
</div>

<!-- PAGE 5: ARENA + STRESS TEST + V6 OVERFITTING AUDIT -->
<div class="page">
  {_page_header("全天候双频竞技总览、延迟压力测试与 V6_511360 过拟合审计", "实盘部署与风险校准参考")}
  <div class="p5-chart">
    <img src="{img_arena}" alt="全天候双频四面板竞技图" />
  </div>
  <div class="two-col">
    <div class="info-card blue-top">
      <h3>一、延迟执行、滑点压力与实盘选择建议</h3>
      <ul>
        <li><b>35% 随机延迟次日开盘 (30条路径):</b> 周频 M4 全期 P50 <b>{w_fp50}</b> / OOS P50 <b>{_fmt_pct(ww['delay_35']['oos_cagr_p50'])}</b> (P10 {w_p10}), 基本无衰减; 日频 M1 全期 P50 <b>{d_fp50}</b> / OOS P50 <b>{_fmt_pct(dw['delay_35']['oos_cagr_p50'])}</b> (P10 {d_p10})。</li>
        <li><b>双倍滑点敏感性:</b> 日频 M1 全期由 {_fmt_pct(dw['full']['cagr'])} 降至 <b>{d_s2}</b> (平均 4.1天一操作); 周频 M4 由 {_fmt_pct(ww['full']['cagr'])} 降至 <b>{w_s2}</b> (平均 6.8天一操作), 交易摩擦明显更低。</li>
        <li><b>牛熊互补性:</b> 2018 熊市 M4 仅 -1.1%, 2022 股债双杀 M1 +4.4% / M4 +2.0%, 2019-21 牛市 M1 +100.5% / M4 +93.7% (大幅优于 V6 的 +56.3%)。</li>
        <li><b>实盘落地建议:</b> 若容易错过尾盘或不想盯盘, 优先使用<b>周频 M4</b> 作核心底座; 若希望降低与美股相关性并平滑回撤, 可搭配<b>中证红利 S15</b> (相关性约 0.38)。</li>
        <li><b>最新目标持仓 ({latest_date}):</b> 日频 M1 = <b>{html.escape(_ascii_dash(dw['latest_holding']))}</b>; 周频 M4 = <b>{html.escape(_ascii_dash(ww['latest_holding']))}</b>; 红利 S15 ({s15_last_date}) = <b>{html.escape(s15_holding_txt)}</b>。</li>
      </ul>
    </div>
    <div class="info-card amber-top">
      <h3>二、上版参考 V6_511360 过拟合审计核心结论</h3>
      <ul>
        <li><b>非未来函数造假:</b> 截断因果误差 0.0; 2024-09-24 暴涨前 5 个交易日 (09-13) 已提前满仓 512880; 去掉 OOS 最好 5 天仍年化 45.88%, 去掉最好 10 天仍 31.40%。</li>
        <li><b>参数网格与 CSCV PBO:</b> 32 组网格中 32/32 OOS 跑赢 IXIC, 28/32 全期跑赢 IXIC; 8段对称交叉切分 (70组) 算得 <b>CSCV PBO = 34.3%</b> (低于 50% 随机线)。</li>
        <li><b>红灯 1 (状态依赖):</b> 前 6 年 (Train 2017-22) 年化仅 <b>8.72%</b>、夏普 0.50、回撤 -25.04%, 收益高度集中于 2024-26 强轮动行情 (+94.1% / +43.8% / +57.2%)。</li>
        <li><b>红灯 2 (多重检验与排序弱相关):</b> 跨家族选冠军给 OOS 45% 权重; 32组网格内 Spearman(IS夏普, OOS夏普) 仅 <b>+0.026</b>, 当前参数 IS 排 20/32 却在 OOS 排 2/32。</li>
        <li><b>红灯 3 (集中度悬崖):</b> slope_w&gt;=25 时全期跌至 14.7%; top_k 由 1 改 2 时全期从 25.7% 降至 16.7%。<b>切勿把 OOS 68.39% 当常态预期</b>, 合理预期应下调至 15%-22%。</li>
      </ul>
    </div>
  </div>
  {_page_footer(5, 5, "免责声明: 本报告为历史回测与统计审计研究输出, 不构成任何实盘投资建议")}
</div>

</body>
</html>
"""
    return _ascii_dash(doc)


def main() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    html_text = build_html()
    HTML_PATH.write_text(html_text, encoding="utf-8")
    print(f"Wrote HTML: {HTML_PATH} ({HTML_PATH.stat().st_size} bytes)")

    browser = _find_browser()
    print(f"Printing PDF via: {browser}")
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
        print("STDOUT:", res.stdout)
        print("STDERR:", res.stderr)
        raise RuntimeError(f"PDF print failed (rc={res.returncode})")
    print(f"Generated PDF: {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
