"""Build crisp 4-page A4-portrait Chinese PDF manual explaining M1, M4, and S15 operating logic."""

from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = ROOT / "tmp" / "pdfs"
OUT_DIR = ROOT / "output" / "pdf"
OUT_PDF = OUT_DIR / "three_strategies_logic_manual.pdf"
HTML_PATH = TMP_DIR / "three_strategies_logic_manual.html"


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


def _page_header(kicker: str, title: str, right: str) -> str:
    return f"""
    <div class="p-head">
      <div class="p-head-left">
        <span class="p-kicker">{html.escape(_ascii_dash(kicker))}</span>
        <span class="p-title">{html.escape(_ascii_dash(title))}</span>
      </div>
      <div class="p-head-right">{html.escape(_ascii_dash(right))}</div>
    </div>"""


def _page_footer(page_num: int, total: int, note: str = "所有规则均通过 2024-10-08 截断因果校验 (max_abs_diff = 0.0) | ASCII 参数直读自配置文件") -> str:
    return f"""
    <div class="p-foot">
      <span>{html.escape(_ascii_dash(note))}</span>
      <span>第 {page_num} / {total} 页</span>
    </div>"""


def _svg_m1_flow() -> str:
    """Crisp horizontal 5-step inline SVG flowchart for Daily Champion M1."""
    return """
    <svg viewBox="0 0 700 132" width="100%" style="display:block;margin:6px 0 8px 0;">
      <defs>
        <marker id="arr-red" markerWidth="8" markerHeight="8" refX="7" refY="3.5" orient="auto">
          <polygon points="0 0, 8 3.5, 0 7" fill="#dc2626"/>
        </marker>
      </defs>
      <!-- Step 1 -->
      <rect x="4" y="14" width="120" height="84" rx="7" fill="#fef2f2" stroke="#dc2626" stroke-width="1.3"/>
      <rect x="4" y="14" width="120" height="20" rx="6" fill="#dc2626"/>
      <text x="64" y="28" text-anchor="middle" fill="#ffffff" font-size="9.5" font-weight="700">1. 准入过滤</text>
      <text x="64" y="50" text-anchor="middle" fill="#0f172a" font-size="8.6">价格 &gt; MA40</text>
      <text x="64" y="63" text-anchor="middle" fill="#0f172a" font-size="8.6">Slope*R2 in (0, 6)</text>
      <text x="64" y="76" text-anchor="middle" fill="#0f172a" font-size="8.6">RSRS &gt; -0.35</text>
      <text x="64" y="89" text-anchor="middle" fill="#475569" font-size="7.8">日涨&lt;9.5% &amp; 溢价合规</text>

      <line x1="124" y1="56" x2="144" y2="56" stroke="#dc2626" stroke-width="1.5" marker-end="url(#arr-red)"/>

      <!-- Step 2 -->
      <rect x="147" y="14" width="120" height="84" rx="7" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3"/>
      <rect x="147" y="14" width="120" height="20" rx="6" fill="#ea580c"/>
      <text x="207" y="28" text-anchor="middle" fill="#ffffff" font-size="9.5" font-weight="700">2. 评分与保留</text>
      <text x="207" y="50" text-anchor="middle" fill="#0f172a" font-size="8.6">按 Slope*R2(20日)</text>
      <text x="207" y="63" text-anchor="middle" fill="#0f172a" font-size="8.6">降序选 Top 2</text>
      <text x="207" y="76" text-anchor="middle" fill="#0f172a" font-size="8.6">最少持有 3 天</text>
      <text x="207" y="89" text-anchor="middle" fill="#475569" font-size="7.8">换仓门槛 +15% +0.06</text>

      <line x1="267" y1="56" x2="287" y2="56" stroke="#dc2626" stroke-width="1.5" marker-end="url(#arr-red)"/>

      <!-- Step 3 -->
      <rect x="290" y="14" width="122" height="84" rx="7" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.3"/>
      <rect x="290" y="14" width="122" height="20" rx="6" fill="#7c3aed"/>
      <text x="351" y="28" text-anchor="middle" fill="#ffffff" font-size="9.5" font-weight="700">3. 智能溢价替代</text>
      <text x="351" y="50" text-anchor="middle" fill="#0f172a" font-size="8.6">若选中 513100 且过热:</text>
      <text x="351" y="63" text-anchor="middle" fill="#0f172a" font-size="8.4">溢价差&gt;=3% 或 &gt;14%</text>
      <text x="351" y="76" text-anchor="middle" fill="#0f172a" font-size="8.4">或 Z120&gt;1.8 &amp; 相对&gt;5%</text>
      <text x="351" y="89" text-anchor="middle" fill="#6d28d9" font-size="8.0" font-weight="700">-&gt; 切入 513500 替代</text>

      <line x1="412" y1="56" x2="432" y2="56" stroke="#dc2626" stroke-width="1.5" marker-end="url(#arr-red)"/>

      <!-- Step 4 -->
      <rect x="435" y="14" width="120" height="84" rx="7" fill="#eff6ff" stroke="#2563eb" stroke-width="1.3"/>
      <rect x="435" y="14" width="120" height="20" rx="6" fill="#2563eb"/>
      <text x="495" y="28" text-anchor="middle" fill="#ffffff" font-size="9.5" font-weight="700">4. 波动控仓分配</text>
      <text x="495" y="50" text-anchor="middle" fill="#0f172a" font-size="8.6">总仓 = 14% / 下行波动20</text>
      <text x="495" y="63" text-anchor="middle" fill="#0f172a" font-size="8.6">限幅 [50%, 100%]</text>
      <text x="495" y="76" text-anchor="middle" fill="#0f172a" font-size="8.6">2只不同标的按 60%/40%</text>
      <text x="495" y="89" text-anchor="middle" fill="#475569" font-size="7.8">同标的自动合并权重</text>

      <line x1="555" y1="56" x2="575" y2="56" stroke="#dc2626" stroke-width="1.5" marker-end="url(#arr-red)"/>

      <!-- Step 5 -->
      <rect x="578" y="14" width="118" height="84" rx="7" fill="#ecfeff" stroke="#0891b2" stroke-width="1.3"/>
      <rect x="578" y="14" width="118" height="20" rx="6" fill="#0891b2"/>
      <text x="637" y="28" text-anchor="middle" fill="#ffffff" font-size="9.5" font-weight="700">5. 底座停泊防抖</text>
      <text x="637" y="50" text-anchor="middle" fill="#0f172a" font-size="8.6">无合格标的: 95%短融</text>
      <text x="637" y="63" text-anchor="middle" fill="#0f172a" font-size="8.6">余仓&gt;5% 停泊 511360</text>
      <text x="637" y="76" text-anchor="middle" fill="#0f172a" font-size="8.6">2020-09-25前只持现金</text>
      <text x="637" y="89" text-anchor="middle" fill="#475569" font-size="7.8">同仓位变化&lt;12% 跳过</text>

      <!-- Bottom caption bar -->
      <rect x="4" y="108" width="692" height="19" rx="4" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="0.8"/>
      <text x="350" y="121" text-anchor="middle" fill="#334155" font-size="8.4">每日尾盘 (14:45-14:55) 执行一次判定 | 宽进严出: 已持有标的放宽至 价格&gt;MA40*0.985, Slope*R2&gt;-0.05, RSRS&gt;-0.80, 溢价+3%容忍</text>
    </svg>"""


def _svg_m4_architecture() -> str:
    """Crisp Core-Satellite inline SVG diagram for Weekly Champion M4."""
    return """
    <svg viewBox="0 0 700 202" width="100%" style="display:block;margin:4px 0 8px 0;">
      <defs>
        <marker id="arr-blue" markerWidth="8" markerHeight="8" refX="7" refY="3.5" orient="auto">
          <polygon points="0 0, 8 3.5, 0 7" fill="#0284c7"/>
        </marker>
      </defs>

      <!-- Top Weekly Gate -->
      <rect x="175" y="4" width="350" height="36" rx="7" fill="#0f172a"/>
      <text x="350" y="19" text-anchor="middle" fill="#38bdf8" font-size="9.5" font-weight="700">严格因果周频门控 (Weekly Decision Gate)</text>
      <text x="350" y="33" text-anchor="middle" fill="#e2e8f0" font-size="8.4">仅当 [本周五 OR 距上次决策满5个交易日] 才重算目标仓位 | 其余交易日原样持有</text>

      <!-- Split arrows -->
      <line x1="255" y1="40" x2="175" y2="62" stroke="#0284c7" stroke-width="1.6" marker-end="url(#arr-blue)"/>
      <line x1="445" y1="40" x2="520" y2="62" stroke="#0284c7" stroke-width="1.6" marker-end="url(#arr-blue)"/>
      <text x="195" y="53" text-anchor="middle" fill="#0369a1" font-size="8.2" font-weight="700">35% 预算</text>
      <text x="505" y="53" text-anchor="middle" fill="#0369a1" font-size="8.2" font-weight="700">65% 预算</text>

      <!-- Left: Adaptive Core Waterfall -->
      <rect x="8" y="65" width="330" height="100" rx="7" fill="#f0f9ff" stroke="#0284c7" stroke-width="1.4"/>
      <rect x="8" y="65" width="330" height="20" rx="6" fill="#0284c7"/>
      <text x="173" y="79" text-anchor="middle" fill="#ffffff" font-size="9.5" font-weight="700">核心仓 (35%): 自适应美股风险核 (四级瀑布优先序)</text>

      <rect x="20" y="92" width="306" height="15" rx="3" fill="#ede9fe" stroke="#7c3aed" stroke-width="0.8"/>
      <text x="173" y="102.5" text-anchor="middle" fill="#4c1d95" font-size="7.9" font-weight="700">1st  纳指ETF 513100: 趋势向上 &amp; 溢价差&lt;3% &amp; 溢价&lt;=14%</text>

      <rect x="20" y="110" width="306" height="15" rx="3" fill="#dbeafe" stroke="#2563eb" stroke-width="0.8"/>
      <text x="173" y="120.5" text-anchor="middle" fill="#1e3a8a" font-size="7.9" font-weight="700">2nd  标普500ETF 513500: 趋势向上 &amp; 溢价&lt;=16% (平价替代)</text>

      <rect x="20" y="128" width="306" height="15" rx="3" fill="#fef3c7" stroke="#d97706" stroke-width="0.8"/>
      <text x="173" y="138.5" text-anchor="middle" fill="#92400e" font-size="7.9" font-weight="700">3rd  黄金ETF 518880: 价格&gt;MA30*0.985 &amp; Slope*R2&gt;0</text>

      <rect x="20" y="146" width="306" height="15" rx="3" fill="#cffafe" stroke="#0891b2" stroke-width="0.8"/>
      <text x="173" y="156.5" text-anchor="middle" fill="#155e75" font-size="7.9" font-weight="700">4th  短融ETF 511360 (上市且站稳MA20*0.998) 否则 CASH</text>

      <!-- Right: M1 Satellite -->
      <rect x="362" y="65" width="330" height="100" rx="7" fill="#fef2f2" stroke="#dc2626" stroke-width="1.4"/>
      <rect x="362" y="65" width="330" height="20" rx="6" fill="#dc2626"/>
      <text x="527" y="79" text-anchor="middle" fill="#ffffff" font-size="9.5" font-weight="700">卫星仓 (65%): M1 趋势轮动 + 下行波动控仓</text>

      <text x="374" y="102" fill="#0f172a" font-size="8.2">• 准入: 价格 &gt; MA30, Slope*R2(20日) in (0, 6), RSRS &gt; -0.35</text>
      <text x="374" y="117" fill="#0f172a" font-size="8.2">• 轮动: Top 2, 最少持有 1 周, 换仓门槛 +15% +0.06</text>
      <text x="374" y="132" fill="#0f172a" font-size="8.2">• 控仓: 缩放系数 = clip(18% / 下行波动20, 45%, 100%)</text>
      <text x="374" y="147" fill="#0f172a" font-size="8.2">• 分配: 两只不同标的 60%/40%, 同标的自动合并</text>
      <text x="374" y="160" fill="#6d28d9" font-size="8.0" font-weight="700">• 同样启用 513100 -&gt; 513500 智能溢价替代规则</text>

      <!-- Merge arrows -->
      <line x1="173" y1="165" x2="290" y2="177" stroke="#0284c7" stroke-width="1.5" marker-end="url(#arr-blue)"/>
      <line x1="527" y1="165" x2="410" y2="177" stroke="#0284c7" stroke-width="1.5" marker-end="url(#arr-blue)"/>

      <!-- Bottom Merge Bar -->
      <rect x="65" y="176" width="570" height="22" rx="5" fill="#ecfdf5" stroke="#059669" stroke-width="1.2"/>
      <text x="350" y="190" text-anchor="middle" fill="#065f46" font-size="8.5" font-weight="700">合并目标权重 -&gt; 剩余权重(&gt;5%)停泊短融ETF 511360 -&gt; 同持仓总变动&lt;12%跳过调仓 (平均 6.8 天操作一次)</text>
    </svg>"""


def _svg_s15_architecture() -> str:
    """Crisp Dual-Core + PE Mania Shield inline SVG diagram for CSI Dividend Champion S15."""
    return """
    <svg viewBox="0 0 700 184" width="100%" style="display:block;margin:4px 0 6px 0;">
      <defs>
        <marker id="arr-green" markerWidth="8" markerHeight="8" refX="7" refY="3.5" orient="auto">
          <polygon points="0 0, 8 3.5, 0 7" fill="#059669"/>
        </marker>
      </defs>

      <!-- Left Core: S9 Causal Ridge ML -->
      <rect x="8" y="6" width="330" height="90" rx="7" fill="#eff6ff" stroke="#2563eb" stroke-width="1.4"/>
      <rect x="8" y="6" width="330" height="20" rx="6" fill="#2563eb"/>
      <text x="173" y="20" text-anchor="middle" fill="#ffffff" font-size="9.5" font-weight="700">左核 (50%权重): S9 因果滚动岭回归 (ML)</text>
      <text x="20" y="42" fill="#0f172a" font-size="8.1">• 8因子: PE分位 / 股息率 / 拥挤度分位 / BIAS20 /</text>
      <text x="20" y="54" fill="#0f172a" font-size="8.1">  RSI14 / 波动率20 / 相对沪深300动量20 / 动量60</text>
      <text x="20" y="68" fill="#0f172a" font-size="8.1">• 训练: 每 21 天重训, 回看 900 天, 严格 21 天净化间隔</text>
      <text x="20" y="81" fill="#1e3a8a" font-size="8.0" font-weight="700">• 映射: clip(0.75 + pred*15, 0, 1) -&gt; 0% / 35% / 75% / 100%</text>
      <text x="20" y="92" fill="#475569" font-size="7.5">正则强度 alpha = 15.0 (抑制极端外推)</text>

      <!-- Right Core: S2 Crowding State Machine -->
      <rect x="362" y="6" width="330" height="90" rx="7" fill="#fff7ed" stroke="#ea580c" stroke-width="1.4"/>
      <rect x="362" y="6" width="330" height="20" rx="6" fill="#ea580c"/>
      <text x="527" y="20" text-anchor="middle" fill="#ffffff" font-size="9.5" font-weight="700">右核 (50%权重): S2 成交额占比拥挤度状态机</text>
      <text x="374" y="42" fill="#b91c1c" font-size="8.1" font-weight="700">• 过热 CROWDED -&gt; 0% (空仓躲踩踏)</text>
      <text x="374" y="54" fill="#0f172a" font-size="7.9">  触发: 拥挤度分位&gt;=82% 且 (20日涨&gt;1.5% 或 BIAS20&gt;2%)</text>
      <text x="374" y="68" fill="#15803d" font-size="8.1" font-weight="700">• 冷清 COLD -&gt; 100% (分位&lt;=30% 逆向满仓)</text>
      <text x="374" y="81" fill="#0f172a" font-size="8.1">• 常态 NORMAL -&gt; 85% (高持仓吃足分红复利)</text>
      <text x="374" y="92" fill="#475569" font-size="7.5">滞回保护: 退出需反向偏移 12% 且至少持续 5 天</text>

      <!-- Arrows to Blend -->
      <line x1="173" y1="96" x2="290" y2="112" stroke="#059669" stroke-width="1.5" marker-end="url(#arr-green)"/>
      <line x1="527" y1="96" x2="410" y2="112" stroke="#059669" stroke-width="1.5" marker-end="url(#arr-green)"/>

      <!-- Quantization Box -->
      <rect x="130" y="112" width="440" height="28" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.3"/>
      <text x="350" y="129" text-anchor="middle" fill="#065f46" font-size="8.8" font-weight="700">双核融合五档量化: round((0.5 * S9 + 0.5 * S2) / 0.25) * 0.25  -&gt;  0% / 25% / 50% / 75% / 100%</text>

      <!-- Arrow to Hard Veto -->
      <line x1="350" y1="140" x2="350" y2="151" stroke="#dc2626" stroke-width="1.6"/>
      <polygon points="346,147 354,147 350,153" fill="#dc2626"/>

      <!-- PE Mania Shield -->
      <rect x="65" y="152" width="570" height="28" rx="6" fill="#fef2f2" stroke="#dc2626" stroke-width="1.4"/>
      <text x="350" y="169" text-anchor="middle" fill="#991b1b" font-size="8.8" font-weight="700">顶层硬否决护盾 (PE泡沫破灭盾): 若 PE-TTM &gt; 10.5 且 BIAS20 &lt; -1%  ===&gt;  强制 0% 现金空仓避险</text>
    </svg>"""


def build_html() -> str:
    best_aw = json.loads((ROOT / "configs" / "best_all_weather.json").read_text(encoding="utf-8"))
    cd = json.loads((ROOT / "reports" / "csi_dividend_results.json").read_text(encoding="utf-8"))

    dw = best_aw["daily_winner"]
    ww = best_aw["weekly_winner"]
    s15 = cd["strategies"]["s15"]
    s15_last_date = cd["dates"][-1]
    s15_h = float(cd["s_best_weights"]["H00922"][-1]) * 100.0
    s15_c = float(cd["s_best_weights"]["CASH"][-1]) * 100.0
    s15_hold = f"中证红利(H00922) {s15_h:.0f}% + 现金 {s15_c:.0f}%"
    s15_corr = cd["correlations_vs_v4"]["s_best_vs_v4"]

    latest_date = dw["latest_date"]
    gen_at = best_aw["generated_at"]

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>三大冠军策略操作逻辑手册</title>
<style>
  @page {{
    size: A4 portrait;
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
    width: 210mm;
    height: 297mm;
    padding: 11mm 12mm 11mm 12mm;
    position: relative;
    page-break-after: always;
    overflow: hidden;
    background: #ffffff;
  }}
  .page:last-child {{ page-break-after: auto; }}

  /* Header & Footer */
  .p-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1.6px solid #1e293b;
    padding-bottom: 4px;
    margin-bottom: 8px;
  }}
  .p-kicker {{
    display: inline-block;
    background: #0f172a;
    color: #ffffff;
    font-size: 7.4pt;
    font-weight: 700;
    padding: 1.5px 6px;
    border-radius: 3px;
    margin-right: 7px;
    vertical-align: middle;
  }}
  .p-title {{
    font-size: 13pt;
    font-weight: 700;
    color: #0f172a;
    vertical-align: middle;
  }}
  .p-head-right {{
    font-size: 7.8pt;
    color: #475569;
  }}
  .p-foot {{
    position: absolute;
    left: 12mm;
    right: 12mm;
    bottom: 6mm;
    display: flex;
    justify-content: space-between;
    font-size: 7.1pt;
    color: #64748b;
    border-top: 0.6px solid #cbd5e1;
    padding-top: 3px;
  }}

  /* Hero */
  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #ffffff;
    border-radius: 8px;
    padding: 11px 15px;
    margin-bottom: 8px;
  }}
  .hero h1 {{ font-size: 18pt; font-weight: 700; margin-bottom: 3px; letter-spacing: 0.4px; }}
  .hero .sub {{ font-size: 8.8pt; color: #cbd5e1; margin-bottom: 6px; }}
  .hero-pills {{ display: flex; gap: 7px; flex-wrap: wrap; }}
  .pill {{
    background: rgba(255,255,255,0.12);
    border: 0.7px solid rgba(255,255,255,0.28);
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 7.5pt;
    color: #f8fafc;
  }}

  /* Sections */
  .sec {{
    font-size: 9.6pt;
    font-weight: 700;
    color: #0f172a;
    border-left: 3.5px solid #1e3a5f;
    padding-left: 6px;
    margin: 7px 0 4px 0;
  }}
  .sec.red {{ border-left-color: #dc2626; }}
  .sec.blue {{ border-left-color: #0284c7; }}
  .sec.green {{ border-left-color: #059669; }}

  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.45pt;
    margin-bottom: 5px;
  }}
  th, td {{
    border: 0.6px solid #cbd5e1;
    padding: 3px 5px;
    text-align: left;
    vertical-align: top;
    line-height: 1.36;
  }}
  th {{
    background: #1e293b;
    color: #ffffff;
    font-weight: 700;
    font-size: 7.4pt;
    text-align: center;
  }}
  td.c {{ text-align: center; }}
  td.code {{ font-family: Consolas, "Courier New", monospace; font-size: 7.4pt; white-space: nowrap; }}
  tr.alt td {{ background: #f8fafc; }}
  tr.hi-red td {{ background: #fef2f2; }}
  tr.hi-blue td {{ background: #f0f9ff; }}
  tr.hi-green td {{ background: #ecfdf5; }}

  /* Cards & Grids */
  .grid-2 {{
    display: flex;
    gap: 8px;
    margin-bottom: 6px;
  }}
  .card {{
    flex: 1;
    border: 0.8px solid #cbd5e1;
    border-radius: 6px;
    padding: 6.5px 9px;
    background: #f8fafc;
    font-size: 7.55pt;
    line-height: 1.44;
  }}
  .card.red {{ border-top: 3px solid #dc2626; background: #fffafa; }}
  .card.blue {{ border-top: 3px solid #0284c7; background: #f8fcff; }}
  .card.green {{ border-top: 3px solid #059669; background: #f7fdfb; }}
  .card.purple {{ border-top: 3px solid #7c3aed; background: #faf8ff; }}
  .card.amber {{ border-top: 3px solid #d97706; background: #fffdf5; }}
  .card h3 {{ font-size: 8.8pt; font-weight: 700; color: #0f172a; margin-bottom: 3.5px; }}
  .card ul, .card ol {{ padding-left: 14px; }}
  .card li {{ margin-bottom: 2.5px; }}

  .callout {{
    background: #f1f5f9;
    border: 0.8px solid #cbd5e1;
    border-left: 3.5px solid #1e3a5f;
    border-radius: 5px;
    padding: 7px 10px;
    font-size: 7.8pt;
    line-height: 1.52;
    margin: 6px 0;
  }}
  .callout.purple {{ background: #f5f3ff; border-color: #ddd6fe; border-left-color: #7c3aed; }}
  .callout.blue {{ background: #f0f9ff; border-color: #bae6fd; border-left-color: #0284c7; }}
  .callout.green {{ background: #ecfdf5; border-color: #a7f3d0; border-left-color: #059669; }}
  .callout.amber {{ background: #fffbeb; border-color: #fde68a; border-left-color: #d97706; }}

  .step-list {{
    border: 0.8px solid #cbd5e1;
    border-radius: 6px;
    padding: 8px 11px;
    background: #ffffff;
    font-size: 7.9pt;
    line-height: 1.52;
    margin-bottom: 7px;
  }}
  .step-item {{
    padding: 4px 0;
    border-bottom: 0.5px dashed #cbd5e1;
  }}
  .step-item ul {{ padding-left: 16px; margin-top: 2px; }}
  .step-item li {{ margin-bottom: 1.5px; }}
  .step-item:last-child {{ border-bottom: none; padding-bottom: 0; }}
  .step-badge {{
    display: inline-block;
    background: #1e293b;
    color: #fff;
    font-size: 7.2pt;
    font-weight: 700;
    padding: 0.5px 5.5px;
    border-radius: 3px;
    margin-right: 5px;
  }}
  .step-badge.red {{ background: #dc2626; }}
  .step-badge.blue {{ background: #0284c7; }}
  .step-badge.green {{ background: #059669; }}

  .mono {{ font-family: Consolas, "Courier New", monospace; font-size: 7.5pt; background: #e2e8f0; padding: 0.5px 3.5px; border-radius: 2px; }}
  p.lead {{ font-size: 8.1pt; color: #334155; line-height: 1.5; margin-bottom: 6px; }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: OVERVIEW ==================== -->
<div class="page">
  <div class="hero">
    <h1>三大冠军策略操作逻辑手册</h1>
    <div class="sub">日频冠军 M1 | 周频冠军 M4 | 中证红利冠军 S15 - 决策规则、参数口径与实盘执行 SOP</div>
    <div class="hero-pills">
      <span class="pill">数据截止: {latest_date}</span>
      <span class="pill">手册生成: {gen_at}</span>
      <span class="pill">全部零未来函数校验 (0.0)</span>
      <span class="pill">安全底座: 短融ETF(511360)</span>
    </div>
  </div>

  <div class="sec">一、三套策略横向对比速览</div>
  <table>
    <thead>
      <tr>
        <th style="width:13%">维度</th>
        <th style="width:29%">日频冠军: M1-SlopeR2+智能溢价替代</th>
        <th style="width:29%">周频冠军: M4-自适应核卫(风控核+M1卫)</th>
        <th style="width:29%">中证红利冠军: S15</th>
      </tr>
    </thead>
    <tbody>
      <tr class="hi-red">
        <td><b>交易频率</b></td>
        <td>每日尾盘 14:45-14:55 判定</td>
        <td>仅每周五或距上次决策满5交易日</td>
        <td>每日尾盘判定 (高持仓低频切换)</td>
      </tr>
      <tr>
        <td><b>标的池</b></td>
        <td>10只进攻ETF + 短融底座 511360</td>
        <td>10只进攻ETF + 短融底座 511360</td>
        <td>中证红利全收益 H00922 + 现金</td>
      </tr>
      <tr class="alt">
        <td><b>核心思想</b></td>
        <td>高置信度动量轮动 + 溢价替代 + 下行波动控仓</td>
        <td>35%自适应美股核心 + 65%趋势轮动卫星</td>
        <td>50%因果ML + 50%拥挤度 + PE泡沫盾</td>
      </tr>
      <tr>
        <td><b>仓位分配</b></td>
        <td>Top 2 按 60%/40%, 目标下行波动 14% [50%-100%]</td>
        <td>35%核 + 65%卫星 (卫星下行波动 18% [45%-100%])</td>
        <td>五档量化: 0% / 25% / 50% / 75% / 100%</td>
      </tr>
      <tr class="alt">
        <td><b>空仓去向</b></td>
        <td>95% 短融ETF(511360) + 5% 现金</td>
        <td>核心退至黄金/短融; 余仓停泊 511360</td>
        <td>现金 (避免股债双杀或利率风险)</td>
      </tr>
      <tr>
        <td><b>全期年化/回撤</b></td>
        <td>18.99% / -19.10% (OOS 32.60%)</td>
        <td><b>19.25% / -16.04%</b> (OOS 30.51%)</td>
        <td>14.17% / -21.13% (12.5年 vs S0 12.90%)</td>
      </tr>
      <tr class="alt">
        <td><b>延迟与操频(展示)</b></td>
        <td>35%延迟OOS P50: 31.85% | 4.1天/次</td>
        <td>35%延迟OOS P50: <b>31.11%</b> | 6.8天/次</td>
        <td>次日开盘OOS: 11.96% | 6.3天/次</td>
      </tr>
      <tr class="hi-green">
        <td><b>最新持仓</b></td>
        <td>({latest_date}) <b>{html.escape(_ascii_dash(dw['latest_holding']))}</b></td>
        <td>({latest_date}) <b>{html.escape(_ascii_dash(ww['latest_holding']))}</b></td>
        <td>({s15_last_date}) <b>{html.escape(s15_hold)}</b></td>
      </tr>
    </tbody>
  </table>

  <div class="sec">二、策略可交易资产池 (10只进攻 + 1只安全底座 + 红利指数)</div>
  <table>
    <thead>
      <tr>
        <th style="width:12%">类别</th>
        <th style="width:12%">代码</th>
        <th style="width:18%">名称</th>
        <th style="width:18%">策略角色</th>
        <th style="width:40%">备注与风控属性</th>
      </tr>
    </thead>
    <tbody>
      <tr><td class="c" rowspan="4">A股宽基/成长</td><td class="code">sh510300</td><td>沪深300ETF</td><td>进攻轮动</td><td>大盘核心宽基, 同时作国家队量能监控代理</td></tr>
      <tr class="alt"><td class="code">sh510500</td><td>中证500ETF</td><td>进攻轮动</td><td>中盘成长宽基</td></tr>
      <tr><td class="code">sh512100</td><td>中证1000ETF</td><td>进攻轮动</td><td>小盘高弹性宽基</td></tr>
      <tr class="alt"><td class="code">sz159915</td><td>创业板ETF</td><td>进攻轮动</td><td>科技成长代表</td></tr>
      <tr><td class="c" rowspan="2">A股风格/行业</td><td class="code">sh510880</td><td>红利ETF</td><td>进攻轮动</td><td>A股高股息价值防御风格</td></tr>
      <tr class="alt"><td class="code">sh512880</td><td>证券ETF</td><td>进攻轮动</td><td>强贝塔牛市急先锋 (如 2024-09 政策脉冲)</td></tr>
      <tr><td class="c" rowspan="3">海外 / QDII</td><td class="code">sh513050</td><td>中概互联网ETF</td><td>进攻轮动</td><td>QDII 溢价风控受限</td></tr>
      <tr class="alt"><td class="code">sh513100</td><td>纳指ETF</td><td>进攻 + M4核心1顺位</td><td>长期高景气基准, 内置 513100 -&gt; 513500 智能溢价替代</td></tr>
      <tr><td class="code">sh513500</td><td>标普500ETF</td><td>进攻 + M4核心2顺位</td><td>美股低溢价替代标的, 平抑极端溢价回撤</td></tr>
      <tr class="alt"><td class="code">商品避险</td><td class="code">sh518880</td><td>黄金ETF</td><td>进攻 + M4核心3顺位</td><td>股债双杀或通胀周期避险资产</td></tr>
      <tr class="hi-blue"><td class="c">安全防御底座</td><td class="code">sh511360</td><td>短融ETF</td><td>防守停泊 (替代城投债)</td><td>上市门禁 &gt;= 2020-09-25, 此前严格持现金; 需站稳 MA20*0.998</td></tr>
      <tr class="hi-green"><td class="c">红利独立赛道</td><td class="code">H00922</td><td>中证红利全收益</td><td>S15 唯一标的</td><td>实盘可用 515180 等中证红利ETF跟踪; 相关性 vs M4 约 0.38</td></tr>
    </tbody>
  </table>

  <div class="sec">三、四大共用风控与因果纪律</div>
  <div class="grid-2">
    <div class="card blue">
      <h3>1. 严格零未来函数</h3>
      <ul>
        <li>所有均线、回归斜率、RSRS Z值、拥挤度分位、岭回归重训均只使用 <b>t日收盘及之前</b> 数据。</li>
        <li>S15 岭回归强制 <b>21个交易日净化间隔</b>, 杜绝标签前瞻泄漏。</li>
        <li>周频门控采用「周五 OR 距上次满5交易日」, 不窥视下一交易日日期。</li>
      </ul>
    </div>
    <div class="card amber">
      <h3>2. 溢价与流动性保护</h3>
      <ul>
        <li>纳指ETF长期存在结构性溢价, 一刀切低上限会错失主升浪; 改用 <b>513100 -&gt; 513500 智能溢价替代</b>。</li>
        <li>M1/M4 使用 <b>12%同仓位变动防抖阈值</b> + <b>最小持有期</b>, 过滤噪声交易摩擦。</li>
        <li>停泊短融ETF前检查 <span class="mono">close &gt;= MA20 * 0.998</span> 与上市日期门禁。</li>
      </ul>
    </div>
  </div>
  <div class="grid-2">
    <div class="card red">
      <h3>3. 延迟成交耐受度</h3>
      <ul>
        <li>模拟真实生活中「盘后才看到信号」场景, 采用 <b>35% 伯努利随机延迟至次日开盘成交</b> 压力测试。</li>
        <li>重点关注 P50 与 P10 分位是否依然跑赢静态持有纳指基准。</li>
      </ul>
    </div>
    <div class="card green">
      <h3>4. 指标分工原则</h3>
      <ul>
        <li>评分选优仅采用收益、回撤、夏普、卡玛与跨时间块稳健性 (3-Block CV + 邻域高原平滑)。</li>
        <li><b>最大回撤修复天数</b>与<b>平均操作间隔</b>仅作展示参考, 不参与任何优化打分。</li>
      </ul>
    </div>
  </div>

  {_page_footer(1, 4)}
</div>

<!-- ==================== PAGE 2: DAILY M1 ==================== -->
<div class="page">
  {_page_header("策略一 · 日频冠军", "M1-SlopeR2+智能溢价替代", "configs/best_all_weather.json -> daily_winner")}
  <p class="lead">
    <b>一句话概括:</b> 每天尾盘用「平滑动量 (Slope*R2) + 阻力支撑指标 (RSRS)」挑出趋势最稳的前 2 只ETF; 若纳指ETF(513100)溢价过热则自动替换为标普500ETF(513500); 用「下行半波动率」动态压降回撤, 闲置资金停泊短融ETF(511360)。
  </p>

  {_svg_m1_flow()}

  <div class="sec red">一、五步决策流程详解 (严格对照源码实现)</div>
  <div class="step-list">
    <div class="step-item">
      <span class="step-badge red">第1步</span><b>准入与留存过滤 (宽进严出):</b>
      <ul>
        <li><b>新买入准入:</b> 收盘价 &gt; <span class="mono">MA40</span>; <span class="mono">Slope*R2(20日)</span> 大于 0 且小于 6.0 (防竖直拉升追高); 右偏 RSRS &gt; <span class="mono">-0.35</span>; 当日涨幅 &lt; <span class="mono">9.5%</span> (避开涨停板); QDII 标的需满足溢价率合规。</li>
        <li><b>已持有留存放宽:</b> 收盘价 &gt; <span class="mono">MA40 * 0.985</span>; <span class="mono">Slope*R2 &gt; -0.05</span>; RSRS &gt; <span class="mono">-0.80</span>; 当日跌幅 &gt; <span class="mono">-9.5%</span>; QDII 溢价容忍度额外放宽 +3%。这样避免因正常回调频繁止损。</li>
      </ul>
    </div>
    <div class="step-item">
      <span class="step-badge red">第2步</span><b>排序、冷却期与换仓门槛:</b>
      所有合格标的按 <b>Slope*R2(20日)</b> 降序排列 (该指标 = 对数价格回归年化斜率 * 拟合优度 R2, 既奖励涨得快又奖励走得稳)。
      最多选 <b>Top 2</b> (<span class="mono">top_k=2</span>)。老持仓若仍满足留存条件, 且「持有不足 <b>3 天</b>」或「榜首得分未超过老持仓得分 * <b>1.15</b> + 0.06」, 则继续保留老持仓。
    </div>
    <div class="step-item">
      <span class="step-badge red">第3步</span><b>纳指长期溢价智能替代 (513100 -&gt; 513500):</b>
      若选中纳指ETF(513100), 同时满足以下<b>任一过热条件</b>:<br/>
      (a) <span class="mono">溢价(513100) - 溢价(513500) &gt;= 3%</span> (<span class="mono">spread_cap=0.03</span>);
      (b) <span class="mono">溢价(513100) &gt; 14%</span> (<span class="mono">abs_max_prem=0.14</span>);
      (c) 120日溢价 Z-score &gt; <span class="mono">1.8</span> 且相对60日中位高出 &gt; <span class="mono">5%</span>。<br/>
      此时检查标普500ETF(513500)是否健康 (站稳 MA40*0.985, 斜率&gt;-0.10) 且明显更便宜 (至少低0.5%且溢价&lt;=17%): 若满足, 自动将 513100 槽位替换为 513500。
    </div>
    <div class="step-item">
      <span class="step-badge red">第4步</span><b>下行半波动控仓与集中度分配:</b>
      只统计过去 20 日负收益的标准差并年化 (<span class="mono">dvol20</span>), 上涨波动不惩罚。
      总进攻仓位 = <span class="mono">clip(14% / avg(dvol20), 50%, 100%)</span>。
      若最终选出 2 只不同标的, 按 <b>60% / 40%</b> 倾斜给得分更高者 (<span class="mono">conc_top1=True</span>); 若替代后 2 槽合并为同一只标的, 自动合并权重。
    </div>
    <div class="step-item">
      <span class="step-badge red">第5步</span><b>安全底座停泊与防抖动:</b>
      若无任何合格进攻标的: 短融ETF(511360)满足上市且站稳 <span class="mono">MA20*0.998</span> 时停泊 <b>95% 短融 + 5% 现金</b>; 否则 100% 现金。
      有进攻持仓且剩余仓位 &gt; 5% 时, 余仓全部停泊短融ETF。若持仓标的集合未变且权重变化总和 &lt; <b>12%</b>, 跳过当日调仓。
    </div>
  </div>

  <div class="sec red">二、锁定参数表 (configs/best_all_weather.json)</div>
  <table>
    <thead>
      <tr><th>参数名</th><th>锁定值</th><th>含义</th><th>参数名</th><th>锁定值</th><th>含义</th></tr>
    </thead>
    <tbody>
      <tr><td class="code">mom_window</td><td class="c"><b>20</b></td><td>Slope*R2 动量回归窗口 (日)</td><td class="code">ma_window</td><td class="c"><b>40</b></td><td>趋势过滤均线窗口 (日)</td></tr>
      <tr class="alt"><td class="code">target_vol</td><td class="c"><b>0.14</b></td><td>目标下行年化波动率 14%</td><td class="code">use_dvol</td><td class="c"><b>true</b></td><td>仅惩罚下跌波动率</td></tr>
      <tr><td class="code">top_k / conc_top1</td><td class="c"><b>2 / true</b></td><td>双槽 60% / 40% 权重倾斜</td><td class="code">min_hold</td><td class="c"><b>3</b></td><td>最小冷却持有天数</td></tr>
      <tr class="alt"><td class="code">switch_margin</td><td class="c"><b>0.15</b></td><td>换仓相对得分优势门槛 15%</td><td class="code">rsrs_buy / sell</td><td class="c"><b>-0.35 / -0.80</b></td><td>RSRS 买入/离场阈值</td></tr>
      <tr><td class="code">spread_cap</td><td class="c"><b>0.03</b></td><td>513100 vs 513500 溢价差上限 3%</td><td class="code">abs_max_prem</td><td class="c"><b>0.14</b></td><td>QDII 绝对溢价硬顶 14%</td></tr>
      <tr class="alt"><td class="code">rel_excess_cap</td><td class="c"><b>0.05</b></td><td>相对60日中位溢价容忍 +5%</td><td class="code">defensive_base</td><td class="c"><b>sh511360</b></td><td>短融ETF (&gt;=2020-09-25)</td></tr>
    </tbody>
  </table>

  <div class="callout purple">
    <b>为什么要单独设计「智能溢价替代」?</b> 历史数据显示 2020 年 513100 溢价中位数达 +6.88% (同期 513500 仅 +0.09%), 2026 年 513100 溢价中位数达 +9.12% (溢价差 P90 达 +8.42%)。传统硬上限会在纳指牛市中把人踢成空仓, 而 513100 -&gt; 513500 替代既保住了美股长期 Beta, 又显著降低了高溢价回杀的亏损风险。
  </div>

  <div class="grid-2">
    <div class="card green">
      <h3>核心优势</h3>
      <ul>
        <li>全期年化 <b>18.99%</b> / 回撤 <b>-19.10%</b>, OOS 年化 <b>32.60%</b>。</li>
        <li>2019-21 美股大牛市捕获 <b>+100.5%</b> (远优于 V6 的 +56.3%)。</li>
        <li>2022 全球股债双杀仍正收益 <b>+4.4%</b> (纳指跌 -33.0%)。</li>
      </ul>
    </div>
    <div class="card amber">
      <h3>使用注意事项</h3>
      <ul>
        <li>平均操作间隔 <b>4.1 天</b>, 在双倍滑点下全期年化由 18.99% 降至 15.35%。</li>
        <li>2018 熊市回撤相对略深 (-8.6% / -18.8%), 不适合频繁忽略尾盘信号。</li>
        <li><b>最新状态 ({latest_date}):</b> 进攻空仓 -&gt; <b>{html.escape(_ascii_dash(dw['latest_holding']))}</b>。</li>
      </ul>
    </div>
  </div>

  {_page_footer(2, 4, "日频冠军 M1 | 源码位置: etf_quant/all_weather.py -> generate_all_weather_strategy(family='m1', cadence='daily')")}
</div>

<!-- ==================== PAGE 3: WEEKLY M4 ==================== -->
<div class="page">
  {_page_header("策略二 · 周频冠军 (推荐稳健主力)", "M4-自适应核卫(风控核+M1卫)", "configs/best_all_weather.json -> weekly_winner")}
  <p class="lead">
    <b>一句话概括:</b> 每周只做一次决策 (严格因果周频门控), 把资金拆为 <b>35% 自适应美股风险核心</b> (按 纳指 -&gt; 标普 -&gt; 黄金 -&gt; 短融 瀑布递补) + <b>65% M1 趋势轮动卫星</b>。兼顾牛市不踏空、熊市低回撤、极低滑点敏感度与晚看信号耐受力。
  </p>

  {_svg_m4_architecture()}

  <div class="sec blue">一、三大核心机制详解</div>
  <div class="step-list">
    <div class="step-item">
      <span class="step-badge blue">机制A</span><b>严格因果周频门控 (为什么不怕漏看?):</b>
      系统仅在 <b>星期五</b> 或 <b>距离上次决策日已满 5 个交易日</b> 时重新计算权重; 周一至周四非决策日<b>直接保持上一日权重不动</b>。这使策略天然把平均操作间隔拉长到 <b>6.8 个交易日</b>, 不仅符合「一周操作一次」的作息, 而且在 35% 随机延迟次日开盘测试下全期 P50 为 <b>19.29%</b> (几乎零衰减)。
    </div>
    <div class="step-item">
      <span class="step-badge blue">机制B</span><b>35% 自适应风险核心 (四级瀑布择优):</b>
      与静态死拿纳指不同, 核心仓位在每次决策时按优先级依次检查:<br/>
      (1) <b>513100 纳指ETF</b>: 收盘 &gt; <span class="mono">MA30*0.985</span>、斜率 &gt; <span class="mono">-0.05</span>、与513500溢价差 &lt; <span class="mono">3%</span>、溢价 &lt;= <span class="mono">14%</span>;<br/>
      (2) <b>513500 标普500ETF</b>: 收盘 &gt; <span class="mono">MA30*0.985</span>、斜率 &gt; <span class="mono">-0.05</span>、溢价 &lt;= <span class="mono">16%</span> (低溢价平替);<br/>
      (3) <b>518880 黄金ETF</b>: 收盘 &gt; <span class="mono">MA30*0.985</span> 且斜率 &gt; <span class="mono">0</span> (美股转弱时自动切黄金);<br/>
      (4) <b>511360 短融ETF</b> (上市且站稳 MA20*0.998), 若连短融都不满足则持 <b>CASH</b>。
    </div>
    <div class="step-item">
      <span class="step-badge blue">机制C</span><b>65% M1 趋势卫星 + 统一短融底座:</b>
      卫星沿用 M1 同款动量过滤与 513100 -&gt; 513500 智能替代, 但针对周频将均线收紧为 <span class="mono">MA30</span>、最小冷却期设为 <b>1 周</b> (<span class="mono">min_hold=1</span>)、下行目标波动率放宽至 <b>18%</b> (缩放系数限制在 <span class="mono">[45%, 100%]</span>)。卫星未占满的预算与核心空仓资金合并后, 只要 &gt; 5% 就统一停泊短融ETF(511360)。
    </div>
  </div>

  <div class="sec blue">二、锁定参数表 (configs/best_all_weather.json)</div>
  <table>
    <thead>
      <tr><th>参数名</th><th>锁定值</th><th>含义</th><th>参数名</th><th>锁定值</th><th>含义</th></tr>
    </thead>
    <tbody>
      <tr><td class="code">core_w</td><td class="c"><b>0.35</b></td><td>自适应风险核心仓位占比 35%</td><td class="code">satellite_w</td><td class="c"><b>0.65</b></td><td>趋势轮动卫星仓位占比 65%</td></tr>
      <tr class="alt"><td class="code">mom_window</td><td class="c"><b>20</b></td><td>Slope*R2 动量回归窗口 (日)</td><td class="code">ma_window</td><td class="c"><b>30</b></td><td>核心与卫星均线窗口 (日)</td></tr>
      <tr><td class="code">target_vol</td><td class="c"><b>0.18</b></td><td>卫星目标下行波动率 18%</td><td class="code">sat_scale</td><td class="c"><b>[0.45, 1.0]</b></td><td>卫星下行波动缩放上下限</td></tr>
      <tr class="alt"><td class="code">top_k / conc_top1</td><td class="c"><b>2 / true</b></td><td>卫星双槽 60% / 40% 倾斜</td><td class="code">min_hold</td><td class="c"><b>1 (决策周)</b></td><td>最少持有 1 个周频决策周期</td></tr>
      <tr><td class="code">spread_cap</td><td class="c"><b>0.03</b></td><td>纳指 vs 标普溢价差阈值 3%</td><td class="code">abs_max_prem</td><td class="c"><b>0.14</b></td><td>QDII 绝对溢价硬顶 14%</td></tr>
      <tr class="alt"><td class="code">rsrs_buy / sell</td><td class="c"><b>-0.35 / -0.80</b></td><td>RSRS 买入/离场阈值</td><td class="code">switch_margin</td><td class="c"><b>0.15</b></td><td>卫星换仓相对优势门槛 15%</td></tr>
    </tbody>
  </table>

  <div class="callout blue">
    <b>实例拆解 - 为什么 2026-12-18 周频 M4 持有「标普500ETF(513500) 97% + 现金 3%」?</b><br/>
    1. <b>35% 核心仓:</b> 纳指ETF(513100)溢价相对标普过高 (溢价差 &gt;= 3% 或超过阈值), 核心瀑布自动降级到第 2 顺位 -> 分配 <b>35% 标普500ETF(513500)</b>。<br/>
    2. <b>65% 卫星仓:</b> 筛选出合格趋势标的并触发同款 513100 -&gt; 513500 智能溢价替代, 结合下行波动率缩放后分配约 <b>62.3% 标普500ETF(513500)</b>。<br/>
    3. <b>合并结果:</b> <span class="mono">35.0% + 62.3% = 97.3%</span> (余下约 2.7% &lt;= 5% 不触发短融购买, 直接留现金) -> 四舍五入展示为 <b>标普500ETF(513500) 97% + 现金 3%</b>。
  </div>

  <div class="sec blue">三、为什么周频 M4 是综合体验最均衡的主力方案?</div>
  <div class="grid-2">
    <div class="card blue">
      <h3>风控与抗震荡能力突出</h3>
      <ul>
        <li>全期最大回撤仅 <b>-16.04%</b> (不到纳指 -36.40% 的一半), 回撤修复(展示)仅 <b>70 天</b>。</li>
        <li>2018 熊市仅 <b>-1.1%</b>; 2022 双杀熊仍正收益 <b>+2.0%</b>; 2019-21 牛市 <b>+93.7%</b>。</li>
        <li>全期夏普 <b>1.14</b>、卡玛 <b>1.20</b>, 均位居全天候双频赛道首位。</li>
      </ul>
    </div>
    <div class="card green">
      <h3>最贴合低频实盘执行</h3>
      <ul>
        <li>35% 随机延迟次日开盘: 全期 P50 <b>19.29%</b> / OOS P50 <b>31.11%</b> (P10 29.22%)。</li>
        <li>双倍滑点下全期仍保持 <b>17.15%</b> (衰减仅 2.1%, 显著优于日频 M1)。</li>
        <li>历史美股总敞口均值约 45.4% (513100 31.6% + 513500 13.8%), 黄金 13.4%。</li>
      </ul>
    </div>
  </div>

  {_page_footer(3, 4, "周频冠军 M4 | 源码位置: etf_quant/all_weather.py -> generate_all_weather_strategy(family='m4', cadence='weekly')")}
</div>

<!-- ==================== PAGE 4: DIVIDEND S15 + SOP ==================== -->
<div class="page">
  {_page_header("策略三 · 中证红利冠军 & 实盘 SOP", "S15 高持仓ML与拥挤度双核+PE护盾", "configs/best_csi_dividend.json -> s15")}
  <p class="lead">
    <b>一句话概括:</b> 红利资产长期靠高股息复利赚钱, 传统趋势择时容易踏空。S15 采用「<b>80%+ 高持仓吃股息</b>」理念, 用 <b>50% 因果岭回归 + 50% 成交额拥挤度状态机</b> 只在情绪极端拥挤时避开踩踏、在冷清期满仓, 再叠加 <b>PE-TTM 绝对估值泡沫盾</b> 躲避大崩盘。
  </p>

  {_svg_s15_architecture()}

  <div class="sec green">一、三大模块运作细节与锁定参数</div>
  <table>
    <thead>
      <tr>
        <th style="width:21%">模块名称</th>
        <th style="width:27%">关键参数 (锁定值)</th>
        <th style="width:52%">精确规则与经济直觉</th>
      </tr>
    </thead>
    <tbody>
      <tr class="hi-blue">
        <td><b>左核 S9 (权重 50%)</b><br/>因果滚动岭回归 ML</td>
        <td class="code">alpha=15.0<br/>lookback=900<br/>scale_k=15.0<br/>base_pos=0.75</td>
        <td>每 21 个交易日用过去 900 天数据重训一次 (强制剔除最近 21 天防未来泄漏), 以 8 个因子预测未来 20 日全收益。预测值经 <span class="mono">clip(0.75 + pred*15, 0, 1)</span> 映射到 4 档: &gt;=0.88 -&gt; 100%, &gt;=0.55 -&gt; 75%, &gt;=0.25 -&gt; 35%, 其余 -&gt; 0%。</td>
      </tr>
      <tr class="alt">
        <td><b>右核 S2 (权重 50%)</b><br/>成交额拥挤度状态机</td>
        <td class="code">crowd_hi=0.82<br/>crowd_lo=0.30<br/>base_pos=0.85<br/>trim_pos=0.00</td>
        <td>跟踪中证红利成交额占全市场比例的历史分位。<b>过热 (0%)</b>: 分位&gt;=82% 且 (20日涨&gt;1.5% 或 BIAS20&gt;2%) 时触发; <b>冷清 (100%)</b>: 分位&lt;=30%; <b>常态 (85%)</b>。状态切换均带 12% 滞回与 5 天冷却期, 防反复横跳。</td>
      </tr>
      <tr class="hi-green">
        <td><b>双核融合与五档量化</b></td>
        <td class="code">ratio_ml=0.50<br/>step=0.25</td>
        <td>先算 <span class="mono">0.5 * S9 + 0.5 * S2</span>, 再四舍五入到最近的 0.25 倍数, 最终仓位只会落在 <b>0% / 25% / 50% / 75% / 100%</b> 五档之一, 大幅减少实盘琐碎调仓。</td>
      </tr>
      <tr class="hi-red">
        <td><b>顶层硬否决</b><br/>PE 绝对泡沫破灭盾</td>
        <td class="code">pe_cap=10.5<br/>bias20 &lt; -0.01</td>
        <td>仅当「绝对估值过高 (<b>PE-TTM &gt; 10.5</b>) <b>且</b> 趋势已破位 (<b>BIAS20 &lt; -1%</b>)」同时成立时强制清仓至 <b>0% 现金</b>。高估值上涨期不乱卖, 真正下跌破位才逃生 (精准避开 2015 年中崩盘)。</td>
      </tr>
    </tbody>
  </table>

  <div class="grid-2">
    <div class="card green">
      <h3>S15 实测表现 (12.5年 2014-06 ~ 2026-12)</h3>
      <ul>
        <li>年化 <b>14.17%</b> / 最大回撤 <b>-21.13%</b> (静态持有 S0: 12.90% / -45.66%, 回撤砍半以上)。</li>
        <li>夏普 <b>0.94</b> / 卡玛 <b>0.67</b> (S0: 0.70 / 0.28), 全期+OOS 8项硬门禁全部击败 S0。</li>
        <li>OOS 年化 <b>10.36%</b> (次日开盘 <b>11.96%</b>), 历史平均持仓 80.4%, 现金 19.6%。</li>
      </ul>
    </div>
    <div class="card amber">
      <h3>与多资产的天然互补</h3>
      <ul>
        <li>S15 与多资产组合日收益相关性仅约 <b>0.38</b> (美股科技 vs A股高股息)。</li>
        <li>在 A股价值/红利独立周期提供稳健底仓收益, 降低单押美股或强动量的波动焦虑。</li>
        <li><b>最新状态 ({s15_last_date}):</b> <b>{html.escape(s15_hold)}</b>。</li>
      </ul>
    </div>
  </div>

  <div class="sec">二、日常实盘 / 模拟盘执行 SOP (极简 3 分钟流程)</div>
  <div class="callout green">
    <ol style="padding-left:15px;">
      <li style="margin-bottom:3px;"><b>按频率查看信号:</b> 若采用<b>周频 M4</b>, 只需在<b>每周五 14:40</b> 看一次目标仓位 (周一至周四不用操作); 若叠加 <b>日频 M1</b> 或 <b>红利 S15</b>, 则在交易日 <b>14:40-14:50</b> 查看当天信号。</li>
      <li style="margin-bottom:3px;"><b>正常尾盘成交 (14:50-14:55):</b> 按目标仓位与当前持仓差额, 以接近卖一/买一限价单调整 (ETF 按 100 份整手取整; 余下的零头现金不必强求打满)。</li>
      <li style="margin-bottom:3px;"><b>错过尾盘 / 第二天才看到怎么办?</b> 直接在<b>次日 09:30 开盘集合竞价或开盘后 5 分钟内</b>执行目标权重, <b>不要盘中追涨加码</b>。回测已证实周频 M4 在 35% 晚看次日开盘下 P50 依然稳健。</li>
      <li style="margin-bottom:3px;"><b>场内 QDII 溢价核对:</b> 当 M1/M4 信号提示买入 513100 或 513500 时, 顺手在券商软件看一眼同指数 ETF (如 159941/513300/513110 等) 的实时溢价率, 优先挑流动性充足且溢价最低者。</li>
      <li><b>推荐低相关性组合架构:</b> 稳健型可参考 <b>周频 M4 (60%-70%) + 中证红利 S15 (30%-40%, 用 515180 跟踪)</b>; 若追求更高弹性并愿承受更大回撤, 再从上版参考 V6 中小比例配置。</li>
    </ol>
  </div>

  <div class="callout amber">
    <b>风险提示与预期校准:</b> 本文档所有回测数据基于历史行情与严格因果模型计算, 不构成投资建议。实盘预期应留足安全边际: <b>周频 M4</b> 长期合理参考区间为年化 12%-18%、最大回撤 -16%~-22%; <b>红利 S15</b> 参考年化 9%-13%、最大回撤 -18%~-25%。请先用模拟盘运行验证后再逐步过渡实盘。
  </div>

  {_page_footer(4, 4, "红利冠军 S15 | 源码位置: etf_quant/csi_dividend.py -> generate_csi_strategy('s15', ...) | 报告完成")}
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
