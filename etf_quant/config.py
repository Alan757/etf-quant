"""Configuration for expanded A-share ETF universe, splits, costs, and QDII risk caps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CACHE_DIR = BASE_DIR / "data" / "cache"
CONFIG_DIR = BASE_DIR / "configs"
REPORTS_DIR = BASE_DIR / "reports"
PAPER_DIR = BASE_DIR / "paper_trading"
DOCS_DIR = BASE_DIR / "docs"
BEST_STRATEGY_PATH = CONFIG_DIR / "best_strategy.json"
BACKTEST_RESULTS_PATH = REPORTS_DIR / "backtest_results.json"
BACKTEST_REPORT_PATH = REPORTS_DIR / "backtest_report.md"


@dataclass(frozen=True)
class ETFSpec:
    code: str                     # e.g. 'sh510300'
    symbol: str                   # e.g. '510300'
    name: str
    group: str                    # 'a_broad', 'a_growth', 'a_value', 'a_beta', 'hk_tech', 'qdii', 'gold', 'bond_defensive'
    offensive: bool = True
    national_team_proxy: bool = False
    check_premium: bool = False
    defensive_bond: bool = False


ETF_UNIVERSE: list[ETFSpec] = [
    # Offensive A-share + Global + Gold ETFs (all unit price <= 10.5 RMB, listed by 2017-01)
    ETFSpec("sh510300", "510300", "沪深300ETF", "a_broad", True, True, False, False),
    ETFSpec("sh510500", "510500", "中证500ETF", "a_broad", True, True, False, False),
    ETFSpec("sh512100", "512100", "中证1000ETF", "a_broad", True, True, False, False),
    ETFSpec("sz159915", "159915", "创业板ETF", "a_growth", True, False, False, False),
    ETFSpec("sh510880", "510880", "红利ETF", "a_value", True, False, False, False),
    ETFSpec("sh512880", "512880", "证券ETF", "a_beta", True, False, False, False),
    ETFSpec("sh513050", "513050", "中概互联网ETF", "hk_tech", True, False, True, False),
    ETFSpec("sh513100", "513100", "纳指ETF", "qdii", True, False, True, False),
    ETFSpec("sh513500", "513500", "标普500ETF", "qdii", True, False, True, False),
    ETFSpec("sh518880", "518880", "黄金ETF", "gold", True, False, False, False),
    # Defensive Bond / Liquidity Parking ETFs
    ETFSpec("sh511220", "511220", "城投债ETF", "bond_defensive", False, False, False, True),
    ETFSpec("sh511880", "511880", "银华日利ETF", "safe_cash", False, False, False, True),
    ETFSpec("sh511360", "511360", "短融ETF", "safe_short_bond", False, False, False, True),
    # Monitor-only Broad-Base ETF for National Team tracking
    ETFSpec("sh510050", "510050", "上证50ETF", "a_broad", False, True, False, False),
]

ETF_MAP: dict[str, ETFSpec] = {e.code: e for e in ETF_UNIVERSE}
OFFENSIVE_CODES: list[str] = [e.code for e in ETF_UNIVERSE if e.offensive]
A_SHARE_OFFENSIVE_CODES: list[str] = [
    e.code for e in ETF_UNIVERSE if e.offensive and e.group.startswith("a_")
]
NT_PROXY_CODES: list[str] = [e.code for e in ETF_UNIVERSE if e.national_team_proxy]
QDII_CODES: list[str] = [e.code for e in ETF_UNIVERSE if e.check_premium]
DEFENSIVE_BOND_CODE = "sh511220"
DEFENSIVE_CODES: list[str] = [e.code for e in ETF_UNIVERSE if e.defensive_bond]
SAFE_BASE_CODES: list[str] = ["sh511880", "sh511360"]
TRADABLE_CODES: list[str] = OFFENSIVE_CODES + DEFENSIVE_CODES
BENCHMARK_CODE = "sh510300"
CSI_DIV_ETF_CODE = "sh515180"  # 中证红利ETF (used by S15 paper trading; NOT added to TRADABLE_CODES)

# Peer US-equity ETFs for live liquidity-gated lowest-premium comparison
NASDAQ_PEER_CODES: list[str] = [
    "sh513100",  # 纳指ETF国泰 (标尺)
    "sz159941",  # 纳指ETF广发
    "sh513300",  # 纳斯达克ETF华夏
    "sz159632",  # 纳斯达克ETF华安
    "sh513110",  # 纳指ETF华泰柏瑞
    "sz159513",  # 纳指100ETF大成
]
SP500_PEER_CODES: list[str] = [
    "sh513500",  # 标普500ETF博时 (标尺)
    "sh513650",  # 标普500ETF南方
    "sz159655",  # 标普ETF华夏
]
US_PEER_MIN_TURNOVER_RMB = 1.0e8        # 严格流动性门禁：日成交额 >= 1.0 亿元才允许作为平替标的
US_PEER_ENTRY_MIN_SAVE_PCT = 0.50       # 新买入时至少便宜 >= 0.5% 才建议改买同类平替
US_PEER_NQ_SWITCH_MIN_SAVE_PCT = 2.00   # 已持有纳指时，同类便宜 >= 2.0% 才建议切换
US_PEER_SP_SWITCH_MIN_SAVE_PCT = 1.50   # 已持有标普时，同类便宜 >= 1.5% 才建议切换

# Historical split dates (strict train / validation / out-of-sample)
DATA_START_DATE = "2017-01-01"
TRAIN_START_DATE = "2017-06-01"
TRAIN_END_DATE = "2022-12-31"
VAL_START_DATE = "2023-01-01"
VAL_END_DATE = "2024-06-30"
OOS_START_DATE = "2024-07-01"

# Trading cost & QDII adaptive risk constraints
COMMISSION_RATE = 0.0001       # 万1佣金 (ETF免印花税)
MIN_COMMISSION_RMB = 0.1       # 低佣券商ETF实盘/模拟盘最低0.1元
BACKTEST_SLIPPAGE = 0.0005     # 单边万5滑点压力
QDII_ABS_MAX_PREMIUM = 0.12    # 12%硬顶：防止2020/2026极端情绪溢价接盘
QDII_REL_EXCESS_CAP = 0.04     # 相对自身60日中位溢价率最多高出+4%
QDII_PREM_PENALTY = 2.0        # 高溢价软惩罚系数
INITIAL_PAPER_CAPITAL = 100000.0
LOT_SIZE = 100


def ensure_dirs() -> None:
    """Create required project directories if missing."""
    for d in (DATA_CACHE_DIR, CONFIG_DIR, REPORTS_DIR, PAPER_DIR, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)
