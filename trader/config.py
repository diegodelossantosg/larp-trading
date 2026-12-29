"""Settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "docs" / "data"


def _load_dotenv() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class Config:
    anthropic_api_key: str
    claude_backend: str  # "subscription" (Claude Code + your Claude plan) or "api" (API credit)
    alpaca_api_key: str
    alpaca_secret_key: str
    paper: bool
    claude_model: str
    claude_effort: str
    idle_asset: str
    max_position_weight: float
    max_positions: int
    max_leveraged_weight: float
    max_daily_turnover: float
    rebalance_band: float
    min_order_usd: float
    max_drawdown_halt: float
    trading_enabled: bool
    max_web_searches: int
    capital_usd: float  # money the agent may use; 0 = the whole Alpaca account
    max_idle_weight: float  # most that may sit in the idle asset (SSO)
    stop_trail_pct: float  # sell a position that falls this far below its high since bought
    watch_min_score: int  # how many of the watcher's 6 buy signals must agree
    watch_buy_size: float  # share of capital per watcher buy
    watch_max_buys_per_day: int
    watch_require_claude: bool  # watcher buys only with Claude's approval
    min_hold_days: int  # the daily rebalance won't trim a watcher buy younger than this
    max_stock_weight: float = 0.10  # per big, well-known company
    max_small_stock_weight: float = 0.05  # per smaller, speculative company
    max_small_stocks_total: float = 0.10  # all smaller companies together
    max_stocks_total: float = 0.30  # all single-company stocks together
    earnings_blackout_days: int = 3  # no buying a stock this many trading days or fewer before its earnings
    idle_asset_bear: str = "SPY"  # idle money goes here instead while SPY is below its 200-day average
    stop_trail_pct_stock: float = 0.10  # fallback stop for a stock whose normal daily swing is unknown
    stop_atr_mult_stock: float = 4.0  # stock stop = this many of its normal daily swings (ATR)...
    stop_stock_min: float = 0.20  # ...but at least this (20% = a fixed wide stop; audit: tight stops cost return)
    stop_stock_max: float = 0.20  # ...and at most this
    news_min_hold_days: int = 10  # the daily rebalance won't trim a News Hunter buy younger than this
    news_trailing_stop: bool = False  # hour-by-hour replay 2016-2026: News Hunter buys did better with no stop (sold at 10 days)
    news_earnings_hold_days: int = 20  # ...or an earnings-beat buy younger than this (no new ones: switched off)
    daily_ideas: bool = False  # ask Claude for daily ideas (paper-only unless IDEAS_SHARE>0); off: the daily run only keeps the money in the idle asset, no Claude call
    ideas_share: float = 0.0  # most of the money Claude's daily ideas may really use; the rest of his ideas are tracked on paper


def load_config() -> Config:
    _load_dotenv()
    paper = _bool("ALPACA_PAPER", True)
    if not paper and os.environ.get("LIVE_TRADING_CONFIRMED", "no").lower() != "yes":
        raise SystemExit(
            "Refusing to trade real money: ALPACA_PAPER=false but LIVE_TRADING_CONFIRMED is not 'yes'."
        )
    missing = [k for k in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY") if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"Missing settings: {', '.join(missing)} (see .env.example)")
    backend = os.environ.get("CLAUDE_BACKEND", "").strip().lower()
    if not backend:
        backend = "api" if os.environ.get("ANTHROPIC_API_KEY") else "subscription"
    if backend not in ("api", "subscription"):
        raise SystemExit("CLAUDE_BACKEND must be 'api' or 'subscription'")
    default_model = "claude-opus-5-6"   # named in full: the "opus" alias means whatever the installed Claude Code knows
    return Config(
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
        claude_backend=backend,
        alpaca_api_key=os.environ.get("ALPACA_API_KEY", ""),
        alpaca_secret_key=os.environ.get("ALPACA_SECRET_KEY", ""),
        paper=paper,
        claude_model=os.environ.get("CLAUDE_MODEL") or default_model,
        claude_effort=os.environ.get("CLAUDE_EFFORT", "high"),
        idle_asset=os.environ.get("IDLE_ASSET", "SPY").upper(),  # plain S&P 500 (audit: the 2x fund is leverage, not skill)...
        idle_asset_bear=os.environ.get("IDLE_ASSET_BEAR", "SPY").upper(),  # ...plain S&P 500 while it is below
        max_position_weight=_float("MAX_POSITION_WEIGHT", 0.30),
        max_positions=int(_float("MAX_POSITIONS", 12)),
        max_leveraged_weight=_float("MAX_LEVERAGED_WEIGHT", 0.10),
        max_daily_turnover=_float("MAX_DAILY_TURNOVER", 0.50),
        rebalance_band=_float("REBALANCE_BAND", 0.02),
        min_order_usd=_float("MIN_ORDER_USD", 25),
        max_drawdown_halt=_float("MAX_DRAWDOWN_HALT", 0.25),
        trading_enabled=_bool("TRADING_ENABLED", True),
        max_web_searches=int(_float("MAX_WEB_SEARCHES", 10)),
        capital_usd=_float("CAPITAL_USD", 1000),
        max_idle_weight=_float("MAX_IDLE_WEIGHT", 1.0),  # the idle asset is SPY, so it may hold everything the ideas leave
        stop_trail_pct=_float("STOP_TRAIL_PCT", 0.20),
        watch_min_score=int(_float("WATCH_MIN_SCORE", 5)),
        watch_buy_size=_float("WATCH_BUY_SIZE", 0.08),
        watch_max_buys_per_day=int(_float("WATCH_MAX_BUYS_PER_DAY", 0)),  # 0: the Guard only protects (its buys lost to SPY in every test)
        watch_require_claude=_bool("WATCH_REQUIRE_CLAUDE", True),
        min_hold_days=int(_float("MIN_HOLD_DAYS", 3)),
        max_stock_weight=_float("MAX_STOCK_WEIGHT", 0.10),
        max_small_stock_weight=_float("MAX_SMALL_STOCK_WEIGHT", 0.05),
        max_small_stocks_total=_float("MAX_SMALL_STOCKS_TOTAL", 0.10),
        max_stocks_total=_float("MAX_STOCKS_TOTAL", 0.30),
        earnings_blackout_days=int(_float("EARNINGS_BLACKOUT_DAYS", 3)),
        stop_trail_pct_stock=_float("STOP_TRAIL_PCT_STOCK", 0.10),
        stop_atr_mult_stock=_float("STOP_ATR_MULT_STOCK", 4.0),
        stop_stock_min=_float("STOP_STOCK_MIN", 0.20),
        stop_stock_max=_float("STOP_STOCK_MAX", 0.20),
        news_min_hold_days=int(_float("NEWS_MIN_HOLD_DAYS", 10)),
        news_trailing_stop=os.environ.get("NEWS_TRAILING_STOP", "false").strip().lower() in ("1", "true", "yes", "on"),
        news_earnings_hold_days=int(_float("NEWS_EARNINGS_HOLD_DAYS", 20)),
        daily_ideas=_bool("DAILY_IDEAS", False),
        ideas_share=_float("IDEAS_SHARE", 0.0),
    )
