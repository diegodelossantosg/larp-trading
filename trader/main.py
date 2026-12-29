"""Entry point.

    python -m trader.main trade      # research with Claude, then rebalance (market hours)
    python -m trader.main snapshot   # after the close: record equity vs SPY for the dashboard
    python -m trader.main watch      # every 10 minutes: trailing stops and signal-based buys (no Claude)

Flags for trade: --dry-run (decide but place no orders), --force (run while the market is closed).
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import numpy as np
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from . import journal, name_check
from .brain import claude_available, decide, hunt_news, review_buys
from .broker import Broker
from .config import load_config
from .indicators import summarize
from .market import Market
from .risk import Order, apply_limits, drawdown, earnings_blackout, plan_orders
from .liquid import LIQUID_MIN_DOLLAR_VOLUME_M, LIQUID_STOCKS
from .universe import BIG_STOCKS, CORE_ETFS, LEVERAGED, NAMES
from . import health as market_health
from . import corp_actions, earnings_calendar, feeds, ledger, report_card, scorecard, watchdog
from . import watch as rules

log = logging.getLogger("trader")
ET = ZoneInfo("America/New_York")
MIN_DOLLAR_VOLUME_M = 5.0  # extra ETFs Claude proposes must trade at least $5M/day
MIN_SMALL_STOCK_DOLLAR_VOLUME_M = 20.0  # smaller companies: at least $20M/day...
MIN_SMALL_STOCK_PRICE = 5.0  # ...and no penny stocks


def _today() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d")


def _write_intraday(cfg, broker: Broker, market: Market) -> None:
    """Minute-by-minute value of the agent's money and SPY's price, last 5 sessions, for the chart."""
    import pandas as pd

    try:
        hist = broker.equity_history()
    except Exception as e:  # the chart is nice to have; never break the watcher for it
        log.warning("intraday history failed: %s", e)
        return
    state = journal.read("capital.json", None)
    if not hist or (cfg.capital_usd and state is None):
        return
    equity_now = None
    try:
        equity_now = broker.account()["equity"]
        hist = _repair_history(hist, equity_now)
    except Exception as e:
        log.warning("account check for the chart failed: %s", e)
    offset = cfg.capital_usd - state["baseline_equity"] if cfg.capital_usd else 0.0
    spy = market.minute_closes("SPY")
    if len(spy):
        spy.index = spy.index + pd.Timedelta(minutes=1)   # a minute bar's close is the price at the END of that minute
    ts = pd.to_datetime([t for t, _ in hist], unit="s", utc=True)
    spy_at = spy.reindex(spy.index.union(ts)).ffill().reindex(ts) if len(spy) else pd.Series(index=ts, dtype=float)
    points = [[t.isoformat(timespec="minutes"), round(e + offset, 2), None if pd.isna(p) else round(float(p), 2)]
              for t, (_, e), p in zip(ts, hist, spy_at.to_numpy())]
    if state is not None and not state.get("started_at"):
        # An older capital.json: the agent's money started when its first decision ran, not at the day's first minute.
        found = _started_at(state, journal.read("decisions.json", []))
        if found:
            state = {k: v for k, v in state.items() if k != "spy_start"} | {"started_at": found}
            journal.write("capital.json", state)
    started_at = (state or {}).get("started_at")
    if started_at:
        points = [p for p in points if p[0] >= started_at]      # nothing before the money was really invested
    if points:
        # The newest S&P price from the same source Alpaca values our money with (our own SPY holding), so the
        # header compares like with like: with only SPY held, the AI and the S&P 500 show the same value.
        try:
            spy_pos = broker.positions().get("SPY")
            if spy_pos and spy_pos.get("current_price"):
                points[-1][2] = round(float(spy_pos["current_price"]), 2)
                if equity_now:     # our money read at the same moment as that price
                    points[-1][1] = round(equity_now + offset, 2)
        except Exception as e:
            log.warning("SPY holding price for the chart failed: %s", e)
    days = sorted({p[0][:10] for p in points})[-5:]
    journal.write("intraday.json", {"points": [p for p in points if p[0][:10] in days]})
    if state is not None and state.get("spy_start_from") != "fill":
        # The S&P benchmark starts at the price the agent's own SPY buy really got, so both begin level.
        try:
            price = _spy_fill_price(broker.filled_orders(state.get("started", "")), started_at)
        except Exception as e:
            log.warning("could not read the SPY fill for the benchmark: %s", e)
            price = None
        if price:
            state = {**state, "spy_start": price, "spy_start_from": "fill"}
            journal.write("capital.json", state)
    if state is not None and "spy_start" not in state:
        # SPY's price when the capital started, so the chart can show what the same money in the S&P 500 is worth.
        first = next((p for p in points if p[0] >= (started_at or state.get("started", "")) and p[2] is not None), None)
        if first:
            journal.write("capital.json", {**state, "spy_start": first[2]})


def _spy_fill_price(fills: list[dict], started_at: str | None) -> float | None:
    """Price of the first SPY buy filled at or after the money started (None if there is none yet)."""
    import pandas as pd

    t0 = pd.Timestamp(started_at) if started_at else None
    for f in fills:
        if f["symbol"] == "SPY" and f["side"] == "buy" and (t0 is None or pd.Timestamp(f["time"]) >= t0 - pd.Timedelta(minutes=1)):
            return round(float(f["price"]), 4)
    return None


def _started_at(state: dict, decisions: list[dict]) -> str | None:
    """UTC minute of the first real daily decision on the day the capital started (None if there is none yet)."""
    for d in decisions:
        if d.get("date") == state.get("started") and not d.get("dry_run") and not d.get("source") and d.get("time"):
            try:
                t = datetime.strptime(f"{d['date']} {d['time']}", "%Y-%m-%d %H:%M").replace(tzinfo=ET)
            except ValueError:
                continue
            return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M+00:00")
    return None


def _repair_history(hist: list[tuple[int, float]], equity_now: float) -> list[tuple[int, float]]:
    """Line Alpaca's minute history up with the account's live equity.

    Alpaca's paper-account history has been seen reporting equity $100,000 too high from one day
    on (a step that never happened). When the latest history point is more than 1% off the live
    value, shift every point since the last such step (a >20% jump between two minutes) by the gap.
    """
    if not hist or not equity_now:
        return hist
    gap = equity_now - hist[-1][1]
    if abs(gap) <= 0.01 * equity_now:
        return hist
    start = 0
    for i in range(1, len(hist)):
        if abs(hist[i][1] - hist[i - 1][1]) > 0.2 * hist[i - 1][1]:
            start = i
    return hist[:start] + [(t, e + gap) for t, e in hist[start:]]


def _write_sales(cfg, broker: Broker, market: Market) -> None:
    """Refresh docs/data/sales.json (the dashboard's Sold page) when Alpaca has new fills."""
    try:
        since = (journal.read("capital.json", None) or {}).get("started") or _today()
        fills = broker.filled_orders(since)
        old = journal.read("sales.json", {}) or {}
        if old.get("fills_seen") == len(fills) and old.get("rows") is not None:
            return
        spy = None
        if any(f["side"] == "sell" for f in fills):
            import pandas as pd

            days = (pd.Timestamp.now() - pd.Timestamp(since)).days + 10
            bars = market.daily_bars(["SPY"], days=days).get("SPY")
            if bars is not None:
                idx = pd.DatetimeIndex(bars.index)
                idx = idx.tz_convert("America/New_York").tz_localize(None).normalize() if idx.tz else idx.normalize()
                spy = pd.Series(bars["close"].to_numpy(), index=idx)
        rows = ledger.sales(fills, journal.read("decisions.json", []), spy)
        journal.write("sales.json", {"updated": datetime.now(ET).isoformat(timespec="minutes"), "fills_seen": len(fills),
                                     "summary": ledger.summary(rows), "rows": rows})
    except Exception as e:  # the Sold page is nice to have; never break trading for it
        log.warning("sales ledger failed: %s", e)


def _recent_watch_buys(days: int, news_days: int | None = None) -> set[str]:
    """What the watcher bought within `days` trading days, and the News Hunter within `news_days`."""
    import pandas as pd

    def cutoff(n):
        return (pd.Timestamp(_today()) - pd.offsets.BDay(n)).strftime("%Y-%m-%d")

    news_days = news_days if news_days is not None else days
    out = set()
    for d in journal.read("decisions.json", []):
        if d.get("source") not in ("watch", "news") or d.get("dry_run"):
            continue
        for o in d.get("orders", []):
            if o["side"] != "buy" or o.get("status") in ("error", "skipped"):
                continue
            n = days if d["source"] == "watch" else o.get("hold_days", news_days)  # per-order hold days (older earnings-beat buys: 20)
            if d["date"] > cutoff(n):
                out.add(o["symbol"])
    return out


def _recent_news_buys(days: int) -> set[str]:
    """What the News Hunter bought within `days` trading days (still inside its holding period)."""
    import pandas as pd
    cutoff = (pd.Timestamp(_today()) - pd.offsets.BDay(days)).strftime("%Y-%m-%d")
    return {o["symbol"] for d in journal.read("decisions.json", []) if d.get("source") == "news" and not d.get("dry_run")
            and d["date"] > cutoff for o in d.get("orders", [])
            if o["side"] == "buy" and o.get("status") not in ("error", "skipped")}


def _performance(rows: list[dict]) -> dict:
    if len(rows) < 2:
        return {"days_tracked": len(rows)}
    first, last = rows[0], rows[-1]
    agent = last["equity"] / first["equity"] - 1
    spy = last["spy_close"] / first["spy_close"] - 1
    return {
        "since": first["date"],
        "days_tracked": len(rows),
        "agent_return_pct": round(agent * 100, 2),
        "spy_return_pct": round(spy * 100, 2),
        "excess_vs_spy_pct": round((agent - spy) * 100, 2),
    }


def _account(cfg, broker: Broker, positions: dict) -> dict:
    """The agent's own money: CAPITAL_USD plus everything it has gained or lost since it started.

    The Alpaca paper account may hold much more (e.g. $100,000); the agent only ever uses its
    capital. Since nothing else trades in the account, its profit equals the account's change
    in equity since the first run.
    """
    real = broker.account()
    if not cfg.capital_usd:
        return real
    state = journal.read("capital.json", None)
    if state is None or state.get("capital") != cfg.capital_usd:
        state = {"capital": cfg.capital_usd, "baseline_equity": real["equity"], "started": _today(),
                 "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M+00:00")}
        journal.write("capital.json", state)
    equity = cfg.capital_usd + (real["equity"] - state["baseline_equity"])
    invested = sum(p["market_value"] for p in positions.values())
    return {"equity": equity, "cash": equity - invested, "buying_power": equity - invested}


def ideas_to_real_money(proposed: dict[str, float], idle_asset: str, share: float) -> tuple[dict[str, float], str]:
    """Claude's ideas may use at most `share` of the money; the rest of what he proposed is tracked on paper.

    The 2016-2026 audit found ideas that are no better than chance lose to the S&P 500, so by default
    (share 0) his picks are only recorded and measured (report card), and the money sits in the idle
    asset (SPY) and in the News Hunter's buys. Raise IDEAS_SHARE once his paper picks have earned it.
    """
    ideas = {s: w for s, w in proposed.items() if s != idle_asset and w > 0}
    total = sum(ideas.values())
    if total <= share + 1e-9:
        return proposed, ""
    factor = share / total if total else 0.0
    out = {s: w for s, w in proposed.items() if s == idle_asset}
    out.update({s: round(w * factor, 4) for s, w in ideas.items()} if factor > 0 else {})
    if share <= 0:
        return out, "Claude's ideas are tracked on paper only (IDEAS_SHARE=0): no real money in them, the money stays in the idle asset."
    return out, f"Claude's ideas scaled to {share:.0%} of the money (IDEAS_SHARE); the rest is tracked on paper."


def idle_for(spy_closes: pd.Series, bull: str, bear: str) -> tuple[str, str]:
    """The 2x fund while SPY's last close is above its 200-day average, else the plain one.

    Lab test 2016-2026 (S&P 500, Nasdaq 100 and small caps alike): about the same return as always
    holding the 2x fund, with worst drops 12-15 points smaller (2x funds sink in long bear markets).
    """
    c = spy_closes.dropna()
    if len(c) < 200:
        return bull, "not enough SPY history: kept the usual idle asset"
    avg = float(c.iloc[-200:].mean())
    last = float(c.iloc[-1])
    if last >= avg:
        return bull, f"S&P 500 {last:.2f} is above its 200-day average {avg:.2f}: idle money in {bull}"
    return bear, f"S&P 500 {last:.2f} is below its 200-day average {avg:.2f}: idle money in {bear} (no 2x)"


def _with_todays_idle(cfg, market: Market):
    """Pick today's idle asset once a day (from closes before today) and remember it in idle.json."""
    today = _today()
    state = journal.read("idle.json", {})
    setting = f"{cfg.idle_asset}/{cfg.idle_asset_bear}"
    if state.get("setting") != setting:     # the choice was made under other settings (e.g. SSO): start again
        state = {}
    if state.get("date") != today:
        try:
            spy = market.daily_bars(["SPY"], days=420).get("SPY")
            closes = spy["close"]
            ny = closes.index.tz_convert("America/New_York") if closes.index.tz is not None else closes.index
            closes = closes[[d.strftime("%Y-%m-%d") < today for d in ny]]   # only finished days
            asset, why = idle_for(closes, cfg.idle_asset, cfg.idle_asset_bear)
        except Exception as e:   # no data: keep yesterday's choice (or the usual one)
            asset, why = state.get("asset", cfg.idle_asset), f"SPY prices unavailable ({e}); kept the previous choice"
        state = {"date": today, "asset": asset, "why": why, "setting": setting}
        journal.write("idle.json", state)
        log.info("idle asset: %s", why)
    return dataclasses.replace(cfg, idle_asset=state["asset"])


def snapshot(cfg, broker: Broker, market: Market) -> None:
    if not broker.is_trading_day(_today()):
        log.info("not a trading day; no snapshot")
        return
    positions = broker.positions()
    acct = _account(cfg, broker, positions)
    spy = market.daily_bars(["SPY"], days=10)["SPY"]
    rows = journal.upsert_equity({
        "date": _today(),
        "equity": round(acct["equity"], 2),
        "cash": round(acct["cash"], 2),
        "spy_close": round(float(spy["close"].iloc[-1]), 2),
    })
    _write_status(cfg, acct, positions, rows)
    _write_sales(cfg, broker, market)
    try:
        card = report_card.build(journal.read("decisions.json", []), cfg.idle_asset, market.daily_bars)
        card["updated"] = _today()
        journal.write("report_card.json", card)
    except Exception as e:  # the report card is useful, but never worth failing the snapshot over
        log.warning("report card failed: %s", e)
    log.info("snapshot: equity %.2f, %d days tracked", acct["equity"], len(rows))


def _write_status(cfg, acct: dict, positions: dict, rows: list[dict]) -> None:
    equity = acct["equity"] or 1
    journal.write("status.json", {
        "updated": datetime.now(ET).isoformat(timespec="minutes"),
        "mode": "paper" if cfg.paper else "LIVE",
        "capital": cfg.capital_usd,
        "spy_start": (journal.read("capital.json", None) or {}).get("spy_start"),
        "idle_asset": cfg.idle_asset,
        "model": cfg.claude_model,
        "equity": round(acct["equity"], 2),
        "cash": round(acct["cash"], 2),
        "performance": _performance(rows),
        "scorecard": scorecard.summary(journal.read("scorecard.json", [])),
        "health": journal.read("health.json", None),
        "positions": sorted(
            ({"symbol": s, **{k: round(v, 4) for k, v in p.items()},
              "name": NAMES.get(s, ""),
              "weight": round(p["market_value"] / equity, 4)} for s, p in positions.items()),
            key=lambda p: -p["market_value"],
        ),
    })


def trade(cfg, broker: Broker, market: Market, dry_run: bool, force: bool) -> int:
    if not force and not broker.market_open():
        log.info("market closed; nothing to do")
        return 0

    if not dry_run and journal.read("liquidate.json", {}).get("pending"):
        log.info("waiting for the one-time sale of old positions; the next start will trade")
        return 0
    if not force and not dry_run and watchdog.trade_done(journal.read("decisions.json", []), _today()):
        log.info("today's decision is already made; nothing to do (use --force to run it again)")
        return 0

    positions = broker.positions()
    acct = _account(cfg, broker, positions)
    equity = acct["equity"]
    history = journal.read("equity.json", [])
    record: dict = {"date": _today(), "time": datetime.now(ET).strftime("%H:%M"), "equity": equity,
                    "dry_run": dry_run, "orders": [], "notes": []}

    dd = drawdown([r["equity"] for r in history] + [equity])
    if dd >= cfg.max_drawdown_halt:
        record["error"] = f"HALTED: drawdown {dd:.1%} >= limit {cfg.max_drawdown_halt:.0%}. Review before resuming."
        journal.append_decision(record)
        log.error(record["error"])
        return 1

    universe = sorted(set(CORE_ETFS) | set(BIG_STOCKS) | set(positions) | {cfg.idle_asset})
    bars = market.daily_bars(universe)
    technicals = {s: {"name": NAMES.get(s, ""), **summarize(df)} for s, df in bars.items() if len(df) > 30}

    health = market_health.build({s: t for s, t in technicals.items() if s in CORE_ETFS}, bars)  # breadth: ETFs only
    journal.write("health.json", health)
    if cfg.daily_ideas:
        previous = [
            {k: d.get(k) for k in ("date", "market_view", "confidence", "trade_today")}
            | {"positions": [(p["symbol"], p["weight"]) for p in d.get("positions", [])]}
            for d in journal.read("decisions.json", [])[-5:] if "market_view" in d
        ]
        watcher = [
            {k: d.get(k) for k in ("date", "time", "notes")}
            | {"orders": [(o["side"], o["symbol"], o["notional"], o.get("status")) for o in d.get("orders", [])]}
            for d in journal.read("decisions.json", [])[-30:] if d.get("source") == "watch"
        ][-10:]
        briefing = {
            "date": _today(),
            "market_health": health,
            "account": {"equity": equity, "cash": acct["cash"]},
            "holdings": {s: {"weight": round(p["market_value"] / equity, 4),
                             "unrealized_pl_pct": round(p["unrealized_plpc"] * 100, 2)} for s, p in positions.items()},
            "risk_limits": {
                "idle_asset": cfg.idle_asset,
                "ideas_paper_only": cfg.ideas_share == 0,
                "ideas_share_of_real_money": cfg.ideas_share,
                "max_weight_in_idle_asset": cfg.max_idle_weight,
                "max_weight_per_etf": cfg.max_position_weight,
                "max_positions": cfg.max_positions,
                "max_total_leveraged_or_inverse": cfg.max_leveraged_weight,
                "max_daily_turnover": cfg.max_daily_turnover,
                "rebalance_band": cfg.rebalance_band,
                "max_weight_per_big_company_stock": cfg.max_stock_weight,
                "max_weight_per_smaller_company_stock": cfg.max_small_stock_weight,
                "max_total_in_smaller_companies": cfg.max_small_stocks_total,
                "max_total_in_single_stocks": cfg.max_stocks_total,
                "no_stock_buys_this_many_trading_days_before_earnings": cfg.earnings_blackout_days,
            },
            "performance_vs_spy": _performance(history),
            "previous_decisions": previous,
            "watcher_actions_recent": watcher,
            "your_track_record": journal.read("report_card.json", None),
            "corporate_actions_for_holdings": corp_actions.for_holdings(cfg, [s for s in positions if s.isalpha()], _today()),
            "protected_recent_watcher_buys": sorted(_recent_watch_buys(cfg.min_hold_days, cfg.news_min_hold_days) & set(positions)),
            "headlines": market.news(hours=36, limit=50),
            "holding_headlines": market.news(hours=72, symbols=list(positions), limit=20) if positions else [],
            "technicals": technicals,
        }

        decision = decide(cfg, briefing)
        record["ai_cost_usd"] = decision.usage.cost_usd()
        record["usage"] = vars(decision.usage)
        record["sources"] = decision.sources[:30]
        if decision.data is None:
            record["error"] = decision.error
            journal.append_decision(record)
            log.error("no decision: %s", decision.error)
            return 1
        data = decision.data
        record.update(data)
    else:
        # No daily Claude run: nothing to ask. The money stays in the idle asset (SPY) and the risk rules still apply.
        data = {"market_view": "Money kept in the S&P 500 index fund; the daily Claude ideas are switched off.",
                "key_drivers": [], "trade_today": True, "confidence": "low", "watchlist": [], "positions": []}
        record.update(data)
        record["no_claude"] = True

    if not data["trade_today"]:
        # Holding keeps Claude's picks as they are, but the risk rules still apply (for example
        # moving spare money into a newly chosen idle asset). Small drifts stay inside the band.
        record["notes"].append("Claude chose to hold its picks; only rule-based adjustments are made.")

    proposed = {p["symbol"].upper(): float(p["weight"]) for p in data["positions"]}
    proposed, paper_note = ideas_to_real_money(proposed, cfg.idle_asset, cfg.ideas_share)
    if paper_note:
        record["notes"].append(paper_note)
        record["ideas_paper_only"] = cfg.ideas_share == 0
    allowed = set(technicals)
    leveraged = set(LEVERAGED)
    stocks = {s: "big" for s in BIG_STOCKS}
    for s in set(positions) - set(CORE_ETFS) - set(BIG_STOCKS):  # holdings from outside our lists
        ok, lev, kind, _ = broker.vet(s)
        if lev:
            leveraged.add(s)
        if kind in ("big", "small"):
            stocks[s] = kind
    extra = [s for s in proposed if s not in technicals]
    if extra:
        extra_bars = market.daily_bars(extra)
        for s in extra:
            ok, lev, kind, why = broker.vet(s)
            df = extra_bars.get(s)
            if ok and df is not None and len(df) > 30:
                summary = summarize(df)
                small = kind == "small"
                min_vol = MIN_SMALL_STOCK_DOLLAR_VOLUME_M if small else MIN_DOLLAR_VOLUME_M
                if small and summary["price"] < MIN_SMALL_STOCK_PRICE:
                    why = f"price ${summary['price']} is too low (penny stock)"
                elif summary["avg_dollar_vol_m"] >= min_vol:
                    technicals[s] = {"name": "", **summary}
                    allowed.add(s)
                    if lev:
                        leveraged.add(s)
                    if kind in ("big", "small"):
                        stocks[s] = kind
                    continue
                else:
                    why = f"too illiquid (${summary['avg_dollar_vol_m']}M/day)"
            record["notes"].append(f"rejected {s}: {why or 'no price history'}")
    stocks = {s: k for s, k in stocks.items() if s in allowed}

    held_weights = {s: p["market_value"] / (equity or 1) for s, p in positions.items()}
    earnings = {p["symbol"].upper(): p.get("next_earnings", "") for p in data["positions"]}
    calendar = None
    if any(s in stocks and w > held_weights.get(s, 0.0) for s, w in proposed.items()):
        calendar = earnings_calendar.upcoming(_today(), cfg.earnings_blackout_days)
    proposed, notes = earnings_blackout(proposed, held_weights, set(stocks), earnings, _today(),
                                        cfg.earnings_blackout_days, calendar)
    record["notes"] += notes

    targets, notes = apply_limits(
        proposed, allowed=allowed, leveraged=leveraged, idle_asset=cfg.idle_asset,
        max_position_weight=cfg.max_position_weight, max_positions=cfg.max_positions,
        max_leveraged_weight=cfg.max_leveraged_weight, max_idle_weight=cfg.max_idle_weight,
        stocks=stocks, max_stock_weight=cfg.max_stock_weight, max_small_stock_weight=cfg.max_small_stock_weight,
        max_small_stocks_total=cfg.max_small_stocks_total, max_stocks_total=cfg.max_stocks_total,
    )
    record["notes"] += notes
    record["final_targets"] = targets

    current = {s: p["market_value"] for s, p in positions.items()}
    orders, notes = plan_orders(
        targets, current, equity, rebalance_band=cfg.rebalance_band,
        min_order_usd=cfg.min_order_usd, max_daily_turnover=cfg.max_daily_turnover,
        protected=_recent_watch_buys(cfg.min_hold_days, cfg.news_min_hold_days) & set(positions),
        sweep_to=cfg.idle_asset, sweep_cap=cfg.max_idle_weight,
    )
    record["notes"] += notes
    prices = {s: t["price"] for s, t in technicals.items()}

    if dry_run or not cfg.trading_enabled:
        record["orders"] = [{"symbol": o.symbol, "side": o.side, "notional": o.notional, "status": "not sent"}
                            for o in orders]
        record["notes"].append("dry run: no orders sent" if dry_run else "TRADING_ENABLED=false: no orders sent")
    else:
        record["orders"] = broker.execute(orders, prices, positions)
        scorecard.record(record["orders"], "claude", prices, prices.get("SPY"), _today(), cfg.idle_asset)

    journal.append_decision(record)
    positions = broker.positions()
    scorecard.update(prices, prices.get("SPY"), set(positions), _today())
    _write_status(cfg, _account(cfg, broker, positions), positions, history)
    for o in record["orders"]:
        log.info("%s %s $%.2f -> %s", o["side"], o["symbol"], o["notional"], o["status"])
    return 0


def watch(cfg, broker: Broker, market: Market, dry_run: bool, force: bool = False) -> int:
    """10-minute check: trailing stops and signal-based buys. Rules only, no Claude."""
    if not force and not broker.market_open():
        log.info("market closed; nothing to do")
        return 0
    if cfg.capital_usd and journal.read("capital.json", None) is None:
        log.info("waiting for the first daily run to set up the agent's capital")
        return 0
    positions = broker.positions()
    acct = _account(cfg, broker, positions)
    history = journal.read("equity.json", [])
    if drawdown([r["equity"] for r in history] + [acct["equity"]]) >= cfg.max_drawdown_halt:
        log.error("halted by drawdown limit; watcher does nothing")
        return 1

    today = _today()
    state = journal.read("watch.json", {"highs": {}, "breakouts": {}})
    quotes = market.quotes(sorted(set(CORE_ETFS) | set(positions)))
    # Splits announced for today (Alpaca's corporate actions): rescale the stored high once, so a
    # 4-for-1 split isn't sold as a 75% drop. update_highs also has a price-based guard as backup.
    splits = corp_actions.splits_today(corp_actions.for_holdings(cfg, list(positions), today), today)
    done = state.setdefault("splits_done", {})
    for sym, ratio in splits.items():
        if done.get(sym) != today and sym in state.get("highs", {}):
            state["highs"][sym] /= ratio
            done[sym] = today
            log.info("%s splits %.4g-for-1 today: high rescaled", sym, ratio)
    highs = rules.update_highs(state.get("highs", {}), positions, quotes, splits)
    stocks = set(BIG_STOCKS) | {s for s in set(positions) - set(CORE_ETFS) - set(BIG_STOCKS)
                                if broker.vet(s)[2] in ("big", "small")}

    # News Hunter buys keep no trailing stop while inside their holding period (the replay: stops cut rebounds)
    no_stop = set() if cfg.news_trailing_stop else _recent_news_buys(cfg.news_min_hold_days) & set(positions)
    if no_stop:
        log.info("no trailing stop for News Hunter buys %s (sold after %d days)", sorted(no_stop), cfg.news_min_hold_days)
    orders = rules.stop_orders({s: p for s, p in positions.items() if s not in no_stop}, highs, quotes,
                               cfg.idle_asset, cfg.stop_trail_pct,
                               stocks=stocks, stock_trail_pct=cfg.stop_trail_pct_stock,
                               stock_atr_mult=cfg.stop_atr_mult_stock, stock_min=cfg.stop_stock_min,
                               stock_max=cfg.stop_stock_max)
    stopped = {o.symbol for o in orders}
    candidates: list = []
    used = state.get("buys", state.get("breakouts", {})).get(today, 0)
    slots = cfg.watch_max_buys_per_day - used
    if slots > 0:
        equity = acct["equity"] or 1
        weights = {s: p["market_value"] / equity for s, p in positions.items() if s not in stopped}
        mood = (journal.read("health.json", {}) or {}).get("mood")
        min_score = min(6, cfg.watch_min_score + 1) if mood == "stressed" else cfg.watch_min_score
        candidates = rules.buy_candidates(quotes, weights, cfg.idle_asset, min_score,
                                          cfg.max_position_weight, cfg.watch_buy_size,
                                          max_stock_weight=cfg.max_stock_weight,
                                          max_stocks_total=cfg.max_stocks_total, stocks=stocks)
        orders += rules.buy_orders(
            candidates, equity=acct["equity"],
            cash=acct["cash"] + sum(o.notional for o in orders),
            idle_value=positions.get(cfg.idle_asset, {}).get("market_value", 0.0),
            idle_asset=cfg.idle_asset, held=set(positions) - stopped,
            max_positions=cfg.max_positions, size=cfg.watch_buy_size, slots=slots,
        )

    notes: list[str] = []
    if any(o.side == "buy" for o in orders):
        orders, review_notes = _review(cfg, orders, quotes, positions, acct, candidates)
        notes += review_notes

    new_buys = sum(1 for o in orders if o.side == "buy")
    state = {"highs": highs, "buys": {today: used + new_buys}, "last_check": datetime.now(ET).isoformat(timespec="minutes"),
             "splits_done": {s: d for s, d in done.items() if d == today}}
    if not orders:
        if highs != journal.read("watch.json", {}).get("highs") or done:
            journal.write("watch.json", state)
        scorecard.update({s: q.price for s, q in quotes.items()}, quotes["SPY"].price if "SPY" in quotes else None, set(positions), _today())
        _write_intraday(cfg, broker, market)
        _write_status(cfg, acct, positions, history)  # live value for the dashboard
        _write_sales(cfg, broker, market)
        log.info("watch: no action (%d quotes checked)", len(quotes))
        return 0

    prices = {s: q.price for s, q in quotes.items()}
    if dry_run or not cfg.trading_enabled:
        results = [{"symbol": o.symbol, "side": o.side, "notional": o.notional, "reason": o.reason,
                    "status": "not sent"} for o in orders]
    else:
        results = broker.execute(orders, prices, positions)
        scorecard.record(results, "watch", prices, prices.get("SPY"), today, cfg.idle_asset)
    for r in results:
        if r["side"] == "buy" and r["status"] not in ("error", "skipped", "not sent"):
            highs[r["symbol"]] = prices.get(r["symbol"], 0.0)
    journal.write("watch.json", state)
    journal.append_decision({
        "date": today, "time": datetime.now(ET).strftime("%H:%M"), "source": "watch", "dry_run": dry_run,
        "orders": results, "notes": notes + [f"{o.side} {o.symbol}: {o.reason}" for o in orders],
    })
    positions = broker.positions()
    scorecard.update(prices, prices.get("SPY"), set(positions), _today())
    _write_intraday(cfg, broker, market)
    _write_status(cfg, _account(cfg, broker, positions), positions, history)
    _write_sales(cfg, broker, market)
    for r in results:
        log.info("%s %s $%.2f -> %s (%s)", r["side"], r["symbol"], r["notional"], r["status"], r["reason"])
    return 0


def _review(cfg, orders, quotes, positions, acct, candidates):
    """Keep only the watcher buys Claude approves; drop the SPY sale that funded rejected ones.

    Protective sells (trailing stops) never wait for Claude.
    """
    buys = [o for o in orders if o.side == "buy"]
    if not claude_available(cfg):
        if not cfg.watch_require_claude:
            return orders, []
        kept = [o for o in orders if o.side == "sell" and o.reason.startswith("trailing stop")]
        return kept, [f"skipped {len(buys)} buy idea(s): Claude isn't available to approve them "
                      "(add the CLAUDE_CODE_OAUTH_TOKEN secret)"]
    equity = acct["equity"] or 1
    last = next((d for d in reversed(journal.read("decisions.json", [])) if d.get("market_view")), {})
    context = {
        "candidates": [{"symbol": s, "name": NAMES.get(s, ""), "signals": f"{sc}/6: " + "; ".join(r),
                        "price": quotes[s].price, "change_today_pct": round((quotes[s].price / quotes[s].prev_close - 1) * 100, 2)}
                       for s, sc, r in candidates if any(o.symbol == s for o in buys)],
        "holdings": {s: round(p["market_value"] / equity, 3) for s, p in positions.items()},
        "todays_market_view": last.get("market_view"),
        "spy_change_today_pct": round((quotes["SPY"].price / quotes["SPY"].prev_close - 1) * 100, 2) if "SPY" in quotes else None,
    }
    verdicts, error = review_buys(cfg, context)
    if verdicts is None:
        kept = [o for o in orders if o.side == "sell" and o.reason.startswith("trailing stop")]
        return kept, [f"skipped buys: {error}"]
    notes, approved = [], []
    for o in buys:
        ok, why = verdicts.get(o.symbol, (False, "no verdict"))
        notes.append(f"Claude {'approved' if ok else 'rejected'} {o.symbol}: {why}")
        if ok:
            approved.append(Order(o.symbol, o.side, o.notional, o.reason + " · Claude: " + why))
    stops = [o for o in orders if o.side == "sell" and o.reason.startswith("trailing stop")]
    funding = [o for o in orders if o.side == "sell" and not o.reason.startswith("trailing stop")]
    if funding and approved:
        share = sum(o.notional for o in approved) / sum(o.notional for o in buys)
        funding = [Order(f.symbol, "sell", round(f.notional * share, 2), f.reason) for f in funding]
    else:
        funding = []
    return stops + funding + approved, notes


NEWS_BUY_SIZE = 0.10  # share of the agent's money per News Hunter buy (audit: more size = more edge, if real)
NEWS_MIN_ATR_PCT = 3.0  # only stocks whose normal daily swing is at least this: the rebound is in the volatile ones (audit)
NEWS_MAX_BUYS_PER_DAY = 2
NEWS_MAX_VOLUME_RATIO = 2.0  # skip a drop on heavy volume (today's volume on pace for 2x the 20-day average or more): they lost in our tests
# share of a day's volume normally traded by this many minutes after the 9:30 open (rough U-shaped curve)
_VOLUME_CURVE = [(0, 0.0), (30, 0.15), (60, 0.25), (120, 0.38), (180, 0.50), (240, 0.62), (300, 0.75), (360, 0.88), (390, 1.0)]


def _heavy_volume(df) -> float | None:
    """Projected volume ratio of today's (still open) daily bar, or None if today's bar isn't there."""
    try:
        if len(df) < 22 or df.index[-1].date() != datetime.now(ET).date():
            return None
        now = datetime.now(ET)
        minutes = (now - now.replace(hour=9, minute=30, second=0, microsecond=0)).total_seconds() / 60
        return projected_volume_ratio(float(df["volume"].iloc[-1]), float(df["volume"].iloc[-21:-1].mean()), minutes)
    except Exception:
        return None


def projected_volume_ratio(volume_so_far: float, avg_daily_volume: float, minutes_since_open: float) -> float | None:
    """Today's volume projected to the full day, divided by the 20-day average (None when it can't be told)."""
    if not avg_daily_volume or avg_daily_volume <= 0 or volume_so_far is None:
        return None
    m = min(max(minutes_since_open, 0.0), 390.0)
    frac = np.interp(m, [a for a, _ in _VOLUME_CURVE], [b for _, b in _VOLUME_CURVE])
    if frac < 0.05:     # too early in the day to say anything
        return None
    return float(volume_so_far / frac / avg_daily_volume)


def news(cfg, broker: Broker, market: Market, dry_run: bool, force: bool = False) -> int:
    """Hourly News Hunter: Opus reads the latest headlines and may buy what it thinks isn't priced in."""
    if not force and not broker.market_open():
        log.info("market closed; nothing to do")
        return 0
    if cfg.capital_usd and journal.read("capital.json", None) is None:
        log.info("waiting for the first daily run to set up the agent's capital")
        return 0
    if not dry_run and journal.read("liquidate.json", {}).get("pending"):
        log.info("waiting for the one-time sale of old positions; News Hunter skips")
        return 0
    if not claude_available(cfg):
        log.info("News Hunter needs Claude; skipping")
        return 0
    positions = broker.positions()
    acct = _account(cfg, broker, positions)
    history = journal.read("equity.json", [])
    if drawdown([r["equity"] for r in history] + [acct["equity"]]) >= cfg.max_drawdown_halt:
        log.error("halted by drawdown limit; News Hunter does nothing")
        return 1
    today = _today()
    state = journal.read("news.json", {})
    used = state.get("buys", {}).get(today, 0)
    headlines = market.news(hours=2, limit=50)
    extra, sources = feeds.fetch_all(hours=2)
    log.info("news sources: Alpaca/Benzinga %d, %s", len(headlines), sources)
    headlines += extra
    # the news feed tags some headlines with the wrong company (e.g. "Tesco" as TSCO, Tractor Supply): keep a symbol
    # only on a headline that names the company or writes its ticker
    tagged = sorted({s for h in headlines for s in h.get("symbols", [])})
    lookup = getattr(broker, "asset", lambda _s: None)
    names = {s: getattr(lookup(s), "name", None) for s in tagged}
    headlines, wrong_tags = name_check.filter_headlines(headlines, names)
    if wrong_tags:
        log.info("dropped %d wrong company tags, e.g. %s", len(wrong_tags), wrong_tags[:3])
    held = sorted(s for s in positions if s.isalpha())
    # Also read everything about what we already own (even with no buys left today): splits,
    # mergers, lawsuits... and Alpaca's official list of corporate actions for those holdings.
    holdings_news = market.news(hours=48, symbols=held, limit=50) if held else []
    holdings_actions = corp_actions.for_holdings(cfg, held, today)
    if not headlines and not holdings_news and not holdings_actions:
        log.info("no fresh headlines")
        return 0

    equity = acct["equity"] or 1
    weights = {s: p["market_value"] / equity for s, p in positions.items()}
    mentioned = sorted({s for h in headlines for s in h["symbols"] if s.isalpha() and len(s) <= 5})[:40]
    watched = set(BIG_STOCKS) | LIQUID_STOCKS
    quotes = market.quotes(sorted(set(mentioned) | watched | {"SPY"}))
    spy_move = quotes["SPY"].price / quotes["SPY"].prev_close - 1 if "SPY" in quotes else 0.0
    vs_spy = {s: q.price / q.prev_close - 1 - spy_move for s, q in quotes.items() if s in watched}
    big_moves = sorted((s for s, m in vs_spy.items() if abs(m) >= 0.02), key=lambda s: vs_spy[s])[:15]
    last = next((d for d in reversed(journal.read("decisions.json", [])) if d.get("market_view")), {})
    context = {
        "now_new_york": datetime.now(ET).strftime("%Y-%m-%d %H:%M"),
        "headlines": headlines,
        "news_sources_status": {"Alpaca (Benzinga)": f"ok ({len(headlines) - len(extra)})", **sources},
        "prices_of_mentioned": {s: {"price": q.price, "change_today_pct": round((q.price / q.prev_close - 1) * 100, 2)}
                                for s, q in quotes.items() if s in mentioned},
        "spy_change_today_pct": round(spy_move * 100, 2),
        "big_company_moves_today": {s: {"name": BIG_STOCKS.get(s, ""), "vs_spy_today_pct": round(vs_spy[s] * 100, 2)}
                                    for s in big_moves},
        "holdings": {s: round(w, 3) for s, w in weights.items()},
        "news_about_our_holdings_48h": holdings_news,
        "corporate_actions_for_our_holdings": holdings_actions,
        "todays_market_view": last.get("market_view"),
        "buys_left_today": max(0, NEWS_MAX_BUYS_PER_DAY - used),
    }
    data, error = hunt_news(cfg, context)
    record = {"date": today, "time": datetime.now(ET).strftime("%H:%M"), "source": "news", "dry_run": dry_run,
              "model": cfg.claude_model,
              "orders": [], "notes": []}
    if data is None:
        log.error("News Hunter failed: %s", error)
        return 1
    record["plain_summary"] = data.get("summary", "")
    record["ideas"] = data.get("ideas", []) if used < NEWS_MAX_BUYS_PER_DAY else []
    record["holdings_alerts"] = data.get("holdings_alerts", [])
    record["notes"] += [f"⚠️ {a}" for a in record["holdings_alerts"]]

    size = NEWS_BUY_SIZE * equity
    stocks_total = sum(w for s, w in weights.items() if s in BIG_STOCKS or (s not in CORE_ETFS and broker.vet(s)[2] in ("big", "small")))
    small_total = sum(w for s, w in weights.items() if s not in CORE_ETFS and s not in BIG_STOCKS and broker.vet(s)[2] == "small")
    hold_days: dict[str, int] = {}
    buys: list[Order] = []
    calendar, calendar_checked = None, False   # fetched once, on the first stock idea
    for idea in data.get("ideas", [])[: NEWS_MAX_BUYS_PER_DAY - used]:
        sym = idea["symbol"].upper().strip()
        ok, lev, kind, why = broker.vet(sym)
        if ok and lev:
            ok, why = False, "leveraged or inverse fund"
        if ok:
            df = market.daily_bars([sym]).get(sym)
            t = summarize(df) if df is not None and len(df) > 30 else None
            if t is None:
                ok, why = False, "no price history"
            elif kind == "small" and t["price"] < MIN_SMALL_STOCK_PRICE:
                ok, why = False, f"price ${t['price']} is too low (penny stock)"
            elif t["avg_dollar_vol_m"] < (MIN_SMALL_STOCK_DOLLAR_VOLUME_M if kind == "small" else MIN_DOLLAR_VOLUME_M):
                ok, why = False, f"too illiquid (${t['avg_dollar_vol_m']}M/day)"
            elif kind != "etf" and (t.get("atr_pct") or 0) < NEWS_MIN_ATR_PCT:
                ok, why = False, (f"too calm (normal daily swing {t.get('atr_pct')}%, under {NEWS_MIN_ATR_PCT:g}%): "
                                  "the rebound after news drops was only in the more volatile stocks in our tests")
            elif kind != "etf" and sym not in BIG_STOCKS and t["avg_dollar_vol_m"] < LIQUID_MIN_DOLLAR_VOLUME_M:
                ok, why = False, (f"trades ${t['avg_dollar_vol_m']}M/day; drops on news only beat chance above "
                                  f"${LIQUID_MIN_DOLLAR_VOLUME_M:.0f}M/day in our test")
            elif kind != "etf" and (vr := _heavy_volume(df)) is not None and vr >= NEWS_MAX_VOLUME_RATIO:
                ok, why = False, (f"heavy volume today (on pace for {vr:.1f}x its normal): a sell-off with this much volume "
                                  "usually means serious news, and these lost in our tests")
        if ok and idea.get("idea_type") == "earnings_beat":   # tested: no edge outside today's big winners
            ok, why = False, "earnings-beat buys are switched off (no edge in our wider test)"
        next_er = idea.get("next_earnings", "")
        if ok and kind in ("big", "small") and not calendar_checked:
            calendar, calendar_checked = earnings_calendar.upcoming(today, cfg.earnings_blackout_days), True
            record["notes"].append("earnings dates checked on Nasdaq's calendar" if calendar is not None
                                   else "Nasdaq's earnings calendar was unavailable; used Claude's dates")
        if ok and kind in ("big", "small"):
            _, notes = earnings_blackout({sym: weights.get(sym, 0) + NEWS_BUY_SIZE}, weights, {sym},
                                         {sym: next_er}, today, cfg.earnings_blackout_days, calendar)
            if notes:
                ok, why = False, notes[0].replace(f"didn't add to {sym}: ", "")
        cap = {"big": cfg.max_stock_weight, "small": cfg.max_small_stock_weight}.get(kind, cfg.max_position_weight)
        room = cap - weights.get(sym, 0.0)
        if kind in ("big", "small"):
            room = min(room, cfg.max_stocks_total - stocks_total)
        if kind == "small":
            room = min(room, cfg.max_small_stocks_total - small_total)
        amount = min(size, room * equity)
        if ok and amount < cfg.min_order_usd:
            ok, why = False, "already at its size limit"
        if not ok:
            record["notes"].append(f"skipped {sym}: {why}")
            continue
        buys.append(Order(sym, "buy", round(amount, 2), idea["plain_reason"]))
        hold_days[sym] = cfg.news_min_hold_days
        if kind in ("big", "small"):
            stocks_total += amount / equity
        if kind == "small":
            small_total += amount / equity
    orders = rules.fund_buys(buys, equity=acct["equity"], cash=acct["cash"],
                             idle_value=positions.get(cfg.idle_asset, {}).get("market_value", 0.0),
                             idle_asset=cfg.idle_asset)
    if orders:
        prices = {s: q.price for s, q in quotes.items()}
        for o in orders:
            if o.symbol not in prices:
                q = market.quotes([o.symbol]).get(o.symbol)
                if q:
                    prices[o.symbol] = q.price
        if dry_run or not cfg.trading_enabled:
            record["orders"] = [{"symbol": o.symbol, "side": o.side, "notional": o.notional, "reason": o.reason,
                                 "status": "not sent"} for o in orders]
        else:
            record["orders"] = broker.execute(orders, prices, positions)
            scorecard.record(record["orders"], "news", prices, prices.get("SPY"), today, cfg.idle_asset)
        for o in record["orders"]:
            if o["side"] == "buy" and o["symbol"] in hold_days:
                o["hold_days"] = hold_days[o["symbol"]]
        n = sum(1 for o in record["orders"] if o["side"] == "buy" and o["status"] not in ("error", "skipped", "not sent"))
        journal.write("news.json", {"buys": {today: used + n}})
        positions = broker.positions()
        _write_status(cfg, _account(cfg, broker, positions), positions, history)
    journal.append_decision(record)
    log.info("News Hunter: %s", record["plain_summary"])
    for o in record["orders"]:
        log.info("%s %s $%.2f -> %s (%s)", o["side"], o["symbol"], o["notional"], o["status"], o.get("reason", ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="trader")
    parser.add_argument("command", choices=["trade", "snapshot", "watch", "news", "market-open"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config()
    broker, market = Broker(cfg), Market(cfg)
    log.info("mode: %s", "PAPER" if cfg.paper else "LIVE MONEY")
    if args.command in ("trade", "watch", "news", "snapshot"):
        cfg = _with_todays_idle(cfg, market)
    if args.command == "snapshot":
        snapshot(cfg, broker, market)
        return 0
    if args.command == "market-open":  # exit code 0 while the market is open, 1 when closed
        return 0 if broker.market_open() else 1
    if args.command == "watch":
        return watch(cfg, broker, market, args.dry_run, args.force)
    if args.command == "news":
        return news(cfg, broker, market, args.dry_run, args.force)
    return trade(cfg, broker, market, args.dry_run, args.force)


if __name__ == "__main__":
    sys.exit(main())
