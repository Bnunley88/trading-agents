import os
import json
import schedule
import time
import threading
import alpaca_trade_api as tradeapi
import yfinance as yf
from dotenv import load_dotenv
from datetime import datetime, timedelta, timezone
from collections import defaultdict
from http.server import HTTPServer, BaseHTTPRequestHandler
from research_agent import research_stocks, run_wide_scan_shadow, WIDE_SCAN_MODE
# analyst_agent import REMOVED (Nov 9 2026) — analyze_recommendation() called gpt-3.5-turbo,
# which OpenAI retired. The 404 crashed every morning session right before STEP 3, so no
# trades executed. Its output was never used in the buy decision anyway. analyst_agent.py
# stays in the repo in case the "weigh signals together" design gets built properly later.
from executor_agent import execute_trades
from monitor_agent import monitor_position
from exit_agent import exit_trade

load_dotenv()

api = tradeapi.REST(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_SECRET_KEY"),
    os.getenv("ALPACA_BASE_URL")
)

class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"OK")
    def log_message(self, format, *args):
        pass

def run_health_server():
    server = HTTPServer(("0.0.0.0", 8080), HealthHandler)
    server.serve_forever()

threading.Thread(target=run_health_server, daemon=True).start()
print("✅ Health server running on port 8080")

# ---- OPTIONS FLAG ----
# Set to False until live account with options Level 2 approval
# Import is conditional so a missing/broken options_agent won't crash the bot
ENABLE_OPTIONS = False

if ENABLE_OPTIONS:
    from options_agent import buy_call_option

# ---- SHORTS FLAG ----
# Set to False until you've decided how shorts interact with the existing equity logic
# (replace reduced TRENDING DOWN picks? run alongside them? only fire when equity sits
# out entirely?) and verified the live/paper account actually has shorting enabled —
# short_agent.verify_margin_account() will refuse safely either way, but this flag
# means the research call and Alpaca hit don't even happen until you're ready.
ENABLE_SHORTS = False

if ENABLE_SHORTS:
    from research_agent import research_shorts
    from short_agent import execute_shorts

# ---- STATE ----
todays_symbols          = []
high_water_marks        = {}   # peak price since entry (per symbol) — used for trailing stop
low_water_marks         = {}   # trough price since entry (per symbol) — used for MAE tracking
entry_times              = {}   # datetime of entry — used for grace period (reset daily, intraday-only)
entry_dates              = {}   # date of entry — used for time-limit exit (NOT reset daily, spans the hold)
trailing_stops            = {}   # calibrated base trailing stop % per symbol (from research_agent/backtest)
effective_trailing_stops  = {}   # conviction-adjusted trailing stop % actually in force per symbol
last_signal_confirmation  = {}   # last known True/False/None from get_signal_confirmation per symbol —
                                  # used so the stop only moves when this actually CHANGES, not every poll
profit_ceilings           = {}   # per-stock MFE-based profit ceiling % (from research_agent/backtest)
entry_context            = {}   # per-symbol snapshot taken at entry (NQ futures %, VIX, conviction, entry time).
                                 # Written into the MAE/MFE log on exit so we can later test whether stop-outs
                                 # cluster on weak-open days. Survives restarts via position_state_cache.json.
consecutive_loss_days    = 0
loss_streak_last_date    = ""   # date the streak was last updated; persisted so restarts can't reset or double-count it
daily_start_value        = 0.0
yesterdays_exits         = []
options_daily_cost       = 0.0

# ---- CONSTANTS ----
HARD_PROFIT_CEILING       = 3.0   # fallback used when a symbol has no calibrated profit_ceiling yet
STOP_LOSS_PCT             = 3.0   # widened from 2.0 — MAE research: 8/9 stopped trades would've recovered at 2%
TRAILING_STOP_PCT_DEFAULT = 2.0
GRACE_PERIOD_MINUTES      = 90
MAX_POSITIONS             = 5   # nudged up from 3 — days with 9+ candidates passing filters were
                                 # only using 2-3 slots; lets more of those get taken without
                                 # changing anything about how each individual trade is sized/exited
MIN_BUYING_POWER          = 1000.0
FILL_WAIT_TIMEOUT_SECONDS = 30    # how long the morning session waits for new buys to show up as positions
FILL_WAIT_POLL_SECONDS    = 2     # (was a flat 3s sleep — the fill often hadn't registered yet, which caused a
                                  # false "possible fill failure" warning and a premature sync removal)

# ---- DAILY LOSS LIMIT ----
DAILY_LOSS_LIMIT_PCT    = 2.0
COOLOFF_LOSS_DAYS       = 3
COOLOFF_RISK_MULTIPLIER = 0.5

# ---- TIME-BASED EXITS (new) ----
TIME_LIMIT_TRADING_DAYS   = 2     # exit if held this many trading days and still under threshold
TIME_LIMIT_PNL_THRESHOLD  = 0.5   # % P&L below which a stale position gets freed up
FRIDAY_CLOSE_PNL_THRESHOLD = 0.5  # % P&L below which a position gets closed before the weekend

# ---- NO FRIDAY BUYS (Dec 14 2026) ----
# Backtest of every Friday buy since Aug 7: 25 trades, 5 winners, -$863 actual. Holding them
# over the weekend instead was worse (Monday gaps through stops). Friday morning still runs
# exits and monitoring on open positions; it just opens nothing new.
# Railway variable NO_FRIDAY_BUYS=false turns this off without touching code.
NO_FRIDAY_BUYS = os.getenv("NO_FRIDAY_BUYS", "true").strip().lower() not in ("false", "0", "no", "off")

# ---- PROFIT LOCK (Dec 14 2026) ----
# Once a trade has been up PROFIT_LOCK_TRIGGER_PCT at its peak, it can no longer close
# below +PROFIT_LOCK_STOP_PCT. Backtested on all 121 paper trades since July (5-min bars):
# +4%/+2% added ~$400 (as-traded total ~$350), helped 9 trades, hurt 2. It never caps a
# winner — it only raises the floor. The broker-level stop is raised to the lock level too,
# so a fast drop between 5-min checks is still caught. All three settable from Railway.
def _env_float(name, default):
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default

PROFIT_LOCK_ENABLED     = os.getenv("PROFIT_LOCK_ENABLED", "true").strip().lower() not in ("false", "0", "no", "off")
PROFIT_LOCK_TRIGGER_PCT = _env_float("PROFIT_LOCK_TRIGGER_PCT", 4.0)
PROFIT_LOCK_STOP_PCT    = _env_float("PROFIT_LOCK_STOP_PCT", 2.0)


def raise_broker_stop_to(symbol, stop_price):
    """Moves the open broker stop for this symbol UP to stop_price (never down).
    Returns True if a stop is at or above stop_price afterwards."""
    stop_price = round(stop_price, 2)
    try:
        orders = api.list_orders(status="open", symbols=[symbol])
    except Exception as e:
        print(f"⚠️ PROFIT LOCK: could not list orders for {symbol} ({e})")
        return False
    stops = []
    for o in orders:
        for leg in [o] + list(getattr(o, "legs", None) or []):
            if (leg.side == "sell" and leg.type in ("stop", "stop_limit") and leg.stop_price
                    and leg.status not in ("filled", "canceled", "expired", "rejected")):
                stops.append(leg)
    if not stops:
        return False
    ok = True
    for leg in stops:
        if float(leg.stop_price) >= stop_price - 0.005:
            continue
        try:
            api.replace_order(leg.id, stop_price=str(stop_price))
            print(f"🔒 PROFIT LOCK: broker stop on {symbol} raised "
                  f"${float(leg.stop_price):.2f} -> ${stop_price:.2f}")
        except Exception as e:
            ok = False
            print(f"⚠️ PROFIT LOCK: could not raise broker stop on {symbol} ({e}) — "
                  f"the bot's own 5-min check still enforces the lock")
    return ok

# ---- VIX / VOLATILITY REGIME (new) ----
VIX_ELEVATED_THRESHOLD = 25.0   # above this, cut new position sizes
VIX_EXTREME_THRESHOLD  = 35.0   # above this, sit out new buys entirely
VIX_RISK_MULTIPLIER    = 0.5

# ---- CONVICTION-BASED TRAILING STOP (new) ----
# Standard trailing stops ratchet tighter on every new high, which stops trades out on
# normal noise. Instead: only adjust the stop when intraday signals (VWAP/MACD/momentum,
# exposed by research_agent.check_signal_confirmation) actually re-confirm or break the thesis.
# If that function isn't available yet, this degrades safely to the old fixed calibrated stop.
TRAILING_STOP_LOOSEN_FACTOR  = 1.15   # signals still confirm thesis -> give it a bit more room
TRAILING_STOP_TIGHTEN_FACTOR = 0.6    # signals deteriorating -> protect gains/limit loss faster
TRAILING_STOP_MIN_PCT        = 1.0
TRAILING_STOP_MAX_PCT        = 4.0

# ---- OPTIONS GUARDRAILS ----
MAX_OPTIONS_BUDGET_PCT = 0.02
MAX_OPTIONS_CONTRACTS  = 1
OPTIONS_DAILY_LOSS_PCT = 1.0

# ---- MARKET HOURS (Central Time) ----
MARKET_OPEN_HOUR   = 8    # was 9 — real market opens 8:30 AM Central (9:30 AM ET). The old
MARKET_OPEN_MIN    = 35   # value (9:35) was an Eastern-Time buffer sitting in Central-Time
                           # code — the bot was starting its morning session a full hour
                           # after the real open, missing the most active hour of the day.
MARKET_CLOSE_HOUR  = 14   # was 15 — real market closes 3:00 PM Central (4:00 PM ET). The old
MARKET_CLOSE_MIN   = 45   # value (15:45) meant the bot thought the market was still open for
                           # 45 minutes after it had actually closed — confirmed live via DASH's
                           # price freezing at the same value for 35+ straight minutes on Aug 6.

# ---- PERSISTENT DATA DIRECTORY (new) ----
# Railway's default filesystem is ephemeral — anything written here gets wiped on
# every redeploy (and possibly every restart). Set DATA_DIR to a mounted Railway
# Volume's path (e.g. /data) to make calibration cache, position state, and trade
# history actually survive redeploys instead of silently resetting. Falls back to
# the regular working directory if DATA_DIR isn't set, so this is safe to deploy
# before the volume exists — it just won't be durable until the env var is set.
DATA_DIR = os.getenv("DATA_DIR", ".")
os.makedirs(DATA_DIR, exist_ok=True)

# ---- CALIBRATION CACHE ----
CACHE_FILE    = os.path.join(DATA_DIR, "calibration_cache.json")
CACHE_MAX_AGE = timedelta(hours=23)

# ---- POSITION STATE PERSISTENCE (new) ----
# Railway restarts wipe all in-memory Python state. entry_dates (time-limit exit) and
# low_water_marks (MAE tracking) were deliberately NOT reset daily because they need to
# survive across days for a multi-day hold — but they were never surviving a container
# restart either, which the logs show happening multiple times. This file makes them
# (plus trailing_stops/profit_ceilings/conviction-stop state, so a mid-day restart
# doesn't fall back to flat defaults until the next morning session) restart-safe.
POSITION_STATE_FILE = os.path.join(DATA_DIR, "position_state_cache.json")

# ---- MAE/MFE LOG (new — feeds backtest.py's per-stock ceiling/stop calibration) ----
MAE_MFE_LOG_FILE = os.path.join(DATA_DIR, "mae_mfe_log.json")

# ---- DAILY RECORD BOOK (new) ----
# A running, appended, human-readable log — every closing check's exit-reason and
# win/loss summary gets appended here with a date header. This is the actual
# "record book": open the file anytime and read the full history, not just
# whatever happens to still be in Railway's live log view.
DAILY_SUMMARY_FILE = os.path.join(DATA_DIR, "daily_summary.log")


def load_calibration_cache():
    """Returns (trailing_stops_dict, profit_ceilings_dict). Old cache files won't have
    a 'profit_ceilings' key — .get() with a default handles that safely."""
    try:
        with open(CACHE_FILE, "r") as f:
            data = json.load(f)
        saved_at = datetime.fromisoformat(data["saved_at"])
        if datetime.now() - saved_at > CACHE_MAX_AGE:
            print("📐 Calibration cache is stale — will recompute.")
            return {}, {}
        stops    = data["trailing_stops"]
        ceilings = data.get("profit_ceilings", {})
        print(f"📐 Loaded calibration cache from {saved_at.strftime('%Y-%m-%d %H:%M')} "
              f"({len(stops)} tickers)")
        return stops, ceilings
    except Exception:
        return {}, {}


def save_calibration_cache(stops_dict, ceilings_dict):
    try:
        data = {
            "saved_at": datetime.now().isoformat(),
            "trailing_stops": stops_dict,
            "profit_ceilings": ceilings_dict
        }
        with open(CACHE_FILE, "w") as f:
            json.dump(data, f, indent=2)
        print(f"💾 Calibration cache saved ({len(stops_dict)} tickers).")
    except Exception as e:
        print(f"⚠️ Could not save calibration cache: {e}")


def save_position_state():
    """Persists the position-lifecycle state that needs to survive a Railway restart,
    not just a daily reset. Called after every position check (both the exit path and
    the holding path), so it's always close to current — cheap, small file."""
    try:
        data = {
            "entry_dates":              {s: d.isoformat() for s, d in entry_dates.items()},
            "high_water_marks":         high_water_marks,
            "low_water_marks":          low_water_marks,
            "trailing_stops":           trailing_stops,
            "profit_ceilings":          profit_ceilings,
            "effective_trailing_stops": effective_trailing_stops,
            "last_signal_confirmation": last_signal_confirmation,
            "entry_context":            entry_context,
            "consecutive_loss_days":    consecutive_loss_days,
            "loss_streak_last_date":    loss_streak_last_date,
        }
        with open(POSITION_STATE_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"⚠️ Could not save position state cache: {e}")


def load_position_state():
    """Called once at startup. Restores position-lifecycle state from before a restart.
    sync_positions_from_alpaca() (called right after this, in the schedule) is the
    source of truth for WHICH positions are actually open — if Alpaca no longer shows a
    symbol this restores, it just sits unused in these dicts until the next exit/entry
    touches it, no risk from stale entries."""
    try:
        with open(POSITION_STATE_FILE, "r") as f:
            data = json.load(f)

        for s, d in data.get("entry_dates", {}).items():
            try:
                entry_dates[s] = datetime.fromisoformat(d).date()
            except Exception:
                pass

        high_water_marks.update(data.get("high_water_marks", {}))
        low_water_marks.update(data.get("low_water_marks", {}))
        trailing_stops.update(data.get("trailing_stops", {}))
        profit_ceilings.update(data.get("profit_ceilings", {}))
        effective_trailing_stops.update(data.get("effective_trailing_stops", {}))
        last_signal_confirmation.update(data.get("last_signal_confirmation", {}))
        entry_context.update(data.get("entry_context", {}))

        global consecutive_loss_days, loss_streak_last_date
        consecutive_loss_days = int(data.get("consecutive_loss_days", 0) or 0)
        loss_streak_last_date = str(data.get("loss_streak_last_date", "") or "")
        print(f"🔁 Restored loss streak: {consecutive_loss_days} day(s) "
              f"(last updated {loss_streak_last_date or 'never'})")

        print(f"🔁 Restored position state from cache: {len(entry_dates)} entry date(s), "
              f"{len(trailing_stops)} trailing stop(s), {len(profit_ceilings)} profit ceiling(s)")
    except FileNotFoundError:
        print("🔁 No position state cache found — starting fresh.")
    except Exception as e:
        print(f"⚠️ Could not load position state cache ({e}) — starting fresh.")


def _parse_alpaca_ts(value):
    """Alpaca timestamps are RFC3339 strings, sometimes with nanosecond precision.
    Returns a timezone-aware datetime, or None if it can't be parsed — callers treat
    None as 'unknown', never as an error."""
    try:
        s = str(value).replace("Z", "+00:00")
        if "." in s:
            head, rest = s.split(".", 1)
            frac, tz = rest, ""
            for i, ch in enumerate(rest):
                if not ch.isdigit():
                    frac, tz = rest[:i], rest[i:]
                    break
            s = f"{head}.{frac[:6]}{tz}"
        return datetime.fromisoformat(s)
    except Exception:
        return None


def _money(x):
    return f"{'-' if x < 0 else '+'}${abs(x):,.2f}"


def log_mae_mfe(symbol, entry_price, low_price, high_price, exit_price, exit_reason,
                qty=None, entry_ctx=None, exit_dt=None, hold_minutes=None):
    """Append MAE/MFE data for a completed trade. backtest.py reads this to calibrate
    per-stock stop losses (from MAE) and profit ceilings (from MFE) instead of flat %.

    Dec 5 2026: also records dollar P&L (when share count is known), how long the trade
    lasted, and the entry-time context (NQ futures %, VIX, conviction) so the record
    book can answer "do stop-outs cluster on weak-open days?" with data. All new fields
    are optional — older records without them still work everywhere they're read."""
    try:
        try:
            with open(MAE_MFE_LOG_FILE, "r") as f:
                log = json.load(f)
        except Exception:
            log = []

        mae_pct = ((entry_price - low_price) / entry_price) * 100 if entry_price else 0.0
        mfe_pct = ((high_price - entry_price) / entry_price) * 100 if entry_price else 0.0
        pnl_pct = ((exit_price - entry_price) / entry_price) * 100 if entry_price else 0.0

        exit_dt = exit_dt or datetime.now()   # naive local (Central) time, same as before

        record = {
            "symbol": symbol,
            "entry_price": entry_price,
            "low_price": low_price,
            "high_price": high_price,
            "exit_price": exit_price,
            "mae_pct": round(mae_pct, 3),
            "mfe_pct": round(mfe_pct, 3),
            "pnl_pct": round(pnl_pct, 3),
            "exit_reason": exit_reason,
            "exit_time": exit_dt.isoformat(),
        }

        if qty is not None:
            record["qty"] = qty
            record["pnl_dollars"] = round(qty * (exit_price - entry_price), 2)

        if hold_minutes is None and entry_ctx and entry_ctx.get("entry_time"):
            try:
                hold_minutes = (exit_dt - datetime.fromisoformat(entry_ctx["entry_time"])).total_seconds() / 60
            except Exception:
                hold_minutes = None
        if hold_minutes is not None:
            record["hold_minutes"] = round(hold_minutes, 1)

        if entry_ctx:
            if entry_ctx.get("nq_futures_pct") is not None:
                record["nq_futures_pct"] = entry_ctx["nq_futures_pct"]
            if entry_ctx.get("vix") is not None:
                record["vix_at_entry"] = round(float(entry_ctx["vix"]), 1)
            if entry_ctx.get("conviction") is not None:
                record["conviction"] = round(float(entry_ctx["conviction"]), 2)
            # Dec 14 2026: morning vs midday buy, and long vs short — read by weekly_review.py
            record["session"] = entry_ctx.get("session", "morning")
            for k in ("run_up_2d_pct", "last_sell_price", "rebuy_premium_pct", "chase"):
                if entry_ctx.get(k) is not None:
                    record[k] = entry_ctx[k]
        record["side"] = (entry_ctx or {}).get("side", "long")

        log.append(record)

        with open(MAE_MFE_LOG_FILE, "w") as f:
            json.dump(log, f, indent=2)

        dollars = f" ({_money(record['pnl_dollars'])})" if "pnl_dollars" in record else ""
        print(f"📝 MAE/MFE logged for {symbol}: MAE={mae_pct:.2f}% MFE={mfe_pct:.2f}% "
              f"PnL={pnl_pct:.2f}%{dollars} (reason: {exit_reason})")
    except Exception as e:
        print(f"⚠️ Could not log MAE/MFE for {symbol}: {e}")


# Dec 17 2026: CHASE TAG (log-only — never blocks a buy). Records at entry whether the
# stock had already run up hard before we bought it, or whether we're buying back above
# the price we just sold it at (ALKS Dec 17: sold $67.52 Dec 16, rebought $68.55).
# The closing report then compares how tagged vs untagged trades do, so the on-hold
# anti-chase filter can be decided on real numbers instead of one example.
CHASE_RUNUP_PCT        = 5.0   # >= this % gain over the 2 prior sessions counts as a chase
CHASE_REBUY_LOOKBACK_D = 7     # a rebuy above a sell from the last N days counts as a chase

def get_chase_context(symbol, entry_price=None):
    ctx = {}
    try:
        if entry_price is None:
            entry_price = float(api.get_latest_trade(symbol).price)
        ctx["entry_price_tag"] = round(float(entry_price), 4)
    except Exception:
        return ctx
    # Run-up: entry price vs the close two completed sessions ago
    try:
        hist = yf.Ticker(symbol).history(period="10d", interval="1d")
        closes = hist["Close"].dropna()
        today = datetime.now().date()
        closes = closes[[d.date() < today for d in closes.index]]
        if len(closes) >= 2:
            base = float(closes.iloc[-2])
            ctx["run_up_2d_pct"] = round((entry_price / base - 1) * 100, 2)
    except Exception as e:
        print(f"⚠️ Chase tag: could not get run-up for {symbol}: {e}")
    # Rebuy above our own recent sell
    try:
        with open(MAE_MFE_LOG_FILE, "r") as f:
            log = json.load(f)
        cutoff = datetime.now() - timedelta(days=CHASE_REBUY_LOOKBACK_D)
        recent = [e for e in log if e.get("symbol") == symbol and e.get("exit_time")
                  and datetime.fromisoformat(e["exit_time"]).replace(tzinfo=None) >= cutoff]
        if recent:
            last = recent[-1]
            sell = float(last["exit_price"])
            ctx["last_sell_price"]   = round(sell, 4)
            ctx["rebuy_premium_pct"] = round((entry_price / sell - 1) * 100, 2)
    except Exception:
        pass
    ctx["chase"] = bool(ctx.get("run_up_2d_pct", 0) >= CHASE_RUNUP_PCT
                        or ctx.get("rebuy_premium_pct", -1) > 0)
    if ctx["chase"]:
        bits = []
        if "run_up_2d_pct" in ctx:     bits.append(f"up {ctx['run_up_2d_pct']:+.2f}% over 2 sessions")
        if "rebuy_premium_pct" in ctx: bits.append(f"{ctx['rebuy_premium_pct']:+.2f}% vs last sell ${ctx['last_sell_price']:.2f}")
        print(f"🏃 CHASE TAG (log only): {symbol} — " + ", ".join(bits))
    return ctx


RECONCILIATION_LOOKBACK_HOURS = 48   # covers weekends/holidays safely without re-scanning too far


def reconcile_untracked_exits():
    """
    Daily reconciliation — catches ANY closed position missing from mae_mfe_log.json,
    not just the specific broker-stop-fill case that surfaced this (SMCI, Aug 12: the
    stop-loss filled directly 4 minutes after entry, faster than the bot's own polling
    could react, so _exit() never ran and the trade vanished from tracking entirely).

    Rather than special-case that one failure mode, this compares Alpaca's actual filled
    sell orders — the ground truth — against what's already logged, and backfills
    anything missing. Catches broker stop-fills, but also anything else that could slip
    through (a manual trade, a future edge case neither of us has hit yet).

    Honest limitation: true intraday MAE/MFE (the exact peak/trough during the hold)
    isn't reconstructable after the fact without minute-by-minute historical data we
    don't have — backfilled entries use entry/exit price as a best-effort floor/ceiling,
    which will under-report the real MAE/MFE. This does NOT affect the exit-reason or
    win/loss summaries (those only need pnl_pct and exit_reason, both reconstructed
    accurately from real fill prices) — it only means backfilled trades contribute less
    precise data to backtest.py's stop/ceiling calibration than a normally-logged trade.
    """
    try:
        # Alpaca's 'after' param needs RFC3339 with a literal Z suffix, no microseconds —
        # plain .isoformat() produces neither (local time, microseconds included, no Z),
        # which is exactly what broke this on Aug 14 ("invalid format for after").
        # datetime.now(timezone.utc) replaces the deprecated datetime.utcnow() (Nov 9 2026) —
        # same UTC time, same output string, just clears the DeprecationWarning in the logs.
        since = (datetime.now(timezone.utc) - timedelta(hours=RECONCILIATION_LOOKBACK_HOURS)).strftime("%Y-%m-%dT%H:%M:%SZ")
        orders = api.list_orders(status="closed", after=since, direction="asc", limit=500)
    except Exception as e:
        print(f"⚠️ RECONCILIATION: Could not fetch order history: {e}")
        return

    filled_sells = [o for o in orders
                    if getattr(o, "side", None) == "sell" and getattr(o, "status", None) == "filled"
                    and getattr(o, "filled_at", None)]
    if not filled_sells:
        print("🔍 RECONCILIATION: No filled sells in lookback window — nothing to check.")
        return

    try:
        with open(MAE_MFE_LOG_FILE, "r") as f:
            existing_log = json.load(f)
    except Exception:
        existing_log = []

    # Loose match key: (symbol, exit date) — exact timestamp formatting can differ
    # between what we log ourselves and what Alpaca reports, date-level is reliable enough
    logged_keys = set()
    for entry in existing_log:
        try:
            logged_keys.add((entry.get("symbol"), str(entry.get("exit_time", ""))[:10]))
        except Exception:
            continue

    reconciled = 0
    for sell_order in filled_sells:
        symbol    = sell_order.symbol
        filled_at = sell_order.filled_at

        # True fill time in local (Central) time, so a backfilled stop-out is dated and
        # timed when it actually happened — not whenever the reconciliation happened to run.
        sell_dt    = _parse_alpaca_ts(filled_at)
        sell_local = sell_dt.astimezone().replace(tzinfo=None) if sell_dt else None
        exit_date  = sell_local.date().isoformat() if sell_local else str(filled_at)[:10]

        if (symbol, exit_date) in logged_keys:
            continue

        exit_price = float(sell_order.filled_avg_price) if sell_order.filled_avg_price else None
        if exit_price is None:
            continue

        entry_price = None
        buy_dt      = None
        try:
            buy_orders = [o for o in orders
                         if getattr(o, "symbol", None) == symbol and getattr(o, "side", None) == "buy"
                         and getattr(o, "status", None) == "filled" and getattr(o, "filled_at", None)
                         and o.filled_at < filled_at]
            if buy_orders:
                buy_orders.sort(key=lambda o: o.filled_at)
                entry_price = float(buy_orders[-1].filled_avg_price)
                buy_dt      = _parse_alpaca_ts(buy_orders[-1].filled_at)
        except Exception:
            pass

        if entry_price is None:
            print(f"⚠️ RECONCILIATION: Found untracked exit for {symbol} on {exit_date} but "
                  f"couldn't find a matching buy order — skipping, check Alpaca manually.")
            continue

        order_type = getattr(sell_order, "type", "unknown")
        reason = "BROKER_STOP_FILL" if order_type == "stop" else "RECONCILED_UNTRACKED"

        qty = None
        try:
            qty = float(sell_order.filled_qty)
        except Exception:
            pass

        hold_minutes = None
        if sell_dt and buy_dt:
            hold_minutes = (sell_dt - buy_dt).total_seconds() / 60

        # Entry context only attaches if it was captured for THIS entry (same calendar day
        # as the buy fill) — never a stale snapshot from an earlier trade in the same symbol.
        ctx = entry_context.get(symbol)
        if ctx and buy_dt:
            if ctx.get("entry_date") != buy_dt.astimezone().date().isoformat():
                ctx = None
        else:
            ctx = None

        log_mae_mfe(
            symbol=symbol,
            entry_price=entry_price,
            low_price=min(entry_price, exit_price),    # best-effort — see docstring
            high_price=max(entry_price, exit_price),   # best-effort — see docstring
            exit_price=exit_price,
            exit_reason=reason,
            qty=qty,
            entry_ctx=ctx,
            exit_dt=sell_local,
            hold_minutes=hold_minutes,
        )
        logged_keys.add((symbol, exit_date))
        if ctx:
            entry_context.pop(symbol, None)
        reconciled += 1

    if reconciled:
        print(f"🔍 RECONCILIATION: Backfilled {reconciled} previously untracked exit(s) "
              f"into the record book.")
        save_position_state()
    else:
        print("🔍 RECONCILIATION: All closed positions already accounted for — record book is current.")


def build_exit_reason_summary():
    """
    Answers 'which mechanism is actually generating profit' directly from real data
    instead of guessing from memory — reads the full MAE/MFE log and breaks it down by
    exit reason (TRAILING_STOP, HARD_CEILING, STOP_LOSS, TIME_LIMIT, FRIDAY_CLOSE),
    with count and average P&L for each. Returns the report text (or None if there's
    nothing to summarize yet) so the caller can both print it and save it.
    """
    try:
        with open(MAE_MFE_LOG_FILE, "r") as f:
            log = json.load(f)
    except Exception:
        return None

    if not log:
        return None

    by_reason = defaultdict(list)
    for entry in log:
        by_reason[entry.get("exit_reason", "UNKNOWN")].append(entry.get("pnl_pct", 0.0))

    total = len(log)
    lines = [f"📊 EXIT REASON SUMMARY (all-time, {total} closed trades):"]
    for reason, pnls in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
        count      = len(pnls)
        avg_pnl    = sum(pnls) / count
        pct_of_all = (count / total) * 100
        lines.append(f"   {reason:<15} {count:>3} trades ({pct_of_all:4.0f}%)  avg P&L {avg_pnl:+.2f}%")

    return "\n".join(lines)


def build_win_loss_summary():
    """
    Win rate, avg winner size vs avg loser size, and profit factor — the numbers that
    actually determine profitability, not win rate alone (per the FXCM research: 62%
    win rate still lost money because losses ran ~2x bigger than wins — "it's not the
    size of the dog in the fight, it's the size of the fight in the dog"). Also shows
    HOW winners and losers each closed out. Returns the report text (or None).
    """
    try:
        with open(MAE_MFE_LOG_FILE, "r") as f:
            log = json.load(f)
    except Exception:
        return None

    if not log:
        return None

    winners = [e for e in log if e.get("pnl_pct", 0.0) > 0]
    losers  = [e for e in log if e.get("pnl_pct", 0.0) <= 0]
    total   = len(log)

    win_count  = len(winners)
    loss_count = len(losers)
    win_rate   = (win_count / total) * 100 if total else 0.0

    avg_winner = (sum(e["pnl_pct"] for e in winners) / win_count) if win_count else 0.0
    avg_loser  = (sum(e["pnl_pct"] for e in losers) / loss_count) if loss_count else 0.0

    gross_win  = sum(e["pnl_pct"] for e in winners)
    gross_loss = abs(sum(e["pnl_pct"] for e in losers))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else None

    lines = [
        f"📊 WIN/LOSS SUMMARY (all-time, {total} closed trades):",
        f"   Win rate: {win_rate:.0f}% ({win_count} winners / {loss_count} losers)",
        f"   Avg winner: {avg_winner:+.2f}%  |  Avg loser: {avg_loser:+.2f}%",
    ]
    if avg_loser != 0:
        lines.append(f"   Winner/loser size ratio: {abs(avg_winner / avg_loser):.2f}x "
                     f"(want this comfortably above 1.0x — bigger wins than losses)")
    lines.append(f"   Profit factor: "
                 f"{f'{profit_factor:.2f}' if profit_factor is not None else 'N/A (no losses yet)'}")

    # Dollar view (new Dec 5 2026) — percentages ignore position size, dollars don't.
    # Only trades logged since dollar tracking began carry pnl_dollars.
    dollar_trades = [e for e in log if e.get("pnl_dollars") is not None]
    if dollar_trades:
        d_wins   = [e["pnl_dollars"] for e in dollar_trades if e["pnl_dollars"] > 0]
        d_losses = [e["pnl_dollars"] for e in dollar_trades if e["pnl_dollars"] <= 0]
        d_net    = sum(e["pnl_dollars"] for e in dollar_trades)
        d_gross_l = abs(sum(d_losses))
        d_pf     = f"{sum(d_wins) / d_gross_l:.2f}" if d_gross_l > 0 else "N/A"
        d_avg_w  = _money(sum(d_wins) / len(d_wins)) if d_wins else "n/a"
        d_avg_l  = _money(sum(d_losses) / len(d_losses)) if d_losses else "n/a"
        lines.append(f"   💵 Dollar P&L since tracking began ({len(dollar_trades)} trades): "
                     f"net {_money(d_net)} | avg winner {d_avg_w} | avg loser {d_avg_l} | "
                     f"$ profit factor {d_pf}")

    def _breakdown(label, trades):
        if not trades:
            return f"   {label} closed via: none yet"
        by_reason = defaultdict(int)
        for e in trades:
            by_reason[e.get("exit_reason", "UNKNOWN")] += 1
        parts = ", ".join(f"{reason} x{count}"
                          for reason, count in sorted(by_reason.items(), key=lambda kv: -kv[1]))
        return f"   {label} closed via: {parts}"

    lines.append(_breakdown("Winners", winners))
    lines.append(_breakdown("Losers", losers))

    return "\n".join(lines)


def build_entry_context_summary():
    """Do hard-stop exits cluster on weak-open days? Groups trades by the NQ futures move
    at entry, and shows how fast hard stops hit. Only counts trades logged since entry
    context tracking began (older records lack it), so counts start small — read them as
    'not enough data yet' until each bucket has a few dozen trades."""
    try:
        with open(MAE_MFE_LOG_FILE, "r") as f:
            log = json.load(f)
    except Exception:
        return None

    lines = []
    ctx_trades = [e for e in log if e.get("nq_futures_pct") is not None]
    if ctx_trades:
        buckets = [
            ("NQ down more than 0.5%", lambda v: v <= -0.5),
            ("NQ within +/-0.5%",      lambda v: -0.5 < v < 0.5),
            ("NQ up 0.5% or more",     lambda v: v >= 0.5),
        ]
        lines.append(f"📊 ENTRY CONTEXT ({len(ctx_trades)} trades with NQ futures logged at entry):")
        for label, test in buckets:
            group = [e for e in ctx_trades if test(e["nq_futures_pct"])]
            if not group:
                continue
            wins  = sum(1 for e in group if e.get("pnl_pct", 0.0) > 0)
            stops = sum(1 for e in group if e.get("exit_reason") in ("BROKER_STOP_FILL", "STOP_LOSS"))
            avg   = sum(e.get("pnl_pct", 0.0) for e in group) / len(group)
            lines.append(f"   {label:<24} {len(group):>3} trades | wins {wins}/{len(group)} | "
                         f"hard stops {stops} | avg P&L {avg:+.2f}%")

    timed_stops = [e for e in log
                   if e.get("exit_reason") in ("BROKER_STOP_FILL", "STOP_LOSS")
                   and e.get("hold_minutes") is not None]
    if timed_stops:
        quick = sum(1 for e in timed_stops if e["hold_minutes"] <= 60)
        avg_h = sum(e["hold_minutes"] for e in timed_stops) / len(timed_stops)
        lines.append(f"   Hard-stop exits with timing logged: {len(timed_stops)} | "
                     f"within 60 min of entry: {quick} | avg time held: {avg_h:.0f} min")

    tagged = [e for e in log if e.get("chase") is not None]
    if tagged:
        lines.append(f"🏃 CHASE TAG ({len(tagged)} trades tagged since Dec 17 — log only, not blocking):")
        for label, flag in (("Chased (ran up / rebought higher)", True), ("Not chased", False)):
            group = [e for e in tagged if bool(e["chase"]) == flag]
            if not group:
                continue
            wins  = sum(1 for e in group if e.get("pnl_pct", 0.0) > 0)
            stops = sum(1 for e in group if e.get("exit_reason") in ("BROKER_STOP_FILL", "STOP_LOSS"))
            avg   = sum(e.get("pnl_pct", 0.0) for e in group) / len(group)
            dol   = sum(e.get("pnl_dollars", 0.0) for e in group)
            lines.append(f"   {label:<34} {len(group):>3} trades | wins {wins}/{len(group)} | "
                         f"hard stops {stops} | avg P&L {avg:+.2f}% | total {_money(dol)}")

    return "\n".join(lines) if lines else None


def append_daily_record(text):
    """Appends a dated entry to the persistent record book. Only actually durable
    once DATA_DIR points at a mounted Railway Volume — otherwise it still works, it
    just resets on the next redeploy like everything else did before the volume."""
    try:
        with open(DAILY_SUMMARY_FILE, "a") as f:
            f.write(f"\n{'=' * 60}\n{datetime.now().strftime('%Y-%m-%d %H:%M')}\n{'=' * 60}\n")
            f.write(text + "\n")
    except Exception as e:
        print(f"⚠️ Could not write to daily record book: {e}")




def get_vix():
    """Pull current VIX level. Returns None if unavailable (never blocks trading on failure)."""
    try:
        vix_data = yf.Ticker("^VIX").history(period="1d")
        if vix_data.empty:
            return None
        return float(vix_data["Close"].iloc[-1])
    except Exception as e:
        print(f"⚠️ Could not fetch VIX: {e}")
        return None


def get_nq_futures_pct():
    """Nasdaq futures % change vs the prior close, for the record book only — it does not
    gate or change any trade. Fetched independently of research_agent, so it can differ a
    little from the NQ figure that module prints. Returns None on any failure."""
    try:
        closes = yf.Ticker("NQ=F").history(period="5d", interval="1d")["Close"].dropna()
        if len(closes) < 2:
            return None
        return round(float((closes.iloc[-1] - closes.iloc[-2]) / closes.iloc[-2] * 100), 2)
    except Exception as e:
        print(f"⚠️ Could not fetch NQ futures: {e}")
        return None


def get_signal_confirmation(symbol):
    """
    Returns True if intraday signals still confirm the position's thesis (price above VWAP,
    MACD still bullish, momentum positive), False if they've deteriorated, or None if
    research_agent doesn't expose this yet. Safe no-op until research_agent.py adds
    check_signal_confirmation() — trailing stop falls back to the old fixed calibrated % here.
    """
    try:
        from research_agent import check_signal_confirmation
        return check_signal_confirmation(symbol)
    except ImportError:
        return None
    except Exception as e:
        print(f"⚠️ Signal confirmation check failed for {symbol}: {e}")
        return None


def count_trading_days_held(symbol):
    """Weekday count between entry_date and today. Doesn't account for market holidays —
    close enough for a 2-day threshold."""
    if symbol not in entry_dates:
        return 0
    entry_date = entry_dates[symbol]
    today = datetime.now().date()
    if today <= entry_date:
        return 0
    days = 0
    d = entry_date
    while d < today:
        d += timedelta(days=1)
        if d.weekday() < 5:
            days += 1
    return days


def get_trailing_stop(symbol):
    return trailing_stops.get(symbol, TRAILING_STOP_PCT_DEFAULT)


def get_profit_ceiling(symbol):
    return profit_ceilings.get(symbol, HARD_PROFIT_CEILING)


def is_in_grace_period(symbol):
    if symbol not in entry_times:
        return False
    elapsed = (datetime.now() - entry_times[symbol]).total_seconds() / 60
    return elapsed < GRACE_PERIOD_MINUTES


def is_market_hours():
    now = datetime.now()
    if now.weekday() >= 5:
        return False
    market_open  = now.replace(hour=MARKET_OPEN_HOUR,  minute=MARKET_OPEN_MIN,  second=0)
    market_close = now.replace(hour=MARKET_CLOSE_HOUR, minute=MARKET_CLOSE_MIN, second=0)
    return market_open <= now <= market_close


def _day_start_from_account(account):
    """The day's starting value = Alpaca's own prior-close equity (last_equity), the same
    number Alpaca uses for its daily P&L. Using it (instead of a snapshot taken at 8:35)
    means overnight gaps count toward the day, and a mid-day restart can recover the
    real starting value instead of leaving the loss limit switched off. Falls back to
    the current portfolio value only if last_equity is missing."""
    try:
        v = float(getattr(account, "last_equity", 0) or 0)
        if v > 0:
            return v
    except Exception:
        pass
    return float(account.portfolio_value)


def is_daily_loss_limit_hit():
    global daily_start_value
    try:
        account       = api.get_account()
        if daily_start_value <= 0:
            daily_start_value = _day_start_from_account(account)
        current_value = float(account.portfolio_value)
        daily_pct     = ((current_value - daily_start_value) / daily_start_value) * 100
        if daily_pct <= -DAILY_LOSS_LIMIT_PCT:
            print(f"🛑 DAILY LOSS LIMIT HIT: portfolio down {daily_pct:.2f}% today "
                  f"(limit: -{DAILY_LOSS_LIMIT_PCT}%) — pausing new trades.")
            return True
        return False
    except Exception as e:
        print(f"⚠️ Could not check daily loss limit: {e}")
        return False


def is_options_budget_ok(portfolio_value):
    max_spend = portfolio_value * MAX_OPTIONS_BUDGET_PCT
    if options_daily_cost >= max_spend:
        print(f"⚠️ OPTIONS: Daily budget cap reached "
              f"(${options_daily_cost:.2f} / ${max_spend:.2f}) — skipping")
        return False
    return True


def get_risk_multiplier():
    if consecutive_loss_days >= COOLOFF_LOSS_DAYS:
        print(f"⚠️ COOL-OFF ACTIVE: {consecutive_loss_days} consecutive losing days — "
              f"position sizes reduced to {COOLOFF_RISK_MULTIPLIER * 100:.0f}%")
        return COOLOFF_RISK_MULTIPLIER
    return 1.0


def position_exists_in_alpaca(symbol):
    """Verify position exists before attempting exit — prevents ghost position errors."""
    try:
        api.get_position(symbol)
        return True
    except Exception:
        return False


def wait_for_fills(symbols, timeout=FILL_WAIT_TIMEOUT_SECONDS, interval=FILL_WAIT_POLL_SECONDS):
    """Polls Alpaca until each symbol shows up as an open position or the timeout passes.
    Returns (filled, pending). Replaces a flat 3-second sleep: market orders at the open
    often hadn't registered as positions yet, which made the sync drop the symbol from
    monitoring and printed a false 'possible fill failure' (seen live on Dec 4, ANT)."""
    pending  = list(symbols)
    filled   = []
    deadline = time.time() + timeout
    while pending:
        for s in list(pending):
            if position_exists_in_alpaca(s):
                filled.append(s)
                pending.remove(s)
        if not pending or time.time() >= deadline:
            break
        time.sleep(interval)
    return filled, pending


def sync_positions_from_alpaca():
    global todays_symbols
    try:
        open_positions = api.list_positions()
        open_symbols   = [p.symbol for p in open_positions]

        for symbol in open_symbols:
            if symbol not in todays_symbols:
                print(f"🔄 Sync: adding {symbol} to monitoring (found in Alpaca positions)")
                todays_symbols.append(symbol)

        for symbol in list(todays_symbols):
            if symbol not in open_symbols:
                print(f"🔄 Sync: removing {symbol} from monitoring (no longer in Alpaca)")
                todays_symbols.remove(symbol)

    except Exception as e:
        print(f"⚠️ Position sync failed ({e}), using cached todays_symbols")


# ---- SESSIONS ----

def run_morning_session():
    global todays_symbols, high_water_marks, low_water_marks, trailing_stops
    global entry_times, entry_dates, effective_trailing_stops, profit_ceilings
    global daily_start_value, consecutive_loss_days, yesterdays_exits, options_daily_cost

    print("\n🌅 MORNING SESSION - 8:35 AM")
    print("=" * 50)

    options_daily_cost = 0.0

    if yesterdays_exits:
        print(f"🔄 Yesterday's exits (re-entry candidates): {yesterdays_exits}")

    try:
        account           = api.get_account()
        daily_start_value = _day_start_from_account(account)
        buying_power      = float(account.buying_power)
        print(f"📊 Day opening portfolio value: ${daily_start_value:,.2f} (prior close, per Alpaca)")
        print(f"   Portfolio value right now:   ${float(account.portfolio_value):,.2f}")
    except Exception as e:
        print(f"⚠️ Could not get account info: {e}")
        daily_start_value = 0.0
        buying_power      = 0.0

    try:
        existing_positions = api.list_positions()
        existing_symbols   = [p.symbol for p in existing_positions]
        print(f"💼 Open positions: {existing_symbols}")
        print(f"💵 Buying power: ${buying_power:,.2f}")

        if buying_power < MIN_BUYING_POWER:
            print(f"⚠️ Buying power below ${MIN_BUYING_POWER:,.2f} — skipping new buys.")
            todays_symbols = existing_symbols
            for symbol in todays_symbols:
                check_position(symbol)
            print("\n✅ MORNING SESSION COMPLETE (no new buys — low buying power)")
            return

        if len(existing_positions) >= MAX_POSITIONS:
            print(f"⚠️ Already at max {MAX_POSITIONS} positions — skipping new buys.")
            todays_symbols = existing_symbols
            for symbol in todays_symbols:
                check_position(symbol)
            print("\n✅ MORNING SESSION COMPLETE (no new buys — max positions reached)")
            return

        if NO_FRIDAY_BUYS and datetime.now().weekday() == 4:
            print("📅 FRIDAY — no new buys (NO_FRIDAY_BUYS rule). Managing open positions only.")
            todays_symbols = existing_symbols
            for symbol in todays_symbols:
                check_position(symbol)
            print("\n✅ MORNING SESSION COMPLETE (no new buys — Friday)")
            return

    except Exception as e:
        print(f"⚠️ Could not check positions ({e}), proceeding normally.")
        existing_symbols = []

    # ---- COOL-OFF + VIX RISK SIZING ----
    if consecutive_loss_days > 0:
        print(f"📉 Consecutive losing days: {consecutive_loss_days} "
              f"({'COOL-OFF ACTIVE' if consecutive_loss_days >= COOLOFF_LOSS_DAYS else 'watching'})")

    vix = get_vix()
    vix_risk_mult = 1.0
    sit_out_vix   = False
    if vix is not None:
        if vix > VIX_EXTREME_THRESHOLD:
            sit_out_vix = True
            print(f"🌪️ VIX EXTREME: {vix:.1f} — sitting out new buys entirely today.")
        elif vix > VIX_ELEVATED_THRESHOLD:
            vix_risk_mult = VIX_RISK_MULTIPLIER
            print(f"🌪️ VIX ELEVATED: {vix:.1f} (>{VIX_ELEVATED_THRESHOLD}) — "
                  f"reducing new position sizes to {VIX_RISK_MULTIPLIER * 100:.0f}%")
        else:
            print(f"🌪️ VIX: {vix:.1f} (normal range)")
    else:
        print("🌪️ VIX: unavailable — proceeding without volatility adjustment")

    if sit_out_vix:
        todays_symbols = existing_symbols
        for symbol in todays_symbols:
            check_position(symbol)
        print("\n✅ MORNING SESSION COMPLETE (no new buys — VIX extreme)")
        return

    risk_mult = get_risk_multiplier() * vix_risk_mult

    nq_pct = get_nq_futures_pct()   # record-keeping only — logged with each new entry
    print(f"📉 NQ futures vs prior close (for the record book): "
          f"{f'{nq_pct:+.2f}%' if nq_pct is not None else 'unavailable'}")

    cached_stops, cached_ceilings = load_calibration_cache()
    if cached_stops:
        trailing_stops.update(cached_stops)
        print(f"📐 Using cached trailing stops: {trailing_stops}")
    if cached_ceilings:
        profit_ceilings.update(cached_ceilings)
        print(f"📐 Using cached profit ceilings: {profit_ceilings}")

    print("\n📊 STEP 1: RESEARCHING STOCKS + CALIBRATING TRAILING STOPS...")
    research_result = research_stocks(previously_held=yesterdays_exits)

    # yesterdays_exits has now served its purpose for today's re-entry check — reset it
    # here so it only accumulates TODAY's exits from here on, not every exit since the
    # bot started. Previously this list was never cleared anywhere, so it grew forever:
    # a symbol that exited weeks ago would still show up in "re-entry candidates" every
    # single day after, which is exactly backwards from what the feature is supposed to
    # mean ("this is what we JUST let go of"). Caught live on Aug 26 — BMNR appeared in
    # the re-entry list on a day its position was actually still open and holding.
    yesterdays_exits = []

    research_report = research_result["report"]
    top_symbols     = research_result["symbols"]
    new_stops       = research_result.get("trailing_stops", {})

    trailing_stops.update(new_stops)
    print(f"📐 Active trailing stops: {trailing_stops}")

    new_ceilings = research_result.get("profit_ceilings", {})
    profit_ceilings.update(new_ceilings)
    print(f"📐 Active profit ceilings: {profit_ceilings}")

    if not top_symbols:
        print("🛑 No quality picks today — sitting on cash, monitoring existing positions only.")
        todays_symbols = existing_symbols
        for symbol in todays_symbols:
            check_position(symbol)
        print("\n✅ MORNING SESSION COMPLETE (no new buys — no quality picks today)")
        return

    if is_daily_loss_limit_hit():
        todays_symbols = existing_symbols
        for symbol in todays_symbols:
            check_position(symbol)
        print("\n✅ MORNING SESSION COMPLETE (no new buys — daily loss limit hit)")
        return

    slots_available = MAX_POSITIONS - len(existing_symbols)
    new_symbols     = [s for s in top_symbols if s not in existing_symbols][:slots_available]

    if not new_symbols:
        print("⚠️ All top picks already held — skipping new buys.")
        todays_symbols = existing_symbols
        for symbol in todays_symbols:
            check_position(symbol)
        print("\n✅ MORNING SESSION COMPLETE (no new buys — all picks already held)")
        return

    todays_symbols   = existing_symbols + new_symbols
    # high_water_marks intentionally NOT reset here anymore — it used to wipe every
    # morning, which meant a position held more than one day lost its true peak and
    # the trailing stop understated real risk (see SOFI Aug 4: true peak was $18.70
    # from the day before, but a nightly/morning reset would've shown $18.20 instead).
    # It's now only cleared per-symbol on actual exit (see _exit() below), same as the
    # other position-lifecycle state.

    # STEP 2 (analyst_agent / gpt-3.5-turbo) REMOVED Nov 9 2026 — see note at the imports.
    # This call crashed every morning session right here, before STEP 3 could place
    # any orders. research_report is still printed by research_agent itself.

    print("\n⚡ STEP 3: EXECUTING TRADES...")
    print(f"Already holding: {existing_symbols}")
    print(f"New trades today: {new_symbols}")
    conviction_scores = research_result.get("conviction_scores", {})
    placed = execute_trades(new_symbols, conviction_scores=conviction_scores,
                            risk_multiplier=risk_mult) or []
    skipped = [s for s in new_symbols if s not in placed]
    if skipped:
        print(f"⏭️ Not bought (exposure cap / too pricey for allocation): {skipped}")
    new_symbols    = placed
    todays_symbols = existing_symbols + new_symbols

    now = datetime.now()
    for symbol in new_symbols:
        entry_times[symbol] = now
        entry_dates[symbol] = now.date()
        try:
            conviction = float(conviction_scores.get(symbol)) if conviction_scores.get(symbol) is not None else None
        except Exception:
            conviction = None
        entry_context[symbol] = {
            "entry_time":     now.isoformat(),
            "entry_date":     now.date().isoformat(),
            "nq_futures_pct": nq_pct,
            "vix":            vix,
            "conviction":     conviction,
        }
        entry_context[symbol].update(get_chase_context(symbol))
    save_position_state()

    # Options layer — only runs when ENABLE_OPTIONS = True
    if ENABLE_OPTIONS and new_symbols:
        try:
            account         = api.get_account()
            portfolio_value = float(account.portfolio_value)
            top_pick        = new_symbols[0]

            if is_options_budget_ok(portfolio_value):
                print(f"\n📈 OPTIONS: Buying call on top pick {top_pick} "
                      f"(max {MAX_OPTIONS_CONTRACTS} contract, "
                      f"budget cap: {MAX_OPTIONS_BUDGET_PCT*100:.0f}% of portfolio)...")
                result = buy_call_option(top_pick, portfolio_value,
                                         max_contracts=MAX_OPTIONS_CONTRACTS,
                                         conviction_score=conviction_scores.get(top_pick))
                if result:
                    options_daily_cost += portfolio_value * MAX_OPTIONS_BUDGET_PCT
        except Exception as e:
            print(f"⚠️ OPTIONS: Skipping — {e}")

    filled_symbols, pending_symbols = wait_for_fills(new_symbols)
    sync_positions_from_alpaca()

    # ---- SHORTS (dormant, ENABLE_SHORTS=False) ----
    # Entry side only — see the ENABLE_SHORTS comment above and short_agent.py's module
    # docstring for what's still missing before this can safely go live.
    if ENABLE_SHORTS:
        regime = research_result.get("market_regime", "")
        if "TRENDING DOWN" in regime:
            print("\n📉 STEP 3c: REGIME IS TRENDING DOWN — EVALUATING SHORTS...")
            short_result    = research_shorts()
            short_symbols   = short_result.get("symbols", [])
            weakness_scores = short_result.get("weakness_scores", {})
            if short_symbols:
                print(f"🔻 Short candidates: {short_symbols}")
                execute_shorts(short_symbols, weakness_scores=weakness_scores, risk_multiplier=risk_mult)
                print("⚠️ NOTE: short positions are intentionally NOT added to todays_symbols and are "
                      "NOT monitored by check_position()'s exit logic — that logic assumes long "
                      "positions (P&L sign, trailing stop direction) and hasn't been adapted for "
                      "shorts yet. Until that exists, open shorts rely only on short_agent.py's own "
                      "safeguards (margin gate) — nothing will trail-stop or time-limit-exit them.")
            else:
                print("🔻 No qualifying short candidates today.")

    print("\n🔍 STEP 3b: VERIFYING FILLS...")
    for symbol in new_symbols:
        if symbol in filled_symbols:
            print(f"✅ Confirmed: {symbol} position exists in Alpaca")
        else:
            print(f"❌ WARNING: {symbol} order submitted but no position found in Alpaca after "
                  f"{FILL_WAIT_TIMEOUT_SECONDS}s — possible fill failure, check Alpaca dashboard")

    print("\n👁️ STEP 4: MONITORING POSITIONS...")
    for symbol in todays_symbols:
        check_position(symbol)

    print("\n✅ MORNING SESSION COMPLETE!")


# ---- MIDDAY SECOND LOOK (Dec 14 2026) ----
# One more research pass around lunch, Mon-Thu, only if there's an open slot and room
# under the exposure cap. Same research, same filters — if nothing qualifies, it buys
# nothing. Railway variable MIDDAY_SCAN_MODE:
#   "shadow" (default) — log what it WOULD buy to midday_shadow_log.json, place no orders
#   "live"             — actually buy, exactly like the morning session
#   "off"              — don't run at all
MIDDAY_SCAN_MODE = os.getenv("MIDDAY_SCAN_MODE", "shadow").strip().lower()
MIDDAY_SCAN_TIME = os.getenv("MIDDAY_SCAN_TIME", "11:30")   # Central
MIDDAY_SHADOW_LOG_FILE = os.path.join(DATA_DIR, "midday_shadow_log.json")


def _append_midday_shadow(entry):
    try:
        try:
            with open(MIDDAY_SHADOW_LOG_FILE) as f:
                log = json.load(f)
        except Exception:
            log = []
        log.append(entry)
        with open(MIDDAY_SHADOW_LOG_FILE, "w") as f:
            json.dump(log, f, indent=2, default=str)
    except Exception as e:
        print(f"⚠️ MIDDAY: could not write shadow log: {e}")


def run_midday_scan():
    global todays_symbols
    if MIDDAY_SCAN_MODE not in ("shadow", "live"):
        return
    if not is_market_hours():
        return
    if NO_FRIDAY_BUYS and datetime.now().weekday() == 4:
        return

    live = MIDDAY_SCAN_MODE == "live"
    print(f"\n🍔 MIDDAY SECOND LOOK ({'LIVE' if live else 'SHADOW — no orders'}) - "
          f"{datetime.now().strftime('%H:%M')}")
    print("=" * 50)

    try:
        existing_symbols = [p.symbol for p in api.list_positions()]
    except Exception as e:
        print(f"⚠️ MIDDAY: could not read positions ({e}) — skipping.")
        return

    slots = MAX_POSITIONS - len(existing_symbols)
    if slots <= 0:
        print("⏭️ MIDDAY: no open slots — skipping.")
        return
    if is_daily_loss_limit_hit():
        print("⏭️ MIDDAY: daily loss limit hit — skipping.")
        return

    vix = get_vix()
    if vix is not None and vix > VIX_EXTREME_THRESHOLD:
        print(f"⏭️ MIDDAY: VIX extreme ({vix:.1f}) — skipping.")
        return
    vix_mult  = VIX_RISK_MULTIPLIER if (vix is not None and vix > VIX_ELEVATED_THRESHOLD) else 1.0
    risk_mult = get_risk_multiplier() * vix_mult

    try:
        research_result = research_stocks(previously_held=[])
    except Exception as e:
        print(f"⚠️ MIDDAY: research failed ({e}) — skipping.")
        return

    top_symbols       = research_result.get("symbols", []) or []
    conviction_scores = research_result.get("conviction_scores", {}) or {}
    # yesterdays_exits holds what was sold TODAY (reset each morning) — don't buy back a
    # stock the bot just got out of a couple of hours ago.
    sold_today = set(yesterdays_exits)
    if sold_today:
        print(f"   Skipping stocks sold earlier today: {sorted(sold_today)}")
    picks = [s for s in top_symbols if s not in existing_symbols and s not in sold_today][:slots]

    if not live:
        prices = {}
        for s in picks:
            try:
                prices[s] = float(api.get_latest_trade(s).price)
            except Exception:
                prices[s] = None
        _append_midday_shadow({
            "time":        datetime.now().isoformat(),
            "held":        existing_symbols,
            "regime":      research_result.get("market_regime"),
            "would_buy":   picks,
            "prices":      prices,
            "conviction":  {s: conviction_scores.get(s) for s in picks},
            "vix":         vix,
        })
        print(f"👻 MIDDAY SHADOW: would buy {picks if picks else 'nothing'} — logged, no orders placed.")
        return

    if not picks:
        print("🛑 MIDDAY: no qualifying picks — sitting tight.")
        return

    trailing_stops.update(research_result.get("trailing_stops", {}))
    profit_ceilings.update(research_result.get("profit_ceilings", {}))
    nq_pct = get_nq_futures_pct()
    placed = execute_trades(picks, conviction_scores=conviction_scores,
                            risk_multiplier=risk_mult) or []
    now = datetime.now()
    for symbol in placed:
        entry_times[symbol] = now
        entry_dates[symbol] = now.date()
        c = conviction_scores.get(symbol)
        entry_context[symbol] = {
            "entry_time":     now.isoformat(),
            "entry_date":     now.date().isoformat(),
            "nq_futures_pct": nq_pct,
            "vix":            vix,
            "conviction":     float(c) if c is not None else None,
            "session":        "midday",
        }
        entry_context[symbol].update(get_chase_context(symbol))
    save_position_state()
    if placed:
        wait_for_fills(placed)
        sync_positions_from_alpaca()
        todays_symbols = list(dict.fromkeys(list(todays_symbols) + placed))
    print(f"✅ MIDDAY COMPLETE — bought: {placed if placed else 'nothing'}")


def run_intraday_check():
    if not is_market_hours():
        return

    if todays_symbols and is_daily_loss_limit_hit():
        print("🛑 Daily loss limit active — monitoring only, no new buys.")

    sync_positions_from_alpaca()

    if not todays_symbols:
        return

    now_str = datetime.now().strftime("%H:%M")
    print(f"\n🔄 INTRADAY CHECK - {now_str}")
    print("=" * 50)
    for symbol in list(todays_symbols):
        check_position(symbol)


def run_closing_check():
    global todays_symbols, high_water_marks, entry_times
    global consecutive_loss_days, daily_start_value, yesterdays_exits

    sync_positions_from_alpaca()

    print("\n🌆 CLOSING CHECK - 2:45 PM")
    print("=" * 50)

    if todays_symbols:
        # at_close=True activates the Friday-close rule below
        for symbol in list(todays_symbols):
            check_position(symbol, at_close=True)
    else:
        print("⚠️ No positions to monitor at close.")

    _update_loss_streak()

    if trailing_stops:
        save_calibration_cache(trailing_stops, profit_ceilings)

    print(f"🔄 Re-entry candidates saved for tomorrow: {yesterdays_exits}")

    reconcile_untracked_exits()

    exit_summary     = build_exit_reason_summary()
    win_loss_summary = build_win_loss_summary()
    context_summary  = build_entry_context_summary()

    if exit_summary:
        print(f"\n{exit_summary}")
    if win_loss_summary:
        print(f"\n{win_loss_summary}")
    if context_summary:
        print(f"\n{context_summary}")

    record_parts = [t for t in (exit_summary, win_loss_summary, context_summary) if t]
    if record_parts:
        append_daily_record("\n\n".join(record_parts))

    # NOTE: entry_dates / low_water_marks / high_water_marks / effective_trailing_stops
    # are intentionally NOT reset here — they need to persist across days for the
    # time-limit exit, MAE tracking, and true peak-based trailing stop to work on
    # multi-day holds. Only entry_times (grace period, genuinely intraday-only) resets.
    todays_symbols   = []
    entry_times      = {}


def _update_loss_streak():
    global consecutive_loss_days, daily_start_value, loss_streak_last_date
    today = datetime.now().date().isoformat()
    if loss_streak_last_date == today:
        print("ℹ️ Loss streak already updated today — skipping (restart-safe).")
        return
    try:
        account       = api.get_account()
        if daily_start_value <= 0:
            daily_start_value = _day_start_from_account(account)
        closing_value = float(account.portfolio_value)
        daily_pnl_pct = ((closing_value - daily_start_value) / daily_start_value) * 100

        if daily_pnl_pct < 0:
            consecutive_loss_days += 1
            print(f"📉 Day closed down {daily_pnl_pct:.2f}% — "
                  f"consecutive losing days: {consecutive_loss_days}")
            if consecutive_loss_days >= COOLOFF_LOSS_DAYS:
                print(f"⚠️ {COOLOFF_LOSS_DAYS}+ consecutive losing days — "
                      f"cool-off active tomorrow (position sizes at 50%)")
        else:
            if consecutive_loss_days > 0:
                print(f"✅ Day closed up {daily_pnl_pct:.2f}% — "
                      f"resetting consecutive loss streak (was {consecutive_loss_days})")
            consecutive_loss_days = 0

        loss_streak_last_date = today
        save_position_state()

    except Exception as e:
        print(f"⚠️ Could not update loss streak: {e}")


def check_position(symbol, at_close=False):
    global high_water_marks, low_water_marks, todays_symbols, trailing_stops
    global effective_trailing_stops, entry_times, entry_dates, yesterdays_exits, profit_ceilings
    global last_signal_confirmation

    position = monitor_position(symbol)
    if not position:
        print(f"ℹ️ No open position found for {symbol}.")
        return

    current_price = position.get("current_price", 0)
    entry_price   = position.get("entry_price", 0)
    pnl           = position.get("profit_loss_pct", 0)

    if symbol not in high_water_marks or current_price > high_water_marks[symbol]:
        high_water_marks[symbol] = current_price
    if symbol not in low_water_marks or current_price < low_water_marks[symbol]:
        low_water_marks[symbol] = current_price

    peak_price          = high_water_marks[symbol]
    drop_from_peak_pct  = ((current_price - peak_price) / peak_price) * 100
    grace_active        = is_in_grace_period(symbol)

    # ---- CONVICTION-BASED TRAILING STOP ----
    # Only tighten/loosen when intraday signals actually CHANGE state from the last check —
    # not on every 5-min poll, even if the signal comes back the same. Recomputing fresh
    # from base_stop_pct every poll was causing the stop to whipsaw back and forth on
    # noisy signal reads even when nothing had really changed. Falls back to the fixed
    # calibrated stop if research_agent.check_signal_confirmation isn't available.
    base_stop_pct      = get_trailing_stop(symbol)
    confirmation       = get_signal_confirmation(symbol)
    prior_confirmation = last_signal_confirmation.get(symbol)

    if confirmation != prior_confirmation:
        if confirmation is True:
            trailing_stop_pct = min(max(base_stop_pct * TRAILING_STOP_LOOSEN_FACTOR, TRAILING_STOP_MIN_PCT),
                                    TRAILING_STOP_MAX_PCT)
            conviction_label = " [signals CONFIRM — stop loosened]"
        elif confirmation is False:
            # Both floor AND ceiling applied here now — previously this branch only had
            # a floor, so a high-base stock (e.g. IREN's 8.0% calibrated base) could
            # produce a "tightened" number (8.0*0.6=4.8) actually WIDER than the capped
            # "loosened" number (min(8.0*1.15, 4.0)=4.0) — the exact inversion caught
            # live on Aug 11 (IREN went 4.00% loosened -> 4.80% "tightened"). Clamping
            # both branches to the same [MIN,MAX] range guarantees tighten <= loosen
            # for any base_stop_pct, since 0.6x < 1.15x always and clamp() is monotonic.
            trailing_stop_pct = min(max(base_stop_pct * TRAILING_STOP_TIGHTEN_FACTOR, TRAILING_STOP_MIN_PCT),
                                    TRAILING_STOP_MAX_PCT)
            conviction_label = " [signals DETERIORATING — stop tightened]"
        else:
            trailing_stop_pct = base_stop_pct
            conviction_label = ""
        effective_trailing_stops[symbol] = trailing_stop_pct
        last_signal_confirmation[symbol] = confirmation
    else:
        # No change since last check — hold steady rather than re-deriving from
        # base_stop_pct again (that repeated re-derivation was the whipsaw).
        trailing_stop_pct = effective_trailing_stops.get(symbol, base_stop_pct)
        conviction_label  = " [signals unchanged — stop held]" if symbol in last_signal_confirmation else ""

    profit_ceiling = get_profit_ceiling(symbol)

    grace_label = f" [GRACE {GRACE_PERIOD_MINUTES}min active]" if grace_active else ""
    print(f"📈 {symbol} | Current: ${current_price:.2f} | Entry: ${entry_price:.2f} | Peak: ${peak_price:.2f}")
    print(f"   P&L: {pnl:.2f}% | Drop from peak: {drop_from_peak_pct:.2f}% | "
          f"Trailing stop: {trailing_stop_pct:.2f}% | Profit ceiling: {profit_ceiling:.2f}%"
          f"{conviction_label}{grace_label}")

    def _exit(reason_label):
        # Same "does it still exist" check as before, but keeps the position object so the
        # share count is available for dollar P&L (read BEFORE the position is closed).
        qty = None
        try:
            pos = api.get_position(symbol)
            still_open = True
        except Exception:
            pos, still_open = None, False

        if not still_open:
            print(f"ℹ️ {symbol} already closed in Alpaca — skipping exit call")
        else:
            try:
                qty = float(pos.qty)
            except Exception:
                qty = None
            # exit_trade() now reports whether the shares are actually gone. On Dec 11 a
            # failed MOD sale was still logged as a TIME_LIMIT exit and its tracking wiped,
            # so the record book showed a trade that never closed. If the exit failed,
            # exit_agent has already put the broker stop back — keep every bit of state
            # and let the next 5-min check try again.
            if not exit_trade(symbol):
                print(f"⚠️ {symbol} exit ({reason_label}) did not complete — still holding, "
                      f"state kept, will retry next check")
                return

        log_mae_mfe(
            symbol=symbol,
            entry_price=entry_price,
            low_price=low_water_marks.get(symbol, entry_price),
            high_price=peak_price,
            exit_price=current_price,
            exit_reason=reason_label,
            qty=qty,
            entry_ctx=entry_context.get(symbol),
        )

        if symbol in todays_symbols:
            todays_symbols.remove(symbol)
        trailing_stops.pop(symbol, None)
        effective_trailing_stops.pop(symbol, None)
        profit_ceilings.pop(symbol, None)
        last_signal_confirmation.pop(symbol, None)
        entry_times.pop(symbol, None)
        entry_dates.pop(symbol, None)
        high_water_marks.pop(symbol, None)
        low_water_marks.pop(symbol, None)
        entry_context.pop(symbol, None)

        if symbol not in yesterdays_exits:
            yesterdays_exits.append(symbol)

        save_position_state()

    if pnl >= profit_ceiling:
        print(f"💰 PROFIT CEILING HIT! {symbol} +{pnl:.2f}% (ceiling: {profit_ceiling:.2f}%)")
        _exit("HARD_CEILING")
        return

    if pnl <= -STOP_LOSS_PCT:
        print(f"🚨 STOP LOSS TRIGGERED! {symbol} {pnl:.2f}%")
        _exit("STOP_LOSS")
        return

    # Profit lock — not blocked by the grace period: once a trade has really been up 4%,
    # falling back to +2% is a real giveback, not entry noise.
    if PROFIT_LOCK_ENABLED and entry_price > 0:
        peak_pnl = ((peak_price - entry_price) / entry_price) * 100
        if peak_pnl >= PROFIT_LOCK_TRIGGER_PCT:
            lock_price = entry_price * (1 + PROFIT_LOCK_STOP_PCT / 100)
            if pnl <= PROFIT_LOCK_STOP_PCT:
                print(f"🔒 PROFIT LOCK TRIGGERED! {symbol} peaked +{peak_pnl:.2f}%, back to "
                      f"{pnl:+.2f}% — taking the locked gain")
                _exit("PROFIT_LOCK")
                return
            print(f"   🔒 Profit lock active (peak +{peak_pnl:.2f}%) — floor +{PROFIT_LOCK_STOP_PCT:.1f}% "
                  f"(${lock_price:.2f})")
            raise_broker_stop_to(symbol, lock_price)

    trading_days_held = count_trading_days_held(symbol)
    if trading_days_held >= TIME_LIMIT_TRADING_DAYS and pnl < TIME_LIMIT_PNL_THRESHOLD:
        print(f"⏱️ TIME LIMIT HIT! {symbol} held {trading_days_held} trading days at "
              f"{pnl:.2f}% P&L (threshold: {TIME_LIMIT_PNL_THRESHOLD}%) — freeing up capital")
        _exit("TIME_LIMIT")
        return

    if at_close and datetime.now().weekday() == 4 and pnl < FRIDAY_CLOSE_PNL_THRESHOLD:
        print(f"📅 FRIDAY CLOSE RULE! {symbol} at {pnl:.2f}% P&L "
              f"(<{FRIDAY_CLOSE_PNL_THRESHOLD}%) — exiting before weekend gap risk")
        _exit("FRIDAY_CLOSE")
        return

    if (not grace_active
            and peak_price > entry_price
            and drop_from_peak_pct <= -trailing_stop_pct):
        print(f"🛡️ TRAILING STOP TRIGGERED! {symbol} locked in {pnl:.2f}% "
              f"(down {abs(drop_from_peak_pct):.2f}% from peak ${peak_price:.2f}, "
              f"stop was {trailing_stop_pct:.2f}%)")
        _exit("TRAILING_STOP")
        return

    print(f"⏳ Holding {symbol}. P&L within range.")
    save_position_state()


# ---- WEEKLY REVIEW (Dec 14 2026) ----
# Read-only report, Fridays after the close. Printed into the Railway logs (where Claude
# reads it in a session) and appended to weekly_review.log on the data volume.
WEEKLY_REVIEW_FILE = os.path.join(DATA_DIR, "weekly_review.log")
WEEKLY_REVIEW_TIME = os.getenv("WEEKLY_REVIEW_TIME", "15:15")   # Central, after the 3:00 close


def run_weekly_review():
    try:
        from weekly_review import build_weekly_review
        report = build_weekly_review(api, MAE_MFE_LOG_FILE)
    except Exception as e:
        print(f"⚠️ WEEKLY REVIEW failed: {e}")
        return
    print("\n" + report)
    try:
        with open(WEEKLY_REVIEW_FILE, "a") as f:
            f.write(report + "\n\n")
    except Exception as e:
        print(f"⚠️ WEEKLY REVIEW: could not save to {WEEKLY_REVIEW_FILE}: {e}")


# ---- SCHEDULE ----
load_position_state()

schedule.every().friday.at(WEEKLY_REVIEW_TIME).do(run_weekly_review)

for day in ["monday", "tuesday", "wednesday", "thursday", "friday"]:
    getattr(schedule.every(), day).at("08:35").do(run_morning_session)

for day in ["monday", "tuesday", "wednesday", "thursday", "friday"]:
    getattr(schedule.every(), day).at("14:45").do(run_closing_check)

for day in ["monday", "tuesday", "wednesday", "thursday"]:
    getattr(schedule.every(), day).at(MIDDAY_SCAN_TIME).do(run_midday_scan)

# Wide-scan shadow (Dec 15 2026): runs in its own thread after the morning session so it
# never delays real buys or blocks the 5-minute position checks. Logging only.
def _start_wide_scan_shadow():
    threading.Thread(target=run_wide_scan_shadow, daemon=True).start()

if WIDE_SCAN_MODE == "shadow":
    for day in ["monday", "tuesday", "wednesday", "thursday"]:
        getattr(schedule.every(), day).at("08:50").do(_start_wide_scan_shadow)

schedule.every(5).minutes.do(run_intraday_check)

print("⏰ SCHEDULER RUNNING")
print("🌅 Morning session: 8:35 AM Central (calibration loaded from cache if fresh, VIX-adjusted sizing)")
print("🔄 Intraday checks: every 5 min during market hours (silent when no positions)")
print("🌆 Closing check: 2:45 PM Central (saves calibration cache, applies Friday-close rule)")
print(f"🛡️  Stop Loss: -{STOP_LOSS_PCT}% (widened from 2% per MAE research, always active)")
print(f"⏸️  Grace period: {GRACE_PERIOD_MINUTES} min after entry (trailing stop suppressed)")
print(f"📉 Trailing Stop: per-stock calibrated, conviction-adjusted "
      f"(default fallback: {TRAILING_STOP_PCT_DEFAULT}%)")
print(f"💰 Profit Ceiling: per-stock calibrated from MFE (fallback: +{HARD_PROFIT_CEILING}%)")
print(f"⏱️  Time limit: {TIME_LIMIT_TRADING_DAYS}+ trading days under {TIME_LIMIT_PNL_THRESHOLD}% P&L -> exit")
print(f"📅 Friday close rule: under {FRIDAY_CLOSE_PNL_THRESHOLD}% P&L at Friday close -> exit")
print(f"🚫 Friday buys: {'OFF (no new buys on Fridays)' if NO_FRIDAY_BUYS else 'ON'}")
print(f"🍔 Midday second look: {MIDDAY_SCAN_TIME} Central Mon-Thu — mode: {MIDDAY_SCAN_MODE.upper()}")
print(f"🌐 Wide market scan: mode {WIDE_SCAN_MODE.upper()}"
      + (" — logs what it would buy at 8:50 AM Mon-Thu, no orders" if WIDE_SCAN_MODE == "shadow" else ""))
print(f"🌪️  VIX check: >{VIX_ELEVATED_THRESHOLD} reduces size to {VIX_RISK_MULTIPLIER*100:.0f}%, "
      f">{VIX_EXTREME_THRESHOLD} sits out entirely")
print(f"🛑 Daily loss limit: -{DAILY_LOSS_LIMIT_PCT}% (pauses new trades if hit)")
print(f"❄️  Cool-off: after {COOLOFF_LOSS_DAYS} consecutive losing days (position sizes at 50%)")
print(f"📈 Options trading: {'ENABLED' if ENABLE_OPTIONS else 'DISABLED (flip ENABLE_OPTIONS to True when ready)'}")

while True:
    schedule.run_pending()
    time.sleep(30)
