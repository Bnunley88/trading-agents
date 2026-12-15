import os
import re
import json
import yfinance as yf
import requests
from openai import OpenAI
from dotenv import load_dotenv
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from backtest import calibrate_trailing_stop, TRAILING_STOP_PCT

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
NEWS_API_KEY      = os.getenv("NEWS_API_KEY")
FINNHUB_API_KEY   = os.getenv("FINNHUB_API_KEY")
ALPACA_API_KEY    = os.getenv("ALPACA_API_KEY")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

MIN_MARKET_CAP = 10_000_000_000

# ---- QUALITY FILTERS ----
MIN_CONVICTION_SCORE = 0.5   # raised back from 0.25 now that the backtest f-string bug is fixed
MIN_TRAILING_STOP    = 2.5
# A strong-enough Sharpe overrides the "choppy" rejection below — a stock that wants a
# tight stop isn't necessarily unreliable, it can just mean it reverses fast and cleanly.
# Set meaningfully above MIN_SHARPE (0.3) so this only kicks in for genuinely strong
# cases, not just anything that clears the base bar. UNH (0.665 Sharpe) was the case
# that prompted this — it was rejected purely for a tight stop despite the best Sharpe
# in its batch.
CHOPPY_OVERRIDE_SHARPE = 0.5
EARNINGS_BLOCK_DAYS  = 5
DOWNTREND_BLOCK_PCT  = 15.0

# MIN_SHARPE is a hard filter, not just a ranking input: stocks need positive avg P&L
# AND a consistent Sharpe to pass. NOTE: this only takes effect once backtest.py's
# calibrate_trailing_stop() returns a 4th value (sharpe) — see unpack_calibration() below.
# Until then this filter is a safe no-op (sharpe reads as None and is skipped).
MIN_SHARPE = 0.3

# ---- SHORT-SIDE FILTERS (new — mirrors the long-side filters above, inverted) ----
# A stock qualifies as a short candidate if the LONG backtest shows it consistently
# losing money — negative avg P&L AND a consistently negative (not just noisy) Sharpe.
# Deliberately symmetric with MIN_CONVICTION_SCORE/MIN_SHARPE so the bar for "confident
# this is weak" matches the bar for "confident this is strong" on the long side.
MIN_SHORT_CONVICTION = -0.5
MIN_SHORT_SHARPE     = -0.3

# Fallback profit ceiling when calibration doesn't return one — matches scheduler.py's
# HARD_PROFIT_CEILING fallback, keep these in sync if you change either.
DEFAULT_PROFIT_CEILING = 3.0

# ---- VOLUME CONFIRMATION ----
MIN_VOLUME_RATIO     = 1.3
VOLUME_FILTER_ENABLED = True

# ---- SECTOR DIVERSIFICATION ----
MAX_SAME_SECTOR = 1

# ---- UNUSUAL OPTIONS THRESHOLDS (function kept, no longer called — see feature reduction below) ----
UNUSUAL_OPTIONS_VOLUME_RATIO = 2.0   # call volume > 2x open interest = unusual
UNUSUAL_OPTIONS_MIN_VOLUME   = 500   # ignore very low volume contracts

# ---- SHORT INTEREST THRESHOLD ----
HIGH_SHORT_INTEREST_PCT = 10.0  # >10% short float = squeeze potential

# ---- MULTI-TIMEFRAME MOMENTUM (replaces single 5-day momentum) ----
# Same weighted 1m+3m+6m pattern as the #1 QuantConnect Dual Momentum strategy (Sharpe 5.02).
MOMENTUM_LOOKBACK_1M = 21   # ~1 trading month
MOMENTUM_LOOKBACK_3M = 63   # ~3 trading months
MOMENTUM_LOOKBACK_6M = 126  # ~6 trading months
MOMENTUM_WEIGHT_1M   = 1.0
MOMENTUM_WEIGHT_3M   = 1.0
MOMENTUM_WEIGHT_6M   = 1.0

# ---- NQ FUTURES PRE-MARKET CHECK ----
NQ_STRONG_NEGATIVE_PCT = -0.5   # below this, treat as a strongly negative leading indicator

# ---- ALPHA DECAY MONITORING ----
ALPHA_DECAY_LOG_FILE       = os.path.join(os.getenv("DATA_DIR", "."), "alpha_decay_log.json")
ALPHA_DECAY_DROP_THRESHOLD = 0.3   # Sharpe drop vs ~1wk ago that counts as meaningful decay

# ---- SECTOR ETF MAP for relative strength ----
SECTOR_ETF_MAP = {
    "Technology": "XLK",
    "Finance":    "XLF",
    "Healthcare": "XLV",
    "Consumer":   "XLY",
    "Industrial": "XLI",
    "Energy":     "XLE",
    "Cloud":      "IGV",
    "Automotive": "XLY",
    "Crypto":     "BITQ",
    "Unknown":    "SPY",
}

# ---- HIGH CONVICTION ANCHOR LIST ----
HIGH_CONVICTION_ANCHORS = [
    "ARM",   # +2.43%
    "HOOD",  # +2.43%
    "DASH",  # +2.73%
    "SHOP",  # +2.34%
    "JPM",   # +2.18%
    "UNH",   # +1.95%
    "GS",    # +1.54%
    "SNOW",  # +1.52%
    "CAT",   # +1.44%
    "META",  # +1.73%
    "JNJ",   # +1.45%
    "NOW",   # +1.02%
]

SECTOR_MAP = {
    "ARM": "Technology", "NVDA": "Technology", "AMD": "Technology",
    "MSFT": "Technology", "AAPL": "Technology", "GOOGL": "Technology",
    "META": "Technology", "NOW": "Technology", "CRM": "Technology",
    "SHOP": "Technology", "ORCL": "Technology", "AVGO": "Technology",
    "MU": "Technology", "SMCI": "Technology", "PLTR": "Technology",
    "HOOD": "Finance", "GS": "Finance", "JPM": "Finance",
    "V": "Finance", "MA": "Finance", "PYPL": "Finance", "COIN": "Finance",
    "BAC": "Finance", "T": "Finance",
    "UNH": "Healthcare", "JNJ": "Healthcare", "LLY": "Healthcare",
    "SNOW": "Cloud", "DASH": "Consumer", "CAT": "Industrial",
    "TSLA": "Automotive", "RIVN": "Automotive",
    "XOM": "Energy", "CVX": "Energy",
    "AMZN": "Consumer", "WMT": "Consumer", "HD": "Consumer",
    "MARA": "Crypto",
}

FALLBACK_WATCHLIST = [
    "AAPL", "MSFT", "NVDA", "META", "TSLA", "AMZN", "GOOGL",
    "AMD", "AVGO", "MU", "CRM", "ORCL", "NOW", "UBER", "SHOP",
    "PLTR", "COIN", "ARM", "SMCI", "NFLX",
    "JPM", "V", "MA", "GS", "PYPL",
    "UNH", "LLY", "JNJ",
    "XOM", "CVX",
    "BA", "CAT", "HD", "WMT", "NKE", "DIS", "DASH", "SNOW",
    "MARA", "HOOD"
]


# ---- WIDE MARKET SCAN (Dec 15 2026) ----
# The old watchlist was Alpaca's 50 most-active names, cut to ~8 by the market-cap floor,
# plus the 12 anchors (~20 stocks total). On down days the downtrend filter alone killed
# more than half of that, leaving 1-3 names for GPT-4o. The wide scan casts a real net:
# every tradable US stock -> basic gates (price, dollar volume, not already 15%+ off its
# high) -> ranked by 1-week + 1-month momentum vs SPY -> market-cap floor -> top N,
# then the SAME filters as before. Railway variable WIDE_SCAN_MODE:
#   off    = old most-actives list only
#   shadow = old list trades; wide scan runs separately after the morning
#            session and only LOGS what it would have picked (no orders)
#   live   = (default, Ben chose live Dec 15) wide scan feeds the morning + midday research; old list is the fallback
WIDE_SCAN_MODE           = os.getenv("WIDE_SCAN_MODE", "live").strip().lower()
WIDE_SCAN_TOP_N          = int(os.getenv("WIDE_SCAN_TOP_N", "50"))
WIDE_SCAN_MIN_PRICE      = 10.0
WIDE_SCAN_MIN_DOLLAR_VOL = 50_000_000      # 20-day average daily $ volume
WIDE_SCAN_CAP_CHECK_POOL = 150             # how many top-ranked names get a market-cap check
WIDE_SCAN_SHADOW_LOG_FILE = os.path.join(os.getenv("DATA_DIR", "."), "wide_scan_shadow_log.json")
WIDE_SCAN_EXCHANGES      = ("NYSE", "NASDAQ", "AMEX")   # ARCA/BATS left out — almost all ETFs
_FUND_NAME_RE = re.compile(
    r"\b(ETF|ETN|ETFs|Fund|ProShares|Direxion|iShares|SPDR|Invesco QQQ|Leveraged|Inverse|"
    r"2X|3X|-1X|-2X|-3X|Bull|Bear|Daily Target|YieldMax|Defiance|GraniteShares|T-Rex)\b",
    re.IGNORECASE)


def _alpaca_headers():
    return {"APCA-API-KEY-ID": ALPACA_API_KEY, "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY}


def _get_market_cap(symbol):
    t = yf.Ticker(symbol)
    try:
        cap = t.fast_info.get("marketCap") or t.fast_info.get("market_cap")
        if cap:
            return float(cap)
    except Exception:
        pass
    try:
        return float(t.info.get("marketCap", 0) or 0)
    except Exception:
        return 0.0


def get_wide_scan_watchlist(top_n=WIDE_SCAN_TOP_N):
    """Scan the whole US market and return the top_n names by momentum vs SPY.
    Returns None on any failure so the caller can fall back to the old list."""
    try:
        started = datetime.now()
        base = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets").rstrip("/")
        if base.endswith("/v2"):
            base = base[:-3]
        assets = requests.get(f"{base}/v2/assets", headers=_alpaca_headers(),
                              params={"status": "active", "asset_class": "us_equity"},
                              timeout=30).json()
        symbols = [a["symbol"] for a in assets
                   if a.get("tradable") and a.get("exchange") in WIDE_SCAN_EXCHANGES
                   and "." not in a["symbol"] and "/" not in a["symbol"]
                   and not _FUND_NAME_RE.search(a.get("name") or "")]
        if len(symbols) < 1000:
            print(f"⚠️ WIDE SCAN: only {len(symbols)} tradable symbols returned — not trusting it")
            return None

        # Daily bars, ~2 months back, consolidated (SIP) feed. End 20 min ago so the free
        # data plan's 15-minute delay rule never rejects the request.
        end   = (datetime.now(timezone.utc) - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")
        start = (datetime.now(timezone.utc) - timedelta(days=50)).strftime("%Y-%m-%d")
        bars  = {}
        request_syms = symbols + ["SPY"]
        for i in range(0, len(request_syms), 1000):
            chunk, page = request_syms[i:i + 1000], None
            while True:
                params = {"symbols": ",".join(chunk), "timeframe": "1Day", "start": start,
                          "end": end, "feed": "sip", "limit": 10000, "adjustment": "all"}
                if page:
                    params["page_token"] = page
                resp = requests.get("https://data.alpaca.markets/v2/stocks/bars",
                                    headers=_alpaca_headers(), params=params, timeout=60).json()
                if "bars" not in resp:
                    print(f"⚠️ WIDE SCAN: bars request failed ({str(resp)[:150]})")
                    return None
                for sym, b in (resp.get("bars") or {}).items():
                    bars.setdefault(sym, []).extend(b)
                page = resp.get("next_page_token")
                if not page:
                    break

        spy = bars.get("SPY", [])
        if len(spy) < 22:
            print("⚠️ WIDE SCAN: not enough SPY history — skipping")
            return None
        spy_5d  = spy[-1]["c"] / spy[-6]["c"] - 1
        spy_20d = spy[-1]["c"] / spy[-21]["c"] - 1

        ranked, liquid = [], 0
        for sym in symbols:
            b = bars.get(sym, [])
            if len(b) < 22:
                continue
            close = b[-1]["c"]
            if close < WIDE_SCAN_MIN_PRICE:
                continue
            avg_dollar_vol = sum(x["c"] * x["v"] for x in b[-20:]) / 20
            if avg_dollar_vol < WIDE_SCAN_MIN_DOLLAR_VOL:
                continue
            liquid += 1
            # Same math as check_downtrend(): close vs highest close of the last ~month.
            high_close = max(x["c"] for x in b[-21:])
            if (high_close - close) / high_close * 100 >= DOWNTREND_BLOCK_PCT:
                continue
            rel_5d  = (close / b[-6]["c"] - 1) - spy_5d
            rel_20d = (close / b[-21]["c"] - 1) - spy_20d
            ranked.append((0.5 * rel_5d + 0.5 * rel_20d, sym, rel_5d, rel_20d))

        ranked.sort(reverse=True)
        pool = ranked[:WIDE_SCAN_CAP_CHECK_POOL]

        caps = {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(_get_market_cap, sym): sym for _, sym, _, _ in pool}
            for f in as_completed(futs):
                try:
                    caps[futs[f]] = f.result()
                except Exception:
                    caps[futs[f]] = 0.0

        picks = [r for r in pool if caps.get(r[1], 0) >= MIN_MARKET_CAP][:top_n]
        secs = (datetime.now() - started).total_seconds()
        print(f"🌐 WIDE SCAN: {len(symbols)} stocks scanned → {liquid} liquid → "
              f"{len(ranked)} not in a downtrend → top {len(picks)} by momentum vs SPY "
              f"(market cap ≥ ${MIN_MARKET_CAP/1e9:.0f}B) in {secs:.0f}s")
        print("🌐 WIDE SCAN top 10: " + ", ".join(
            f"{sym} (1w {r5*100:+.1f}%, 1m {r20*100:+.1f}% vs SPY)" for _, sym, r5, r20 in picks[:10]))
        return [sym for _, sym, _, _ in picks] or None
    except Exception as e:
        print(f"⚠️ WIDE SCAN failed ({e}) — falling back to the most-actives list")
        return None


def _with_anchors(symbols):
    combined = list(symbols)
    for symbol in HIGH_CONVICTION_ANCHORS:
        if symbol not in combined:
            combined.append(symbol)
    return combined


def get_research_watchlist():
    """Watchlist for the long-side research: wide scan when WIDE_SCAN_MODE=live,
    otherwise (or if the scan fails) the original most-actives + anchors list."""
    if WIDE_SCAN_MODE == "live":
        wide = get_wide_scan_watchlist()
        if wide:
            combined = _with_anchors(wide)
            print(f"📋 Wide-scan watchlist ({len(combined)} stocks): {combined}")
            return combined
    return get_dynamic_watchlist(top_n=20)


def run_wide_scan_shadow():
    """WIDE_SCAN_MODE=shadow only: run the full research pipeline on the wide-scan list
    and log what it WOULD pick. Never places orders and never touches the live state."""
    if WIDE_SCAN_MODE != "shadow":
        return
    print("\n👻 WIDE SCAN SHADOW — research on the wide list, logging only, no orders")
    try:
        wide = get_wide_scan_watchlist()
        if not wide:
            print("👻 WIDE SCAN SHADOW: scan returned nothing — skipped")
            return
        watchlist = _with_anchors(wide)
        result = research_stocks(previously_held=[], watchlist_override=watchlist, shadow=True)
        picks  = result.get("symbols", [])
        entry = {
            "date":              datetime.now().strftime("%Y-%m-%d"),
            "time":              datetime.now().strftime("%H:%M"),
            "pool_size":         len(watchlist),
            "wide_scan_top":     wide,
            "passed_filters":    result.get("passed_filters", []),
            "would_buy":         picks,
            "conviction_scores": result.get("conviction_scores", {}),
        }
        try:
            log = []
            if os.path.exists(WIDE_SCAN_SHADOW_LOG_FILE):
                with open(WIDE_SCAN_SHADOW_LOG_FILE) as f:
                    log = json.load(f)
            log.append(entry)
            with open(WIDE_SCAN_SHADOW_LOG_FILE, "w") as f:
                json.dump(log[-120:], f, indent=2)
        except Exception as e:
            print(f"⚠️ WIDE SCAN SHADOW: could not write log ({e})")
        print(f"👻 WIDE SCAN SHADOW: pool {len(watchlist)} → passed filters "
              f"{len(entry['passed_filters'])} {entry['passed_filters']} → would buy "
              f"{picks if picks else 'nothing'} — logged, no orders placed")
    except Exception as e:
        print(f"⚠️ WIDE SCAN SHADOW failed ({e}) — live trading unaffected")


def get_dynamic_watchlist(top_n=20):
    screener_stocks = []
    try:
        url = "https://data.alpaca.markets/v1beta1/screener/stocks/most-actives"
        headers = {
            "APCA-API-KEY-ID": ALPACA_API_KEY,
            "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY
        }
        params   = {"top": 50, "by": "volume"}
        response = requests.get(url, headers=headers, params=params, timeout=10)
        data     = response.json()

        candidates = data.get("most_actives", [])
        for stock in candidates:
            symbol = stock.get("symbol", "")
            if not symbol or "." in symbol:
                continue
            try:
                info       = yf.Ticker(symbol).info
                market_cap = info.get("marketCap", 0) or 0
                if market_cap >= MIN_MARKET_CAP:
                    screener_stocks.append(symbol)
                if len(screener_stocks) >= top_n:
                    break
            except:
                continue

        if screener_stocks:
            print(f"📋 Alpaca screener: {len(screener_stocks)} stocks — {screener_stocks}")
        else:
            print("⚠️ Alpaca screener returned no results.")

    except Exception as e:
        print(f"⚠️ Alpaca screener failed ({e})")

    combined = list(screener_stocks)
    for symbol in HIGH_CONVICTION_ANCHORS:
        if symbol not in combined:
            combined.append(symbol)

    if not combined:
        print("⚠️ Using full fallback watchlist.")
        return FALLBACK_WATCHLIST

    print(f"📋 Blended watchlist ({len(combined)} stocks): {combined}")
    return combined


def check_earnings_block(symbol):
    try:
        ticker    = yf.Ticker(symbol)
        calendar  = ticker.calendar
        if calendar is None or calendar.empty:
            return False, None
        earnings_date = calendar.iloc[0]["Earnings Date"]
        if isinstance(earnings_date, list):
            earnings_date = earnings_date[0]
        days_until = (earnings_date - datetime.now()).days
        if 0 <= days_until <= EARNINGS_BLOCK_DAYS:
            return True, days_until
        return False, days_until
    except:
        return False, None


def check_downtrend(symbol):
    try:
        hist = yf.Ticker(symbol).history(period="30d")
        if hist.empty or len(hist) < 5:
            return False, 0.0
        high_30d  = hist["Close"].max()
        current   = hist["Close"].iloc[-1]
        pct_below = ((high_30d - current) / high_30d) * 100
        if pct_below >= DOWNTREND_BLOCK_PCT:
            return True, round(pct_below, 1)
        return False, round(pct_below, 1)
    except:
        return False, 0.0


def get_vwap(hist):
    try:
        if hist.empty or len(hist) < 5:
            return "N/A", "N/A"
        recent        = hist.tail(5)
        typical_price = (recent["High"] + recent["Low"] + recent["Close"]) / 3
        vwap          = (typical_price * recent["Volume"]).sum() / recent["Volume"].sum()
        current       = hist["Close"].iloc[-1]
        pct_vs_vwap   = round(((current - vwap) / vwap) * 100, 2)
        return round(vwap, 2), pct_vs_vwap
    except:
        return "N/A", "N/A"


def get_macd(hist):
    try:
        if hist.empty or len(hist) < 30:
            return "N/A", "N/A", "N/A"
        close       = hist["Close"]
        ema12       = close.ewm(span=12, adjust=False).mean()
        ema26       = close.ewm(span=26, adjust=False).mean()
        macd_line   = ema12 - ema26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        histogram   = macd_line - signal_line

        macd_val    = round(macd_line.iloc[-1], 3)
        signal_val  = round(signal_line.iloc[-1], 3)

        prev_hist   = histogram.iloc[-2]
        curr_hist   = histogram.iloc[-1]
        if prev_hist < 0 and curr_hist > 0:
            crossover = "🟢 BULLISH CROSSOVER — MACD crossed above signal"
        elif prev_hist > 0 and curr_hist < 0:
            crossover = "🔴 BEARISH CROSSOVER — MACD crossed below signal"
        elif curr_hist > 0:
            crossover = "Bullish momentum (MACD above signal)"
        else:
            crossover = "Bearish momentum (MACD below signal)"

        return macd_val, signal_val, crossover
    except:
        return "N/A", "N/A", "N/A"


# ---- DISABLED (feature reduction, July 2026 upgrade session) ----
# QuantConnect research: going from 6 to 16 signals reduced information gain from 0.107
# to 0.023 — more features added overfitting risk, not accuracy. Bollinger Bands, weekly
# trend, and unusual options were identified as the noisiest of the extra signals.
# Kept here (unused) in case you want to re-enable any of them later.
def get_bollinger_bands(hist, window=20, num_std=2):
    try:
        if hist.empty or len(hist) < window:
            return "N/A", "N/A", "N/A", "N/A"
        close      = hist["Close"]
        sma        = close.rolling(window=window).mean()
        std        = close.rolling(window=window).std()
        upper      = sma + (std * num_std)
        lower      = sma - (std * num_std)
        current    = close.iloc[-1]
        upper_val  = round(upper.iloc[-1], 2)
        lower_val  = round(lower.iloc[-1], 2)
        sma_val    = round(sma.iloc[-1], 2)

        band_width = upper_val - lower_val
        pct_b      = round((current - lower_val) / band_width * 100, 1) if band_width > 0 else 50.0

        if pct_b > 80:
            bb_signal = f"Near upper band ({pct_b}%B) — overbought, caution"
        elif pct_b < 20:
            bb_signal = f"Near lower band ({pct_b}%B) — oversold, potential bounce"
        else:
            bb_signal = f"Middle of bands ({pct_b}%B) — neutral"

        return upper_val, lower_val, sma_val, bb_signal
    except:
        return "N/A", "N/A", "N/A", "N/A"


def get_market_regime():
    """VWAP is now the primary regime signal (weighted above SMA), per r/algotrading
    research: 'VWAP is the most heavily weighted factor' for regime detection."""
    try:
        spy  = yf.Ticker("SPY")
        hist = spy.history(period="30d")
        if hist.empty or len(hist) < 20:
            return "Unknown"

        close       = hist["Close"]
        sma20       = close.rolling(window=20).mean().iloc[-1]
        current     = close.iloc[-1]
        momentum5d  = ((close.iloc[-1] - close.iloc[-5]) / close.iloc[-5]) * 100
        pct_vs_sma  = ((current - sma20) / sma20) * 100
        _, pct_vs_vwap = get_vwap(hist)

        # Fall back to SMA if VWAP is unavailable for some reason
        primary_signal = pct_vs_vwap if pct_vs_vwap != "N/A" else pct_vs_sma

        if primary_signal > 0.5 and momentum5d > 0:
            return (f"TRENDING UP (SPY {primary_signal:+.2f}% vs VWAP, {pct_vs_sma:+.1f}% vs 20d SMA, "
                    f"+{momentum5d:.1f}% 5d momentum) — favor momentum picks")
        elif primary_signal < -0.5 and momentum5d < 0:
            return (f"TRENDING DOWN (SPY {primary_signal:+.2f}% vs VWAP, {pct_vs_sma:+.1f}% vs 20d SMA, "
                    f"{momentum5d:.1f}% 5d momentum) — be selective, reduce exposure")
        else:
            return (f"RANGE-BOUND (SPY {primary_signal:+.2f}% vs VWAP, {pct_vs_sma:+.1f}% vs 20d SMA, "
                    f"{momentum5d:.1f}% 5d momentum) — favor mean reversion picks")
    except:
        return "Unknown"


# ---- DISABLED (feature reduction, July 2026 upgrade session) — see note above get_bollinger_bands ----
def get_weekly_trend(symbol):
    try:
        hist_weekly = yf.Ticker(symbol).history(period="90d", interval="1wk")
        if hist_weekly.empty or len(hist_weekly) < 4:
            return "Weekly data unavailable"
        close       = hist_weekly["Close"]
        momentum_4w = round(((close.iloc[-1] - close.iloc[-4]) / close.iloc[-4]) * 100, 1)
        sma4w       = close.tail(4).mean()
        current     = close.iloc[-1]

        if current > sma4w and momentum_4w > 0:
            return f"Weekly uptrend ({momentum_4w:+.1f}% 4wk) — aligned with daily ✅"
        elif current < sma4w and momentum_4w < 0:
            return f"Weekly downtrend ({momentum_4w:+.1f}% 4wk) — caution ⚠️"
        else:
            return f"Weekly mixed ({momentum_4w:+.1f}% 4wk) — no clear direction"
    except:
        return "Weekly data unavailable"


def get_multi_timeframe_momentum(symbol):
    """Weighted sum of 1mo+3mo+6mo momentum, replacing the old single 5-day window.
    Same pattern used by the #1 QuantConnect Dual Momentum strategy (54.81% return, Sharpe 5.02)."""
    try:
        hist_long = yf.Ticker(symbol).history(period="7mo")
        if hist_long.empty or len(hist_long) < MOMENTUM_LOOKBACK_6M:
            return "N/A", {}

        closes  = hist_long["Close"]
        current = closes.iloc[-1]

        returns = {
            "1m": ((current - closes.iloc[-MOMENTUM_LOOKBACK_1M]) / closes.iloc[-MOMENTUM_LOOKBACK_1M]) * 100,
            "3m": ((current - closes.iloc[-MOMENTUM_LOOKBACK_3M]) / closes.iloc[-MOMENTUM_LOOKBACK_3M]) * 100,
            "6m": ((current - closes.iloc[-MOMENTUM_LOOKBACK_6M]) / closes.iloc[-MOMENTUM_LOOKBACK_6M]) * 100,
        }
        score = (returns["1m"] * MOMENTUM_WEIGHT_1M +
                 returns["3m"] * MOMENTUM_WEIGHT_3M +
                 returns["6m"] * MOMENTUM_WEIGHT_6M)

        return round(score, 2), {k: round(v, 2) for k, v in returns.items()}
    except Exception:
        return "N/A", {}


def get_nq_futures():
    """Nasdaq futures (NQ=F) % change vs the prior session's close — a leading indicator
    for market direction going into the open. Uses the same daily-close math as
    scheduler.get_nq_futures_pct(), so the decision and the record book agree.
    (The old version compared against the first 15-min bar of a 2-day window, which
    measured ~1.5 days of movement and could even flip sign vs the record book.)"""
    try:
        closes = yf.Ticker("NQ=F").history(period="5d", interval="1d")["Close"].dropna()
        if len(closes) < 2:
            return None, "NQ futures data unavailable"
        current = closes.iloc[-1]      # today's session so far (futures trade overnight)
        reference = closes.iloc[-2]    # prior session's close
        pct = ((current - reference) / reference) * 100

        if pct <= NQ_STRONG_NEGATIVE_PCT:
            label = f"🔴 NQ futures {pct:+.2f}% — strongly negative pre-market, leading indicator for a weak open"
        elif pct < 0:
            label = f"🟡 NQ futures {pct:+.2f}% — modestly negative pre-market"
        else:
            label = f"🟢 NQ futures {pct:+.2f}% — positive/flat pre-market"
        return round(pct, 2), label
    except Exception as e:
        return None, f"NQ futures data unavailable ({e})"


# ---- DISABLED (feature reduction, July 2026 upgrade session) — see note above get_bollinger_bands ----
def get_unusual_options(symbol):
    """
    Detects unusual call options activity using yfinance options chain.
    Compares today's call volume to open interest.
    Volume > 2x open interest on near-term expiry = institutional buying signal.
    Uses only yfinance — no new API needed.
    """
    try:
        ticker = yf.Ticker(symbol)
        expirations = ticker.options
        if not expirations:
            return "No options data"

        unusual_flags = []
        for expiry in expirations[:2]:
            chain = ticker.option_chain(expiry)
            calls = chain.calls

            if calls.empty:
                continue

            active_calls = calls[calls["volume"] > UNUSUAL_OPTIONS_MIN_VOLUME]
            if active_calls.empty:
                continue

            for _, row in active_calls.iterrows():
                vol = row.get("volume", 0) or 0
                oi  = row.get("openInterest", 0) or 0
                if oi > 0 and vol / oi >= UNUSUAL_OPTIONS_VOLUME_RATIO:
                    strike = row.get("strike", "?")
                    unusual_flags.append(
                        f"${strike} calls (exp {expiry}): vol={int(vol)}, OI={int(oi)}, "
                        f"ratio={vol/oi:.1f}x"
                    )

        if unusual_flags:
            return f"🔥 UNUSUAL CALL ACTIVITY: {' | '.join(unusual_flags[:2])}"
        return "No unusual options activity"

    except Exception as e:
        return f"Options data unavailable ({e})"


def get_short_interest(ticker_obj):
    """
    Pulls short interest ratio from yfinance.
    High short interest (>10%) + positive momentum = squeeze potential.
    """
    try:
        info         = ticker_obj.info
        short_float  = info.get("shortPercentOfFloat", None)
        short_ratio  = info.get("shortRatio", None)

        if short_float is None:
            return "Short interest data unavailable"

        short_pct = round(short_float * 100, 1)
        ratio_str = f", days-to-cover: {short_ratio:.1f}" if short_ratio else ""

        if short_pct >= HIGH_SHORT_INTEREST_PCT:
            return f"🔥 HIGH SHORT INTEREST: {short_pct}% float shorted{ratio_str} — squeeze potential"
        elif short_pct >= 5.0:
            return f"Moderate short interest: {short_pct}% float shorted{ratio_str}"
        else:
            return f"Low short interest: {short_pct}% float shorted{ratio_str}"
    except:
        return "Short interest data unavailable"


# Cache for sector ETF data — pulled once per session, reused for all stocks
_etf_cache = {}

def get_etf_5d_return(sector_etf):
    """Pull sector ETF 5-day return, cached so we only fetch each ETF once."""
    if sector_etf in _etf_cache:
        return _etf_cache[sector_etf]
    try:
        etf_hist = yf.Ticker(sector_etf).history(period="10d")
        if etf_hist.empty or len(etf_hist) < 6:
            _etf_cache[sector_etf] = None
            return None
        val = ((etf_hist["Close"].iloc[-1] - etf_hist["Close"].iloc[-5]) / etf_hist["Close"].iloc[-5]) * 100
        _etf_cache[sector_etf] = round(val, 2)
        return _etf_cache[sector_etf]
    except:
        _etf_cache[sector_etf] = None
        return None


def get_relative_strength(symbol, hist):
    """
    Compares stock's 5-day return vs its sector ETF.
    ETF data is cached — only fetched once per ETF per session.
    """
    try:
        if hist.empty or len(hist) < 6:
            return "Relative strength data unavailable"

        sector     = SECTOR_MAP.get(symbol, "Unknown")
        sector_etf = SECTOR_ETF_MAP.get(sector, "SPY")
        stock_5d   = ((hist["Close"].iloc[-1] - hist["Close"].iloc[-5]) / hist["Close"].iloc[-5]) * 100
        etf_5d     = get_etf_5d_return(sector_etf)

        if etf_5d is None:
            return f"Sector ETF data unavailable (sector: {sector})"

        rs = round(stock_5d - etf_5d, 2)

        if rs > 1.0:
            return (f"✅ Outperforming {sector_etf} by {rs:+.2f}% over 5d "
                    f"(stock: {stock_5d:+.2f}%, sector: {etf_5d:+.2f}%) — relative strength")
        elif rs < -1.0:
            return (f"⚠️ Underperforming {sector_etf} by {rs:+.2f}% over 5d "
                    f"(stock: {stock_5d:+.2f}%, sector: {etf_5d:+.2f}%) — relative weakness")
        else:
            return f"In line with {sector_etf} ({rs:+.2f}% vs sector over 5d) — neutral"
    except Exception as e:
        return f"Relative strength unavailable ({e})"


def get_price_volume_divergence(hist):
    """
    Detects price/volume divergence — a key institutional signal.
    Price rising + volume falling = weak move, likely to reverse (bearish divergence)
    Price rising + volume rising = institutional accumulation (strong move)
    Price falling + volume rising = institutional distribution (selling pressure)
    """
    try:
        if hist.empty or len(hist) < 6:
            return "Price/volume data unavailable"

        price_5d  = hist["Close"].tail(5)
        volume_5d = hist["Volume"].tail(5)

        price_trend  = price_5d.iloc[-1] - price_5d.iloc[0]
        volume_trend = volume_5d.mean() - volume_5d.iloc[0]

        price_up   = price_trend > 0
        volume_up  = volume_trend > 0

        if price_up and volume_up:
            return "✅ Price up + Volume up — institutional accumulation, strong move"
        elif price_up and not volume_up:
            return "⚠️ Price up + Volume down — weak move, possible reversal ahead"
        elif not price_up and volume_up:
            return "🔴 Price down + Volume up — institutional distribution, selling pressure"
        else:
            return "Price down + Volume down — low conviction move, indecisive"
    except:
        return "Price/volume divergence data unavailable"


# ---- DISABLED (feature reduction, July 2026 upgrade session) — see note above get_bollinger_bands ----
def get_fear_greed():
    """
    Fetches CNN Fear & Greed Index.
    Free public endpoint, no API key needed.
    0-25 = Extreme Fear (buy signal), 75-100 = Extreme Greed (caution)
    """
    try:
        alt_url  = "https://api.alternative.me/fng/"
        response = requests.get(alt_url, timeout=5)
        data     = response.json()

        if "data" in data and len(data["data"]) > 0:
            value       = int(data["data"][0]["value"])
            rating      = data["data"][0]["value_classification"]

            if value <= 25:
                signal = f"🟢 EXTREME FEAR ({value}/100 — {rating}) — historically strong buy signal"
            elif value <= 45:
                signal = f"🟡 Fear ({value}/100 — {rating}) — cautious buy opportunity"
            elif value <= 55:
                signal = f"⚪ Neutral ({value}/100 — {rating})"
            elif value <= 75:
                signal = f"🟡 Greed ({value}/100 — {rating}) — be selective"
            else:
                signal = f"🔴 EXTREME GREED ({value}/100 — {rating}) — caution, market may be overextended"

            return signal

        return "Fear & Greed data unavailable"
    except Exception as e:
        return f"Fear & Greed unavailable ({e})"


def get_sector(symbol):
    return SECTOR_MAP.get(symbol, "Unknown")


def get_news_sentiment(symbol, company_name):
    if not NEWS_API_KEY:
        return "No news data available"
    try:
        url      = (f"https://newsapi.org/v2/everything?q={company_name}"
                    f"&from={datetime.now().strftime('%Y-%m-%d')}"
                    f"&sortBy=publishedAt&apiKey={NEWS_API_KEY}&pageSize=5")
        response = requests.get(url, timeout=5)
        articles = response.json().get("articles", [])
        if not articles:
            return "No recent news"
        return " | ".join(a["title"] for a in articles[:5])
    except:
        return "News fetch failed"


def get_earnings_info(ticker_obj):
    try:
        calendar = ticker_obj.calendar
        if calendar is None or calendar.empty:
            return "No earnings data"
        earnings_date = calendar.iloc[0]["Earnings Date"]
        if isinstance(earnings_date, list):
            earnings_date = earnings_date[0]
        days_until = (earnings_date - datetime.now()).days
        if days_until < 0:
            return "Earnings passed"
        elif days_until <= 3:
            return f"⚠️ EARNINGS IN {days_until} DAYS - HIGH VOLATILITY EXPECTED"
        elif days_until <= 7:
            return f"📅 Earnings in {days_until} days - watch closely"
        else:
            return f"Earnings in {days_until} days"
    except:
        return "Earnings data unavailable"


def get_insider_activity(ticker_obj):
    try:
        insider = ticker_obj.insider_purchases
        if insider is None or insider.empty:
            return "No insider data"
        recent = insider.head(3)
        buys   = recent[recent["Transaction"] == "Buy"]
        if not buys.empty:
            total = buys["Value"].sum()
            return f"🟢 Insider buying detected! ${total:,.0f} purchased recently"
        return "No recent insider buying"
    except:
        return "Insider data unavailable"


def get_analyst_rating(ticker_obj):
    try:
        recommendations = ticker_obj.recommendations
        if recommendations is None or recommendations.empty:
            return "No analyst data"
        recent   = recommendations.tail(5)
        upgrades = recent[recent["To Grade"].isin(
            ["Buy", "Strong Buy", "Outperform", "Overweight"])]
        if not upgrades.empty:
            latest = upgrades.iloc[-1]
            return f"🟢 {latest['Firm']} rates {latest['To Grade']}"
        return "No recent upgrades"
    except:
        return "Analyst data unavailable"


def get_finnhub_data(symbol):
    if not FINNHUB_API_KEY:
        return "No Finnhub data available"
    try:
        quote_resp  = requests.get(
            f"https://finnhub.io/api/v1/quote?symbol={symbol}&token={FINNHUB_API_KEY}",
            timeout=5)
        quote       = quote_resp.json()
        current     = quote.get("c", "N/A")
        prev_close  = quote.get("pc", "N/A")
        day_high    = quote.get("h", "N/A")
        day_low     = quote.get("l", "N/A")
        change_pct  = "N/A"
        if current not in ("N/A", None) and prev_close not in ("N/A", None, 0):
            change_pct = round(((current - prev_close) / prev_close) * 100, 2)

        metric_resp = requests.get(
            f"https://finnhub.io/api/v1/stock/metric?symbol={symbol}&metric=all&token={FINNHUB_API_KEY}",
            timeout=5)
        metrics     = metric_resp.json().get("metric", {})
        beta        = metrics.get("beta", "N/A")
        week52_high = metrics.get("52WeekHigh", "N/A")
        week52_low  = metrics.get("52WeekLow",  "N/A")

        return (f"Finnhub Price=${current} (Day Change={change_pct}%), "
                f"Day Range=${day_low}-${day_high}, "
                f"Beta={beta}, 52W High/Low=${week52_high}/${week52_low}")
    except Exception as e:
        return f"Finnhub data unavailable ({e})"


def unpack_calibration(calibration, symbol):
    """backtest.py's calibrate_trailing_stop() returns
    (optimal_pct, report, best_avg_pnl, sharpe, profit_ceiling). Reads defensively by
    position so shorter/older tuples still work (missing sharpe -> None, missing
    profit_ceiling -> DEFAULT_PROFIT_CEILING) instead of crashing on length."""
    entry = calibration.get(symbol, (TRAILING_STOP_PCT, "", None))
    optimal_pct    = entry[0] if len(entry) > 0 else TRAILING_STOP_PCT
    report         = entry[1] if len(entry) > 1 else ""
    best_avg_pnl   = entry[2] if len(entry) > 2 else None
    sharpe         = entry[3] if len(entry) > 3 else None
    profit_ceiling = entry[4] if len(entry) > 4 else DEFAULT_PROFIT_CEILING
    return optimal_pct, report, best_avg_pnl, sharpe, profit_ceiling


def load_alpha_decay_log():
    try:
        with open(ALPHA_DECAY_LOG_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def save_alpha_decay_log(log):
    try:
        with open(ALPHA_DECAY_LOG_FILE, "w") as f:
            json.dump(log, f, indent=2)
    except Exception as e:
        print(f"⚠️ Could not save alpha decay log: {e}")


def check_alpha_decay(symbol, current_sharpe, log):
    """Compares current Sharpe to ~1 week ago (5 trading-day entries back in the log).
    Returns a warning string if it's decayed meaningfully, else None."""
    if current_sharpe is None:
        return None
    history = log.get(symbol, [])
    if len(history) < 5:
        return None
    week_ago_sharpe = history[-5].get("sharpe")
    if week_ago_sharpe is None:
        return None
    drop = week_ago_sharpe - current_sharpe
    if drop >= ALPHA_DECAY_DROP_THRESHOLD:
        return (f"⚠️ ALPHA DECAY: Sharpe dropped {drop:.2f} vs ~1wk ago "
                f"({week_ago_sharpe:.2f} → {current_sharpe:.2f}) — edge may be fading")
    return None


def check_signal_confirmation(symbol):
    """
    Used by scheduler.py's conviction-based trailing stop. Returns True if intraday
    signals still confirm a bullish thesis (price above VWAP, MACD bullish, positive
    short-term momentum — majority vote of 3), False if they've deteriorated, or None
    if data is unavailable. Pulls short-interval data only — safe to call every 5 min.
    """
    try:
        hist = yf.Ticker(symbol).history(period="5d", interval="15m")
        if hist.empty or len(hist) < 30:
            return None

        _, pct_vs_vwap     = get_vwap(hist)
        _, _, macd_signal  = get_macd(hist)
        closes             = hist["Close"]
        momentum           = ((closes.iloc[-1] - closes.iloc[-10]) / closes.iloc[-10]) * 100 \
                              if len(closes) >= 10 else 0.0

        above_vwap   = pct_vs_vwap != "N/A" and pct_vs_vwap > 0
        macd_bullish = "Bullish" in macd_signal or "🟢" in macd_signal
        momentum_pos = momentum > 0

        confirms = sum([above_vwap, macd_bullish, momentum_pos])
        if confirms >= 2:
            return True
        return False
    except Exception:
        return None


def calibrate_watchlist_parallel(watchlist):
    print(f"\n📐 Calibrating trailing stops for {len(watchlist)} stocks in parallel...")
    calibration = {}

    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_symbol = {
            executor.submit(calibrate_trailing_stop, symbol): symbol
            for symbol in watchlist
        }
        for future in as_completed(future_to_symbol):
            symbol = future_to_symbol[future]
            try:
                result = future.result()
                calibration[symbol] = result
            except Exception as e:
                print(f"⚠️ Calibration error for {symbol}: {e}")
                calibration[symbol] = (TRAILING_STOP_PCT,
                                       f"{symbol}: error, using default {TRAILING_STOP_PCT}%",
                                       None)

    print("✅ Calibration complete.\n")
    return calibration


def apply_sector_diversification(picks, max_same_sector=MAX_SAME_SECTOR):
    sector_counts = {}
    diversified   = []
    removed       = []

    for symbol in picks:
        sector = get_sector(symbol)
        count  = sector_counts.get(sector, 0)
        if sector == "Unknown" or count < max_same_sector:
            diversified.append(symbol)
            sector_counts[sector] = count + 1
        else:
            removed.append(f"{symbol} ({sector} already at max {max_same_sector})")

    if removed:
        print(f"🔀 Sector diversification removed: {', '.join(removed)}")

    return diversified


def research_stocks(previously_held=None, watchlist_override=None, shadow=False):
    # shadow=True: used only by run_wide_scan_shadow() — same research and GPT-4o call,
    # but the alpha-decay log is not written, so the live record stays clean.
    if watchlist_override:
        watchlist = list(watchlist_override)
    else:
        print("🔍 Building blended watchlist (Alpaca screener + top 12 conviction anchors)...")
        watchlist = get_research_watchlist()

    # Market regime (VWAP-primary) + NQ futures pre-market direction
    market_regime      = get_market_regime()
    nq_pct, nq_label    = get_nq_futures()
    print(f"📊 Market regime: {market_regime}")
    print(f"📉 {nq_label}")

    calibration = calibrate_watchlist_parallel(watchlist)
    alpha_decay_log = load_alpha_decay_log()

    # ---- FILTER 1: Hard block earnings ----
    earnings_blocked     = []
    post_earnings_filter = []
    for symbol in watchlist:
        blocked, days = check_earnings_block(symbol)
        if blocked:
            earnings_blocked.append(f"{symbol} (earnings in {days}d)")
        else:
            post_earnings_filter.append(symbol)

    if earnings_blocked:
        print(f"🚫 Earnings blocked: {', '.join(earnings_blocked)}")

    # ---- FILTER 2: Downtrend filter ----
    downtrend_blocked     = []
    post_downtrend_filter = []
    for symbol in post_earnings_filter:
        blocked, pct_below = check_downtrend(symbol)
        if blocked:
            downtrend_blocked.append(f"{symbol} ({pct_below}% below 30d high)")
        else:
            post_downtrend_filter.append(symbol)

    if downtrend_blocked:
        print(f"🚫 Downtrend blocked: {', '.join(downtrend_blocked)}")

    # ---- FILTERS 3-7: P&L, conviction, choppy, zero score, Sharpe ----
    filtered_watchlist = []
    rejected           = []
    for symbol in post_downtrend_filter:
        optimal_stop, _, best_avg_pnl, sharpe, _ = unpack_calibration(calibration, symbol)
        pnl = float(best_avg_pnl) if best_avg_pnl is not None else None

        if pnl is None:
            filtered_watchlist.append(symbol)
            continue
        if pnl <= 0:
            rejected.append(f"{symbol} (negative P&L: {pnl:+.2f}%)")
            continue
        if pnl == 0.0:
            rejected.append(f"{symbol} (zero conviction score — inconclusive)")
            continue
        if pnl < MIN_CONVICTION_SCORE:
            rejected.append(f"{symbol} (low conviction: {pnl:+.2f}% < {MIN_CONVICTION_SCORE}%)")
            continue
        if optimal_stop < MIN_TRAILING_STOP:
            if sharpe is not None and sharpe >= CHOPPY_OVERRIDE_SHARPE:
                print(f"✅ {symbol}: tight stop ({optimal_stop}%) but Sharpe {sharpe:.2f} "
                      f">= {CHOPPY_OVERRIDE_SHARPE} override — not treating as choppy")
            else:
                rejected.append(f"{symbol} (choppy: stop {optimal_stop}% < {MIN_TRAILING_STOP}% min)")
                continue
        if sharpe is not None and sharpe < MIN_SHARPE:
            rejected.append(f"{symbol} (low Sharpe: {sharpe:.2f} < {MIN_SHARPE})")
            continue

        filtered_watchlist.append(symbol)

    if rejected:
        print(f"🚫 Filtered out: {', '.join(rejected)}")

    if not filtered_watchlist:
        print("⚠️ All stocks filtered out — relaxing conviction threshold, keeping positive P&L only")
        for symbol in post_downtrend_filter:
            _, _, best_avg_pnl, _, _ = unpack_calibration(calibration, symbol)
            pnl = float(best_avg_pnl) if best_avg_pnl is not None else None
            if pnl is None or pnl > 0:
                filtered_watchlist.append(symbol)

    print(f"✅ Passing {len(filtered_watchlist)} stocks to GPT-4o: {filtered_watchlist}\n")

    if not filtered_watchlist:
        print("🛑 No quality stocks found today — skipping trades.")
        return {
            "report":            "No quality stocks passed filters today.",
            "passed_filters":    [],
            "symbols":           [],
            "trailing_stops":    {},
            "conviction_scores": {}
        }

    # ---- Re-entry candidates ----
    reentry_candidates = []
    if previously_held:
        reentry_candidates = [s for s in previously_held if s in filtered_watchlist]
        if reentry_candidates:
            print(f"🔄 Re-entry candidates (passed filters again): {reentry_candidates}")

    results = []
    for symbol in filtered_watchlist:
        try:
            ticker = yf.Ticker(symbol)
            info   = ticker.info
            hist   = ticker.history(period="30d")

            name       = info.get("longName", symbol)
            price      = info.get("currentPrice", "N/A")
            pe_ratio   = info.get("trailingPE", "N/A")
            week_high  = info.get("fiftyTwoWeekHigh", "N/A")
            week_low   = info.get("fiftyTwoWeekLow",  "N/A")
            volume     = info.get("volume", "N/A")
            avg_volume = info.get("averageVolume", "N/A")
            market_cap = info.get("marketCap", "N/A")
            rsi        = "N/A"

            if len(hist) >= 15:
                delta      = hist["Close"].diff()
                gain       = delta.clip(lower=0).rolling(window=14).mean()
                loss       = (-delta.clip(upper=0)).rolling(window=14).mean()
                rs         = gain / loss
                rsi_series = 100 - (100 / (1 + rs))
                rsi        = round(rsi_series.iloc[-1], 1)

            volume_ratio = "N/A"
            if volume != "N/A" and avg_volume and avg_volume > 0:
                volume_ratio = round(volume / avg_volume, 2)

            volume_flag = ""
            if VOLUME_FILTER_ENABLED and volume_ratio != "N/A":
                if volume_ratio < MIN_VOLUME_RATIO:
                    volume_flag = f" ⚠️ LOW VOLUME ({volume_ratio}x avg)"
                else:
                    volume_flag = f" ✅ Volume confirmed ({volume_ratio}x avg)"

            # ---- CORE SIGNALS ----
            vwap, pct_vs_vwap = get_vwap(hist)
            if pct_vs_vwap != "N/A":
                vwap_direction = "above — bullish" if pct_vs_vwap > 0 else "below — bearish"
                vwap_label = f"VWAP=${vwap} | Price vs VWAP: {pct_vs_vwap:+.2f}% ({vwap_direction})"
            else:
                vwap_label = "VWAP: unavailable"

            macd_val, signal_val, macd_signal = get_macd(hist)
            macd_label = (f"MACD={macd_val} | Signal={signal_val} | {macd_signal}"
                          if macd_val != "N/A" else "MACD: unavailable")

            rel_strength = get_relative_strength(symbol, hist)

            optimal_stop, _, best_avg_pnl, sharpe, profit_ceiling = unpack_calibration(calibration, symbol)
            pnl_display    = f"{float(best_avg_pnl):+.2f}%" if best_avg_pnl is not None else "N/A"
            sharpe_display = f"{sharpe:.2f}" if sharpe is not None else "N/A"

            # ---- SECONDARY SIGNALS ----
            momentum_score, momentum_parts = get_multi_timeframe_momentum(symbol)
            if momentum_score != "N/A":
                momentum_label = (f"Momentum Score={momentum_score} "
                                  f"(1m={momentum_parts.get('1m', 'N/A')}%, "
                                  f"3m={momentum_parts.get('3m', 'N/A')}%, "
                                  f"6m={momentum_parts.get('6m', 'N/A')}%)")
            else:
                momentum_label = "Momentum Score: unavailable (insufficient history)"

            short_interest = get_short_interest(ticker)
            pv_divergence  = get_price_volume_divergence(hist)

            decay_flag = check_alpha_decay(symbol, sharpe, alpha_decay_log)

            reentry_flag = " 🔄 RE-ENTRY CANDIDATE" if symbol in reentry_candidates else ""

            news     = get_news_sentiment(symbol, name)
            earnings = get_earnings_info(ticker)
            insider  = get_insider_activity(ticker)
            analyst  = get_analyst_rating(ticker)
            finnhub  = get_finnhub_data(symbol)

            summary_lines = [
                f"{name} ({symbol}){reentry_flag}: Price=${price}, PE={pe_ratio}, "
                f"52W High={week_high}, 52W Low={week_low}, "
                f"RSI={rsi}, Volume Ratio={volume_ratio}x avg{volume_flag}, Market Cap={market_cap}",
                f"  Earnings: {earnings}",
                f"  Insider Activity: {insider}",
                f"  Analyst Rating: {analyst}",
                f"  News: {news}",
                f"  Cross-check: {finnhub}",
                f"  {vwap_label}",
                f"  {macd_label}",
                f"  {rel_strength}",
                f"  {momentum_label}",
                f"  Short Interest: {short_interest}",
                f"  Price/Volume: {pv_divergence}",
                f"  Backtest-calibrated: trailing stop {optimal_stop}%, profit ceiling {profit_ceiling}%, "
                f"avg P&L {pnl_display}, Sharpe {sharpe_display} (90-min grace period active after entry)",
            ]
            if decay_flag:
                summary_lines.append(f"  {decay_flag}")

            results.append({"symbol": symbol, "summary": "\n".join(summary_lines),
                            "optimal_stop": optimal_stop})

            # Log today's Sharpe for next week's alpha-decay comparison
            if sharpe is not None:
                alpha_decay_log.setdefault(symbol, []).append(
                    {"date": datetime.now().strftime("%Y-%m-%d"), "sharpe": sharpe})
                alpha_decay_log[symbol] = alpha_decay_log[symbol][-30:]

        except Exception as e:
            print(f"Error fetching {symbol}: {e}")

    if not shadow:
        save_alpha_decay_log(alpha_decay_log)

    research_data = "\n".join([r["summary"] for r in results])

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": f"""You are an expert stock research analyst with institutional-grade signal access.
Current market regime: {market_regime}
Pre-market leading indicator: {nq_label}

Analyze stocks using all available signals.

CORE SIGNALS (weight these most heavily — reduced from 16 signals down to the ones that
actually carried information; more features than this added noise and overfitting risk,
not accuracy):
1. MACD — 🟢 BULLISH CROSSOVER is the strongest momentum confirmation
2. VWAP — price above VWAP = institutional buying pressure
3. Volume confirmation — prefer 1.3x+ average volume
4. Relative Strength vs Sector — stock outperforming its sector = real institutional interest
5. Backtest-calibrated Sharpe / avg P&L — proven historical edge for this specific stock

SECONDARY SIGNALS (tie-breakers only — don't let these override the core 5 above):
6. Multi-timeframe Momentum Score (1m+3m+6m weighted) — more robust than single-day momentum
7. Short Interest — 🔥 HIGH SHORT INTEREST + positive momentum = squeeze potential
8. Price/Volume divergence — price up + volume up = strong; price up + volume down = weak
9. RSI — oversold/overbought only (below 30 = oversold, above 70 = overbought, avoid)
10. Re-entry candidates — passed filters yesterday AND today = extra confirmation
11. Alpha decay warning — if flagged, treat the Sharpe/P&L numbers as less reliable

Pre-market NQ futures: if strongly negative, reduce to at most 1 pick today and require
extra confirmation (MACD bullish crossover AND price above VWAP) before taking it, or sit
out entirely if the market regime is also TRENDING DOWN.

Market regime — regime changes HOW you trade, not WHETHER you trade:
- TRENDING UP: favor momentum picks, MACD bullish crossover, price above VWAP. Pick all 3 slots.
- TRENDING DOWN: reduce to 1-2 picks max, require RSI below 50 and price above VWAP.
- RANGE-BOUND: favor mean reversion — RSI below 40, above VWAP. Still pick 2-3 stocks.
  Stocks with strong backtest avg P&L (+1.0%+) and good Sharpe (0.4+) have proven edge
  even in sideways conditions. DO NOT sit on cash just because it is range-bound.

IMPORTANT: You MUST pick at least 1 stock unless EVERY candidate has:
- Negative backtest avg P&L, AND
- RSI above 70, AND
- Price below VWAP
Only then is sitting on cash acceptable.

Always end your response with EXACTLY this format, no bold, no company names, no periods:
TOP_PICKS:
1: TICKER
2: TICKER
3: TICKER
If fewer than 3 qualify:
TOP_PICKS:
1: TICKER"""},
            {"role": "user", "content": f"Analyze these stocks and pick the top buy opportunities today:\n{research_data}"}
        ]
    )

    recommendation = response.choices[0].message.content

    top_picks = []
    if "TOP_PICKS:" in recommendation:
        lines = recommendation.split("TOP_PICKS:")[-1].strip().split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            line    = line.replace("**", "").replace("*", "")
            matches = re.findall(r'\b[A-Z]{2,5}\b', line)
            for match in matches:
                if match not in ("TOP", "PICKS", "RSI", "CEO", "ETF", "NYSE", "NA",
                                 "VWAP", "MACD", "SMA", "EMA", "BB", "OI"):
                    if match not in top_picks:
                        top_picks.append(match)
                        break
            if len(top_picks) >= 3:
                break

    if top_picks:
        top_picks = apply_sector_diversification(top_picks)

    if not top_picks:
        print("🛑 GPT-4o found no quality picks today — sitting on cash.")
        return {
            "report":            recommendation,
            "passed_filters":    filtered_watchlist,
            "symbols":           [],
            "trailing_stops":    {},
            "conviction_scores": {}
        }

    trailing_stops    = {}
    profit_ceilings   = {}
    conviction_scores = {}
    for symbol in top_picks:
        optimal, _, best_avg_pnl, _, ceiling = unpack_calibration(calibration, symbol)
        trailing_stops[symbol]    = optimal
        profit_ceilings[symbol]   = ceiling
        conviction_scores[symbol] = float(best_avg_pnl) if best_avg_pnl is not None else 0.0

    print("RESEARCH AGENT REPORT:")
    print(recommendation)
    print(f"\nTOP PICKS TODAY: {top_picks}")
    print(f"📐 Calibrated trailing stops : {trailing_stops}")
    print(f"💰 Calibrated profit ceilings: {profit_ceilings}")
    print(f"🎯 Conviction scores         : {conviction_scores}")

    return {
        "report":            recommendation,
        "passed_filters":    filtered_watchlist,
        "symbols":           top_picks,
        "trailing_stops":    trailing_stops,
        "profit_ceilings":   profit_ceilings,
        "conviction_scores": conviction_scores,
        "market_regime":     market_regime
    }


def research_shorts(previously_shorted=None):
    """
    The 'weakest stocks' filter short_agent.py needed. Mirrors research_stocks()'s
    pipeline but inverted: reuses the same watchlist, calibration, and signal
    functions, but looks for stocks the LONG backtest shows consistently LOSING
    money, then asks GPT-4o to rank them on bearish signals (MACD bearish crossover,
    price below VWAP, negative relative strength) instead of bullish ones.

    Deliberately does NOT run the downtrend block — for a short candidate, a stock
    already well below its 30-day high is exactly what you want, not a red flag.

    Returns weakness_scores where more negative = weaker (matches the sign
    short_agent.compute_short_weights already expects — see its inversion there).

    NOT called anywhere yet. scheduler.py needs to import and call this, gated by
    an ENABLE_SHORTS flag and a market-regime check (TRENDING DOWN), the same way
    the options block is gated by ENABLE_OPTIONS. That wiring decision — whether
    shorts replace reduced equity picks, run alongside them, or only fire when
    equity sits out entirely — still needs to be made deliberately, not defaulted.
    """
    print("\n🔻 Building short candidate watchlist...")
    watchlist = get_dynamic_watchlist(top_n=20)

    market_regime   = get_market_regime()
    nq_pct, nq_label = get_nq_futures()
    print(f"📊 Market regime: {market_regime}")
    print(f"📉 {nq_label}")

    calibration = calibrate_watchlist_parallel(watchlist)

    # Earnings block still applies — volatility risk cuts both directions, a short
    # can get squeezed just as hard by a surprise beat as a long can gap down.
    earnings_blocked     = []
    post_earnings_filter = []
    for symbol in watchlist:
        blocked, days = check_earnings_block(symbol)
        if blocked:
            earnings_blocked.append(f"{symbol} (earnings in {days}d)")
        else:
            post_earnings_filter.append(symbol)

    if earnings_blocked:
        print(f"🚫 Earnings blocked: {', '.join(earnings_blocked)}")

    # No downtrend block here on purpose — see docstring.
    weak_candidates = []
    rejected        = []
    for symbol in post_earnings_filter:
        _, _, best_avg_pnl, sharpe, _ = unpack_calibration(calibration, symbol)
        pnl = float(best_avg_pnl) if best_avg_pnl is not None else None

        if pnl is None or pnl > MIN_SHORT_CONVICTION:
            rejected.append(f"{symbol} (not weak enough: "
                            f"{'N/A' if pnl is None else f'{pnl:+.2f}%'})")
            continue
        if sharpe is not None and sharpe > MIN_SHORT_SHARPE:
            rejected.append(f"{symbol} (Sharpe {sharpe:.2f} not consistently negative)")
            continue

        weak_candidates.append(symbol)

    if rejected:
        print(f"🚫 Not weak enough for a short: {', '.join(rejected)}")
    print(f"✅ Passing {len(weak_candidates)} stocks to GPT-4o for short evaluation: {weak_candidates}\n")

    if not weak_candidates:
        print("🛑 No stocks weak enough to short today.")
        return {"report": "No weak-enough short candidates today.", "symbols": [], "weakness_scores": {}}

    reshort_candidates = []
    if previously_shorted:
        reshort_candidates = [s for s in previously_shorted if s in weak_candidates]

    results = []
    for symbol in weak_candidates:
        try:
            ticker = yf.Ticker(symbol)
            info   = ticker.info
            hist   = ticker.history(period="30d")

            name  = info.get("longName", symbol)
            price = info.get("currentPrice", "N/A")
            rsi   = "N/A"

            if len(hist) >= 15:
                delta      = hist["Close"].diff()
                gain       = delta.clip(lower=0).rolling(window=14).mean()
                loss       = (-delta.clip(upper=0)).rolling(window=14).mean()
                rs         = gain / loss
                rsi_series = 100 - (100 / (1 + rs))
                rsi        = round(rsi_series.iloc[-1], 1)

            vwap, pct_vs_vwap = get_vwap(hist)
            if pct_vs_vwap != "N/A":
                vwap_direction = "below — bearish" if pct_vs_vwap < 0 else "above — bullish (weak short signal)"
                vwap_label = f"VWAP=${vwap} | Price vs VWAP: {pct_vs_vwap:+.2f}% ({vwap_direction})"
            else:
                vwap_label = "VWAP: unavailable"

            macd_val, signal_val, macd_signal = get_macd(hist)
            macd_label = (f"MACD={macd_val} | Signal={signal_val} | {macd_signal}"
                          if macd_val != "N/A" else "MACD: unavailable")

            rel_strength   = get_relative_strength(symbol, hist)
            short_interest = get_short_interest(ticker)
            pv_divergence  = get_price_volume_divergence(hist)

            momentum_score, momentum_parts = get_multi_timeframe_momentum(symbol)
            momentum_label = (f"Momentum Score={momentum_score}" if momentum_score != "N/A"
                              else "Momentum Score: unavailable")

            _, _, best_avg_pnl, sharpe, _ = unpack_calibration(calibration, symbol)
            pnl_display    = f"{float(best_avg_pnl):+.2f}%" if best_avg_pnl is not None else "N/A"
            sharpe_display = f"{sharpe:.2f}" if sharpe is not None else "N/A"

            reshort_flag = " 🔄 RE-SHORT CANDIDATE" if symbol in reshort_candidates else ""

            summary_lines = [
                f"{name} ({symbol}){reshort_flag}: Price=${price}, RSI={rsi}",
                f"  {vwap_label}",
                f"  {macd_label}",
                f"  {rel_strength}",
                f"  {momentum_label}",
                f"  Short Interest: {short_interest}",
                f"  Price/Volume: {pv_divergence}",
                f"  Long-side backtest: avg P&L {pnl_display}, Sharpe {sharpe_display} "
                f"(consistently losing = good short candidate)",
            ]
            results.append({"symbol": symbol, "summary": "\n".join(summary_lines),
                            "weakness_score": float(best_avg_pnl) if best_avg_pnl is not None else 0.0})

        except Exception as e:
            print(f"Error fetching {symbol}: {e}")

    research_data = "\n".join(r["summary"] for r in results)

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": f"""You are an expert short-seller analyst.
Current market regime: {market_regime}
Pre-market leading indicator: {nq_label}

Every stock below already failed its own long-side backtest (consistently losing money
historically). Your job is to rank them on which is the STRONGEST short right now, using:
1. MACD — bearish crossover is the strongest confirmation a short thesis is playing out now
2. VWAP — price below VWAP = selling pressure
3. Relative Strength vs Sector — underperforming its sector = real weakness, not sector-wide noise
4. Long-side backtest avg P&L / Sharpe — how consistently this stock has lost money historically
5. Momentum Score — negative multi-timeframe momentum confirms the weakness is not just noise
6. Short Interest — very high short interest can mean squeeze risk; weigh against the setup
7. RSI — AVOID stocks below 30 (already oversold, high risk of a bounce against you)
8. Re-short candidates — shorted yesterday AND still qualifies today = extra confirmation

Pick the WEAKEST stocks — up to 3. If none show a clear bearish setup (MACD not bearish,
price not below VWAP, RSI already oversold), it's fine to pick none.

Always end your response with EXACTLY this format, no bold, no company names, no periods:
TOP_PICKS:
1: TICKER
2: TICKER
3: TICKER
If fewer than 3 qualify:
TOP_PICKS:
1: TICKER"""},
            {"role": "user", "content": f"Analyze these weak stocks and pick the strongest short candidates:\n{research_data}"}
        ]
    )

    recommendation = response.choices[0].message.content

    top_picks = []
    if "TOP_PICKS:" in recommendation:
        lines = recommendation.split("TOP_PICKS:")[-1].strip().split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            line    = line.replace("**", "").replace("*", "")
            matches = re.findall(r'\b[A-Z]{2,5}\b', line)
            for match in matches:
                if match not in ("TOP", "PICKS", "RSI", "CEO", "ETF", "NYSE", "NA",
                                 "VWAP", "MACD", "SMA", "EMA", "BB", "OI"):
                    if match not in top_picks:
                        top_picks.append(match)
                        break
            if len(top_picks) >= 3:
                break

    if not top_picks:
        print("🛑 GPT-4o found no strong short setups today.")
        return {"report": recommendation, "symbols": [], "weakness_scores": {}}

    weakness_scores = {}
    for symbol in top_picks:
        _, _, best_avg_pnl, _, _ = unpack_calibration(calibration, symbol)
        weakness_scores[symbol] = float(best_avg_pnl) if best_avg_pnl is not None else 0.0

    print("SHORT RESEARCH AGENT REPORT:")
    print(recommendation)
    print(f"\nSHORT PICKS TODAY: {top_picks}")
    print(f"🎯 Weakness scores: {weakness_scores}")

    return {
        "report":          recommendation,
        "symbols":         top_picks,
        "weakness_scores": weakness_scores
    }


if __name__ == "__main__":
    research_stocks()
