"""
SCOUT — IDEA TESTER (Dec 14 2026, first piece of the research scout)

Read-only. Never places, changes or cancels an order. The scout's rule: no idea reaches
Ben until it has been backtested against the bot's REAL trades. This file is that test.

It replays every closed long trade since START_DATE (from Alpaca's fill history) on
5-minute bars, market hours only, and compares the idea against what actually happened:

  - EXIT ideas  (e.g. a profit lock): a function that walks the bars of a trade and may
    close it earlier at some price. If it doesn't fire, the trade keeps its real exit.
  - ENTRY ideas (e.g. an anti-chase filter): a function that looks at the stock's daily
    history before entry and says "skip this trade". Skipped trades count as $0.

Every result says how many trades the idea changed, how many it helped and hurt, and
flags it TOO FEW TRADES when fewer than MIN_CHANGED were affected — so a lucky number
on a handful of trades never gets presented as proven.

Run by hand:  python -m scout.idea_tester      (needs ALPACA_API_KEY / ALPACA_SECRET_KEY)
"""
import os
import sys
import json
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from weekly_review import _fetch_fills, _pair_trades, HISTORY_START  # noqa: E402

START_DATE  = os.getenv("REVIEW_START_DATE", "2026-08-01")
MIN_CHANGED = 10
DATA_URL    = "https://data.alpaca.markets/v2/stocks"
CACHE_DIR   = os.path.join(os.getenv("DATA_DIR", "."), "scout_cache")
NY          = ZoneInfo("America/New_York")


# ---------- data ----------

def _headers():
    return {"APCA-API-KEY-ID": os.getenv("ALPACA_API_KEY", ""),
            "APCA-API-SECRET-KEY": os.getenv("ALPACA_SECRET_KEY", "")}


def _get_bars(symbol, timeframe, start, end):
    """Bars from Alpaca's data API, cached on disk so repeat tests are instant."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    key  = f"{symbol}_{timeframe}_{start[:19]}_{end[:19]}".replace(":", "-")
    path = os.path.join(CACHE_DIR, key + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    bars, token = [], None
    while True:
        params = {"timeframe": timeframe, "start": start, "end": end, "limit": 10000,
                  "adjustment": "split", "feed": "sip"}
        if token:
            params["page_token"] = token
        r = requests.get(f"{DATA_URL}/{symbol}/bars", headers=_headers(), params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(3)
            continue
        r.raise_for_status()
        d = r.json()
        bars += d.get("bars") or []
        token = d.get("next_page_token")
        if not token:
            break
    with open(path, "w") as f:
        json.dump(bars, f)
    return bars


def _market_hours(bar):
    t = datetime.fromisoformat(bar["t"].replace("Z", "+00:00")).astimezone(NY)
    m = t.hour * 60 + t.minute
    return 570 <= m < 960


def load_trades(api):
    """Closed long trades since START_DATE, each with its 5-min bars (market hours) and
    the 40 daily bars before entry attached."""
    trades = [t for t in _pair_trades(_fetch_fills(api, f"{HISTORY_START}T00:00:00Z"))
              if t["side"] == "long" and t["exit"][:10] >= START_DATE]
    for t in trades:
        t["bars_5m"] = [b for b in _get_bars(t["symbol"], "5Min", t["entry"], t["exit"])
                        if _market_hours(b)]
        day0 = (datetime.fromisoformat(t["entry"][:10]) - timedelta(days=70)).strftime("%Y-%m-%d")
        daily = _get_bars(t["symbol"], "1Day", day0 + "T00:00:00Z", t["entry"][:10] + "T00:00:00Z")
        t["daily_before"] = [b for b in daily if b["t"][:10] < t["entry"][:10]][-40:]
        # dollars per 1% move, so a changed exit converts back to dollars
        t["dollars_per_pct"] = (t["pnl"] / t["pct"]) if t["pct"] else 0.0
    return trades


# ---------- testing ----------

def _dollars(t, pct):
    if t["dollars_per_pct"]:
        return pct * t["dollars_per_pct"]
    return 0.0


def test_exit_idea(trades, rule):
    """rule(trade, bars_5m) -> exit price, or None to keep the real exit."""
    rows = []
    for t in trades:
        px = rule(t, t["bars_5m"])
        if px is None:
            rows.append((t, t["pct"], t["pnl"], False))
        else:
            pct = (px / t["entry_px"] - 1) * 100
            rows.append((t, pct, _dollars(t, pct), True))
    return rows


def test_entry_idea(trades, skip):
    """skip(trade, daily_before) -> True to skip the trade (counts as $0)."""
    rows = []
    for t in trades:
        if len(t["daily_before"]) >= 21 and skip(t, t["daily_before"]):
            rows.append((t, 0.0, 0.0, True))
        else:
            rows.append((t, t["pct"], t["pnl"], False))
    return rows


def summarize(name, trades, rows):
    actual  = sum(t["pnl"] for t in trades)
    new     = sum(r[2] for r in rows)
    changed = [r for r in rows if r[3]]
    helped  = sum(1 for t, _, d, c in changed if c and d > t["pnl"] + 0.01)
    hurt    = sum(1 for t, _, d, c in changed if c and d < t["pnl"] - 0.01)
    win_old = 100 * sum(t["pnl"] > 0 for t in trades) / len(trades)
    win_new = 100 * sum(r[2] > 0 for r in rows) / len(rows)
    verdict = ("TOO FEW TRADES — not proven" if len(changed) < MIN_CHANGED
               else ("BETTER" if new > actual else "WORSE"))
    return {
        "idea": name, "trades": len(trades), "changed": len(changed),
        "helped": helped, "hurt": hurt,
        "actual_pnl": round(actual, 2), "idea_pnl": round(new, 2),
        "difference": round(new - actual, 2),
        "win_rate_actual": round(win_old, 1), "win_rate_idea": round(win_new, 1),
        "verdict": verdict,
    }


def format_result(r):
    return (f"🔬 {r['idea']}\n"
            f"   {r['trades']} trades | changed {r['changed']} (helped {r['helped']}, hurt {r['hurt']})\n"
            f"   P&L ${r['actual_pnl']:+,.2f} -> ${r['idea_pnl']:+,.2f} ({r['difference']:+,.2f}) | "
            f"win rate {r['win_rate_actual']:.0f}% -> {r['win_rate_idea']:.0f}%\n"
            f"   Verdict: {r['verdict']}")


# ---------- built-in example ideas (the ones tested by hand on Dec 14) ----------

def profit_lock(trigger_pct, floor_pct):
    def rule(t, bars):
        e, armed = t["entry_px"], False
        for b in bars:
            if armed and b["l"] <= e * (1 + floor_pct / 100):
                return min(b["o"], e * (1 + floor_pct / 100))
            if b["h"] >= e * (1 + trigger_pct / 100):
                armed = True
        return None
    return rule


def anti_chase(max_5d_runup_pct):
    def skip(t, daily):
        c = [b["c"] for b in daily]
        return (c[-1] / c[-6] - 1) * 100 > max_5d_runup_pct
    return skip


if __name__ == "__main__":
    import alpaca_trade_api as tradeapi
    from dotenv import load_dotenv
    load_dotenv()
    api = tradeapi.REST(os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"),
                        os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets"),
                        api_version="v2")
    trades = load_trades(api)
    print(f"Loaded {len(trades)} closed long trades since {START_DATE}\n")
    for name, rows in [
        ("Profit lock +4% -> floor +2% (LIVE since Dec 14)", test_exit_idea(trades, profit_lock(4, 2))),
        ("Profit lock +3% -> floor +1%",                     test_exit_idea(trades, profit_lock(3, 1))),
        ("Anti-chase: skip if up >15% in 5 days",            test_entry_idea(trades, anti_chase(15))),
        ("Anti-chase: skip if up >10% in 5 days",            test_entry_idea(trades, anti_chase(10))),
    ]:
        print(format_result(summarize(name, trades, rows)) + "\n")
