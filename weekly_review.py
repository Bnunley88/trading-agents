"""
WEEKLY REVIEW REPORT (Dec 14 2026)

Read-only. Never places, changes or cancels an order. Reruns the trade-pattern checks
over every trade since August so Ben (and Claude, in a session) can see how the bot is
really doing and decide what to change.

Two sources:
  1. Alpaca's own fill history — the ground truth for what was bought and sold, and the
     dollar P&L. Longs and shorts are paired and reported SEPARATELY.
  2. The bot's record book (mae_mfe_log.json) — why each trade closed (trailing stop,
     ceiling, profit lock, stop loss...), and whether it was a morning or midday buy.

scheduler.py runs it every Friday after the close: it prints into the Railway logs and is
appended to weekly_review.log on the data volume. It can also be run by hand anywhere
with the Alpaca paper keys set:   python weekly_review.py
"""
import os
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone

START_DATE   = os.getenv("REVIEW_START_DATE", "2026-08-01")
# Fills are read from the account's start so a position opened before START_DATE pairs
# correctly (otherwise its sale would look like a new short). Only the REPORT starts at START_DATE.
HISTORY_START = "2026-06-01"
STOP_LOSS_PCT = 3.0


# ---------- trades from Alpaca fills ----------

def _fetch_fills(api, after):
    fills, page_token = [], None
    while True:
        kwargs = dict(activity_types="FILL", after=after, direction="asc", page_size=100)
        if page_token:
            kwargs["page_token"] = page_token
        batch = api.get_activities(**kwargs)
        if not batch:
            break
        fills.extend(batch)
        page_token = batch[-1].id
        if len(batch) < 100:
            break
    return fills


def _pair_trades(fills):
    """Turns fills into round trips. A trade opens when the position leaves 0 and closes
    when it gets back to 0. Buy-first = long, sell-first = short."""
    pos = defaultdict(lambda: {"qty": 0.0})
    trades = []
    for f in fills:
        sym  = f.symbol
        qty  = float(f.qty)
        px   = float(f.price)
        t    = str(f.transaction_time).replace(" ", "T")   # RFC3339, usable as an API date
        sign = 1 if f.side == "buy" else -1
        p    = pos[sym]

        if p["qty"] == 0:
            p.update(side="long" if sign > 0 else "short", entry=t,
                     open_qty=0.0, open_val=0.0, close_qty=0.0, close_val=0.0)

        opening = (p["side"] == "long" and sign > 0) or (p["side"] == "short" and sign < 0)
        if opening:
            p["open_qty"] += qty
            p["open_val"] += qty * px
        else:
            p["close_qty"] += qty
            p["close_val"] += qty * px
        p["qty"] += sign * qty

        if abs(p["qty"]) < 1e-6 and p["open_qty"] > 0:
            entry_px = p["open_val"] / p["open_qty"]
            exit_px  = p["close_val"] / p["close_qty"]
            if p["side"] == "long":
                pnl = p["close_val"] - p["open_val"]
                pct = (exit_px / entry_px - 1) * 100
            else:
                pnl = p["open_val"] - p["close_val"]
                pct = (entry_px / exit_px - 1) * 100
            trades.append(dict(symbol=sym, side=p["side"], entry=p["entry"], exit=t,
                               entry_px=entry_px, exit_px=exit_px, pnl=pnl, pct=pct))
            p["qty"] = 0.0
    return trades


def _stats(trades):
    if not trades:
        return None
    wins   = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    gross_win  = sum(t["pnl"] for t in wins)
    gross_loss = -sum(t["pnl"] for t in losses)
    return dict(
        n=len(trades),
        win_rate=100 * len(wins) / len(trades),
        pnl=sum(t["pnl"] for t in trades),
        avg_win=(sum(t["pct"] for t in wins) / len(wins)) if wins else 0.0,
        avg_loss=(sum(t["pct"] for t in losses) / len(losses)) if losses else 0.0,
        profit_factor=(gross_win / gross_loss) if gross_loss > 0 else None,
        big_losses=sum(1 for t in trades if t["pct"] < -(STOP_LOSS_PCT + 0.5)),
    )


def _fmt_stats(label, s):
    if not s:
        return [f"   {label}: no closed trades"]
    pf = f"{s['profit_factor']:.2f}" if s["profit_factor"] is not None else "n/a"
    return [
        f"   {label}: {s['n']} trades | win rate {s['win_rate']:.0f}% | P&L ${s['pnl']:+,.2f}",
        f"      avg winner {s['avg_win']:+.2f}% | avg loser {s['avg_loss']:+.2f}% | "
        f"profit factor {pf} | losses worse than -{STOP_LOSS_PCT + 0.5:.1f}%: {s['big_losses']}",
    ]


# ---------- record book (exit reasons, morning vs midday) ----------

def _load_record_book(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _record_book_section(log, since):
    lines = []
    log = [r for r in log if (r.get("exit_time") or "")[:10] >= since]
    if not log:
        return ["   (no trades in the record book yet)"]

    def split(rows, label):
        by = defaultdict(list)
        for r in rows:
            by[r.get("exit_reason", "UNKNOWN")].append(r.get("pnl_pct", 0.0))
        out = [f"   {label} ({len(rows)} trades):"]
        for reason, p in sorted(by.items(), key=lambda kv: -len(kv[1])):
            out.append(f"      {reason:<16} {len(p):>3} ({100*len(p)/len(rows):3.0f}%)  "
                       f"avg {sum(p)/len(p):+.2f}%")
        return out

    lines += split(log, "How trades closed — all")
    winners = [r for r in log if r.get("pnl_pct", 0) > 0]
    if winners:
        lines += split(winners, "How WINNERS closed (target ~70% trailing stop / ~30% ceiling)")

    locks = [r for r in log if r.get("exit_reason") == "PROFIT_LOCK"]
    lines.append(f"   Profit lock exits: {len(locks)}"
                 + (f", avg {sum(r.get('pnl_pct',0) for r in locks)/len(locks):+.2f}%" if locks else ""))

    sessions = defaultdict(list)
    for r in log:
        sessions[r.get("session", "morning")].append(r)
    if len(sessions) > 1 or "midday" in sessions:
        lines.append("   Morning vs midday buys:")
        for name in ("morning", "midday"):
            rows = sessions.get(name, [])
            if rows:
                w = sum(1 for r in rows if r.get("pnl_pct", 0) > 0)
                d = sum(r.get("pnl_dollars", 0) or 0 for r in rows)
                lines.append(f"      {name:<8} {len(rows):>3} trades | win rate {100*w/len(rows):.0f}% | "
                             f"P&L ${d:+,.2f}")
    return lines


# ---------- the report ----------

def build_weekly_review(api, record_book_path=None, now=None):
    now = now or datetime.now(timezone.utc)
    week_ago = (now - timedelta(days=7)).strftime("%Y-%m-%d")
    lines = [f"📋 WEEKLY REVIEW — {now.astimezone().strftime('%a %b %d %Y')} "
             f"(read-only; changes still go through Ben)", "=" * 60]

    try:
        account = api.get_account()
        lines.append(f"   Account value: ${float(account.portfolio_value):,.2f}")
    except Exception as e:
        lines.append(f"   Account value: unavailable ({e})")

    try:
        trades = [t for t in _pair_trades(_fetch_fills(api, f"{HISTORY_START}T00:00:00Z"))
                  if t["exit"][:10] >= START_DATE]
    except Exception as e:
        trades = None
        lines.append(f"⚠️ Could not read Alpaca fill history: {e}")

    if trades is not None:
        for side in ("long", "short"):
            side_trades = [t for t in trades if t["side"] == side]
            if side == "short" and not side_trades:
                lines.append("\n   SHORTS: none yet")
                continue
            lines.append(f"\n{side.upper()} TRADES (from Alpaca)")
            lines += _fmt_stats(f"Since {START_DATE}", _stats(side_trades))
            lines += _fmt_stats("Last 7 days", _stats([t for t in side_trades if t["exit"][:10] >= week_ago]))

    log = _load_record_book(record_book_path) if record_book_path else None
    if log is not None:
        lines.append("\nRECORD BOOK — since " + START_DATE)
        lines += _record_book_section(log, START_DATE)
        lines.append("\nRECORD BOOK — last 7 days")
        lines += _record_book_section(log, week_ago)

    lines.append("=" * 60)
    return "\n".join(lines)


if __name__ == "__main__":
    import alpaca_trade_api as tradeapi
    from dotenv import load_dotenv
    load_dotenv()
    api = tradeapi.REST(os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"),
                        os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets"),
                        api_version="v2")
    data_dir = os.getenv("DATA_DIR", ".")
    print(build_weekly_review(api, os.path.join(data_dir, "mae_mfe_log.json")))
