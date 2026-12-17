import os
import alpaca_trade_api as tradeapi
from dotenv import load_dotenv

load_dotenv()

api = tradeapi.REST(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_SECRET_KEY"),
    os.getenv("ALPACA_BASE_URL"),
    api_version="v2"
)

# ---- POSITION SIZING CONSTANTS ----
# Dec 14 2026: these percentages are DOLLARS INVESTED (share of portfolio value put into
# the stock), not dollars at risk — get_position_size() has always done
# shares = portfolio * pct / price. The old 6% total meant only ~6% of the account was
# ever working. Ben's call: 20-30% of the account working across ALL open positions.
# TOTAL_INVEST_PCT is a cap on total long exposure (existing positions count against it),
# settable from Railway (e.g. TOTAL_INVEST_PCT=0.30) without touching code.
def _env_pct(name, default, lo, hi):
    try:
        v = float(os.getenv(name, default))
    except (TypeError, ValueError):
        v = default
    return min(max(v, lo), hi)

TOTAL_INVEST_PCT = _env_pct("TOTAL_INVEST_PCT", 0.25, 0.05, 1.0)  # max share of account in longs at once
MIN_RISK_PCT     = 0.02   # floor per pick (2% of account; ~$200 on $10K) — below this, skip the pick
# Dec 17 2026: Ben raised the per-pick ceiling 10% -> 20%. The 50% total cap was live but
# the account sat ~2-12% invested, because only 1-2 picks clear the filters most days and
# each was capped at 10%. Filters stay strict; strong picks just get bigger. Settable from
# Railway (MAX_PICK_PCT=0.20) without touching code.
MAX_RISK_PCT     = _env_pct("MAX_PICK_PCT", 0.20, 0.02, 0.50)  # ceiling per pick (20% of account; ~$2,000 on $10K)
TOTAL_RISK_PCT   = TOTAL_INVEST_PCT   # old name, kept so nothing importing it breaks

# ---- BROKER-LEVEL STOP-LOSS (new) ----
# Kept in sync manually with scheduler.py's STOP_LOSS_PCT — this is the exchange-level
# safety net submitted as part of the buy order itself (order_class="oto"), so it's
# enforced by Alpaca continuously, not just when the bot's 5-min poll happens to check.
# scheduler.py's dynamic trailing stop / profit ceiling logic keeps running exactly as
# before and will almost always fire first since it's usually tighter than this — this
# only matters on gaps or fast moves between polls, like JNJ's overnight gap.
STOP_LOSS_PCT = 3.0


def _clamp_allocations(raw, effective_min, effective_max):
    """Applies the MIN/MAX_RISK_PCT clamp + remainder redistribution to any raw
    allocation dict. Pulled out so every code path (equal-split fallback included)
    goes through the same cap — previously the equal-split fallback (used whenever
    there's only 1 symbol, or all scores are equal/non-positive) returned straight
    from effective_total without clamping, which is how a single-pick day could end
    up allocating the full 6% risk budget to one stock instead of capping at 3.5%."""
    clamped   = {}
    remainder = 0.0
    free      = []

    for s, alloc in raw.items():
        if alloc < effective_min:
            clamped[s] = effective_min
            remainder -= effective_min - alloc
        elif alloc > effective_max:
            clamped[s] = effective_max
            remainder += alloc - effective_max
        else:
            clamped[s] = alloc
            free.append(s)

    if remainder != 0 and free:
        free_total = sum(clamped[s] for s in free)
        for s in free:
            if free_total > 0:
                clamped[s] += remainder * (clamped[s] / free_total)
            else:
                clamped[s] += remainder / len(free)

    # Any leftover remainder with no "free" symbol left to absorb it (e.g. a single
    # pick already capped at effective_max) intentionally stays undeployed — that's
    # the cap doing its job, not a bug. It shows up as uninvested buying power, not
    # a symbol getting more than effective_max.
    return clamped


def compute_conviction_weights(symbols, conviction_scores, risk_multiplier=1.0, total_override=None):
    effective_total = total_override if total_override is not None else TOTAL_RISK_PCT * risk_multiplier
    effective_min   = MIN_RISK_PCT   * risk_multiplier
    effective_max   = MAX_RISK_PCT   * risk_multiplier

    if not conviction_scores or len(symbols) == 0:
        equal = effective_total / len(symbols)
        return _clamp_allocations({s: equal for s in symbols}, effective_min, effective_max)

    scores = [conviction_scores.get(s, 0.0) for s in symbols]

    if len(set(scores)) == 1 or sum(s for s in scores if s > 0) == 0:
        equal = effective_total / len(symbols)
        return _clamp_allocations({s: equal for s in symbols}, effective_min, effective_max)

    min_score = min(scores)
    shifted   = [s - min_score for s in scores]
    total     = sum(shifted)

    if total == 0:
        equal = effective_total / len(symbols)
        return _clamp_allocations({s: equal for s in symbols}, effective_min, effective_max)

    raw = {s: (shifted[i] / total) * effective_total
           for i, s in enumerate(symbols)}

    return _clamp_allocations(raw, effective_min, effective_max)


def get_position_size(symbol, risk_pct):
    """Returns (shares, price) — price is reused by execute_trade to compute the
    broker-level stop price without a second quote fetch."""
    try:
        account         = api.get_account()
        portfolio_value = float(account.portfolio_value)
        risk_amount     = portfolio_value * risk_pct
        quote           = api.get_latest_trade(symbol)
        price           = float(quote.price)
        shares          = int(risk_amount / price)
        # No more max(1, shares): a stock too pricey to buy at its allocation gets skipped
        # instead of forced into a 1-share position (Dec 14 2026).

        print(f"💼 Portfolio Value : ${portfolio_value:,.2f}")
        print(f"💵 Allocation      : {risk_pct*100:.2f}% = ${risk_amount:,.2f}")
        print(f"💲 {symbol} Price  : ${price:,.2f}")
        print(f"📦 Shares to Buy  : {shares}")
        return shares, price

    except Exception as e:
        print(f"Position sizing error for {symbol}: {e} — skipping (no blind 1-share buy)")
        return 0, None


def execute_trade(symbol, shares=None, risk_pct=None):
    try:
        price = None
        if shares is None:
            rp            = risk_pct if risk_pct is not None else 0.02
            shares, price = get_position_size(symbol, rp)
        else:
            # shares was passed explicitly (no sizing call) — still need a price to
            # compute the stop, so grab one directly.
            try:
                quote = api.get_latest_trade(symbol)
                price = float(quote.price)
            except Exception as e:
                print(f"⚠️ EXECUTOR AGENT: Could not fetch price for {symbol} to size stop-loss: {e}")

        if not shares or shares < 1:
            print(f"⏭️ EXECUTOR AGENT: Skipping {symbol} — allocation too small for even 1 share "
                  f"(or sizing failed).")
            return None

        stop_price = round(price * (1 - STOP_LOSS_PCT / 100), 2) if price else None

        order = None
        if stop_price:
            try:
                order = api.submit_order(
                    symbol=symbol,
                    qty=shares,
                    side="buy",
                    type="market",
                    time_in_force="gtc",   # was "day" — Alpaca applies one time_in_force to
                                            # BOTH legs of an OTO order, so "day" meant the
                                            # protective stop-loss silently expired at every
                                            # market close and never got resubmitted. Live
                                            # evidence: DASH's Aug 12 stop showed "expired" at
                                            # 3:00 PM that day while the position was still
                                            # held into Aug 13+ with zero broker-level
                                            # protection since. GTC keeps the stop-loss leg
                                            # alive for the whole hold, only ending when
                                            # exit_agent.py explicitly cancels it or it fills.
                    order_class="oto",
                    stop_loss=dict(stop_price=stop_price)
                )
                print(f"🛡️ EXECUTOR AGENT: Broker-level stop-loss attached at ${stop_price:.2f} "
                      f"(-{STOP_LOSS_PCT}% from ~${price:.2f}) — enforced by Alpaca even if the "
                      f"bot can't poll in time")
            except Exception as e:
                print(f"🚨 EXECUTOR AGENT WARNING: Could not attach broker-level stop-loss for "
                      f"{symbol} ({e}) — falling back to a plain market order. THIS POSITION "
                      f"HAS NO EXCHANGE-LEVEL STOP PROTECTION — only the bot's own polling-based "
                      f"exit logic will apply until it's caught up to on the next research cycle.")

        if order is None:
            order = api.submit_order(
                symbol=symbol,
                qty=shares,
                side="buy",
                type="market",
                time_in_force="day"
            )
            if not stop_price:
                print(f"🚨 EXECUTOR AGENT WARNING: Could not determine a stop price for {symbol} "
                      f"— submitted a plain market order with NO broker-level stop protection.")

        print(f"✅ EXECUTOR AGENT: Order placed!")
        print(f"   Symbol   : {symbol}")
        print(f"   Shares   : {shares}")
        print(f"   Order ID : {order.id}")
        return order

    except Exception as e:
        print(f"EXECUTOR AGENT ERROR for {symbol}: {e}")
        return None


def get_current_long_exposure():
    """Share of portfolio value already sitting in long positions (0.0-1.0)."""
    try:
        account = api.get_account()
        pv  = float(account.portfolio_value)
        lmv = float(account.long_market_value)
        return (lmv / pv) if pv > 0 else 0.0
    except Exception as e:
        print(f"⚠️ EXECUTOR AGENT: Could not read current exposure ({e}) — assuming 0%")
        return 0.0


def execute_trades(symbols, conviction_scores=None, risk_multiplier=1.0):
    """Places conviction-weighted buys. Returns the list of symbols that actually got an
    order submitted (skipped/failed ones are left out)."""
    if not symbols:
        print("EXECUTOR AGENT: No symbols to trade.")
        return []

    conviction_scores = conviction_scores or {}
    effective_min = MIN_RISK_PCT * risk_multiplier

    # Total cap counts what's already held, so the account never has more than
    # TOTAL_INVEST_PCT working at once, no matter how many days of buys stack up.
    already  = get_current_long_exposure()
    budget   = max(0.0, TOTAL_INVEST_PCT * risk_multiplier - already)
    print(f"\n💼 Exposure cap: {TOTAL_INVEST_PCT*risk_multiplier*100:.1f}% of account | "
          f"already invested: {already*100:.1f}% | room for new buys: {budget*100:.1f}%")

    if budget < effective_min:
        print(f"⏭️ EXECUTOR AGENT: Under {effective_min*100:.1f}% room left under the cap — no new buys.")
        return []

    # If the room can't give every pick at least the minimum, keep only the
    # highest-conviction picks that fit.
    ranked = sorted(symbols, key=lambda s: conviction_scores.get(s, 0.0), reverse=True)
    max_picks = max(1, int(budget / effective_min + 1e-9))
    if len(ranked) > max_picks:
        print(f"✂️ Room for only {max_picks} pick(s) at the {effective_min*100:.1f}% minimum — "
              f"dropping: {ranked[max_picks:]}")
        ranked = ranked[:max_picks]

    weights = compute_conviction_weights(ranked, conviction_scores,
                                         risk_multiplier=risk_multiplier,
                                         total_override=budget)
    # Never let clamping push the day's total over the room that's left.
    wsum = sum(weights.values())
    if wsum > budget and wsum > 0:
        weights = {s: w * budget / wsum for s, w in weights.items()}

    cooloff_label = f" [COOL-OFF/VIX: {risk_multiplier*100:.0f}% sizing]" if risk_multiplier < 1.0 else ""
    print(f"\n📊 CONVICTION-WEIGHTED ALLOCATION{cooloff_label}:")
    print(f"   Budget for today's picks: {budget*100:.1f}% of portfolio")
    for s in ranked:
        score = conviction_scores.get(s, 0.0)
        print(f"   {s}: {weights[s]*100:.2f}% allocation  "
              f"(backtest avg P&L: {score:+.2f}%)")

    placed = []
    for symbol in ranked:
        print(f"\n⚡ Executing: {symbol}")
        if execute_trade(symbol, risk_pct=weights[symbol]) is not None:
            placed.append(symbol)
    return placed


if __name__ == "__main__":
    test_symbols = ["CRM", "SNOW", "SHOP"]
    test_scores  = {"CRM": 0.12, "SNOW": 1.56, "SHOP": 1.12}

    print("Normal sizing (risk_multiplier=1.0):")
    weights = compute_conviction_weights(test_symbols, test_scores, risk_multiplier=1.0)
    for s, w in weights.items():
        print(f"  {s}: {w*100:.2f}%  (score: {test_scores[s]:+.2f}%)")
    print(f"  Total: {sum(weights.values())*100:.2f}%")

    print("\nCool-off sizing (risk_multiplier=0.5):")
    weights = compute_conviction_weights(test_symbols, test_scores, risk_multiplier=0.5)
    for s, w in weights.items():
        print(f"  {s}: {w*100:.2f}%  (score: {test_scores[s]:+.2f}%)")
    print(f"  Total: {sum(weights.values())*100:.2f}%")
