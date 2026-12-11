import os
import time
import alpaca_trade_api as tradeapi
from dotenv import load_dotenv

load_dotenv()

api = tradeapi.REST(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_SECRET_KEY"),
    os.getenv("ALPACA_BASE_URL")
)

# How long to wait for Alpaca to confirm a cancel before giving up on the exit.
# Dec 11: a flat 1-second sleep wasn't enough — MOD's stop was still "pending_cancel",
# its 13 shares were still held by it, and close_position() was rejected with
# "insufficient qty available (requested: 13, available: 0)". The stop was gone, the
# sale never happened, and the position sat with no broker-level protection.
CANCEL_CONFIRM_TIMEOUT_SEC = 15
CANCEL_POLL_INTERVAL_SEC   = 0.5
TERMINAL_ORDER_STATES      = {"canceled", "filled", "expired", "rejected", "done_for_day"}


def _position_qty(symbol):
    """Shares currently held, or 0 if there's no position."""
    try:
        return float(api.get_position(symbol).qty)
    except Exception:
        return 0.0


def _wait_for_terminal(order_id):
    """Poll until Alpaca reports the order as finished. Returns its final status, or
    None if it never got there within the timeout."""
    deadline = time.time() + CANCEL_CONFIRM_TIMEOUT_SEC
    while time.time() < deadline:
        try:
            status = api.get_order(order_id).status
            if status in TERMINAL_ORDER_STATES:
                return status
        except Exception:
            pass
        time.sleep(CANCEL_POLL_INTERVAL_SEC)
    return None


def cancel_open_orders(symbol):
    """
    Cancels open orders for this symbol before closing — mainly the broker-level GTC
    stop that executor_agent.py attaches at entry. Alpaca won't sell shares that a
    working stop order is holding, so the cancel has to be CONFIRMED, not just sent.

    Returns (all_confirmed, stop_prices) — stop_prices are the stop levels that were
    cancelled, so they can be put back if the exit fails.
    """
    stop_prices = []
    try:
        open_orders = api.list_orders(status="open", symbols=[symbol])
    except Exception as e:
        print(f"EXIT AGENT: Could not list open orders for {symbol} ({e})")
        return False, stop_prices

    all_confirmed = True
    for order in open_orders:
        if order.side == "sell" and order.type in ("stop", "stop_limit") and order.stop_price:
            stop_prices.append(float(order.stop_price))
        try:
            api.cancel_order(order.id)
        except Exception as e:
            print(f"EXIT AGENT: Cancel request failed for {order.id} ({symbol}): {e}")
        final = _wait_for_terminal(order.id)
        if final == "canceled":
            print(f"EXIT AGENT: Cancel confirmed for {order.id} ({order.side} {order.type}) on {symbol}")
        elif final == "filled":
            print(f"EXIT AGENT: {order.id} ({order.side} {order.type}) on {symbol} FILLED before "
                  f"the cancel landed — broker stop already closed it")
        elif final:
            print(f"EXIT AGENT: {order.id} on {symbol} ended as '{final}'")
        else:
            print(f"EXIT AGENT: Cancel NOT confirmed for {order.id} on {symbol} "
                  f"within {CANCEL_CONFIRM_TIMEOUT_SEC}s")
            all_confirmed = False
    return all_confirmed, stop_prices


def restore_stop(symbol, stop_price):
    """Re-attach a GTC broker stop on whatever shares are still held. Used when an exit
    fails after the original stop was cancelled, so the position is never left without
    exchange-level protection overnight."""
    qty = _position_qty(symbol)
    if qty <= 0 or not stop_price:
        return False
    try:
        api.submit_order(symbol=symbol, qty=int(qty) if qty == int(qty) else qty,
                         side="sell", type="stop", stop_price=round(stop_price, 2),
                         time_in_force="gtc")
        print(f"🛡️ EXIT AGENT: Broker stop RESTORED on {symbol} at ${stop_price:.2f} ({qty:g} sh)")
        return True
    except Exception as e:
        print(f"⚠️ EXIT AGENT: Could not restore stop on {symbol}: {e} — position is UNPROTECTED")
        return False


def exit_trade(symbol):
    """
    Close the whole position. Returns True if the shares are gone (sold by us, or the
    broker stop filled first), False if the position is still open — in which case the
    original broker stop has been put back, and the caller should keep tracking it and
    try again on the next check rather than recording an exit.
    """
    confirmed, stop_prices = cancel_open_orders(symbol)

    if _position_qty(symbol) <= 0:
        print(f"EXIT AGENT: {symbol} no longer held (broker stop filled) — nothing to sell")
        return True

    if confirmed:
        for attempt in (1, 2):
            try:
                api.close_position(symbol)
                print(f"EXIT AGENT: Position closed!")
                print(f"Symbol: {symbol} sold successfully")
                return True
            except Exception as e:
                print(f"EXIT AGENT ERROR (attempt {attempt}): {e}")
                if _position_qty(symbol) <= 0:
                    return True
                time.sleep(2)

    # Exit failed and the shares are still held — don't leave them naked.
    if stop_prices:
        restore_stop(symbol, max(stop_prices))
    else:
        print(f"⚠️ EXIT AGENT: {symbol} exit failed and there was no stop to restore")
    return False


if __name__ == "__main__":
    exit_trade("MSFT")
