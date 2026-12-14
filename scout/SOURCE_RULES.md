# Scout source rules (agreed with Ben, Dec 14 2026)

The scout only takes ideas from **verified** sources. Anything else is ignored, no matter
how good it sounds.

## Allowed
1. **Published research.** Academic studies tested on long stretches of market data and
   checked by other researchers (journals, working papers with data and method shown).
2. **Broker-verified track records.** Results pulled directly from a real brokerage
   account by the platform, so they can't be typed in or cherry-picked.
3. **Public code.** Strategies whose code is published, so the scout can run them itself.
   These count as verified only by our own backtest, not by the author's claims.

## Never allowed
- Reddit, YouTube, X/Twitter, Discord, forum posts
- Screenshots of P&L or account balances
- Paid courses, signal sellers, newsletters selling picks
- Any "I made X% last month" claim that can't be checked

## Every idea, even from an allowed source
1. Must be backtested with `scout/idea_tester.py` against the bot's real trades.
2. Must be tested at several settings. If small changes swing it between better and
   worse (like the anti-chase filter on Dec 14), it is reported as NOT RELIABLE.
3. Must change at least 10 trades, or it is reported as TOO FEW TRADES.
4. Longs and shorts are tested and reported separately.
5. Goes to Ben as a suggestion only. Nothing goes live without his OK.
