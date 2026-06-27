# Does the "5-Minute EMA9 × VWAP" 0DTE Options Strategy Have an Edge?

**A causal backtest of 28,335 signals across 38 U.S. equities, 2024–2025.**

📄 **[Read the full report (PDF)](report.pdf)** · Methodology + complete results · Reproducible

---

## TL;DR — No.

A popular trading-video setup says: on the 5-minute chart, go **long when the 9-EMA crosses above VWAP** and **short when it crosses below**, but only during the **first two hours (9:30–11:30 ET)** or **1:00–2:30 pm ET**, trading **same-day-expiry (0DTE) options** with a **20% stop** and a **2× take-profit**.

Tested faithfully and causally over two years:

- **No directional edge on the underlying.** Win rate sits at ~49% across every hold from 5 to 30 minutes — statistically **indistinguishable from random entries in the same time windows** (within ±2.4 points). Median move per trade ≈ 0.00%.
- **The 0DTE trade loses decisively.** Modeled as the real strategy (buy ATM 0DTE, +100% TP / −20% SL), it returns a **mean of −10.1% per trade at a 12.1% win rate** — below the ~20% breakeven the asymmetric payoff requires after costs. The **−20% stop is hit on 87% of trades**; the +100% target on only **10%**.
- **Robust to assumptions.** Negative across an implied-volatility sensitivity band (IV ×0.7 / ×1.0 / ×1.3) and across **all 38 names** individually.

## Why it fails

1. **The signal has no predictive content.** EMA9 and VWAP both lag price; their crossover in the morning range fires constantly and the "first two hours" is exactly when the two lines whip back and forth most.
2. **Buying options on a coin flip is negative-sum.** A fairly-priced option carries a positive theta cost. On a directionless signal, a stop/target rule only *reshapes* the P&L distribution — it can't change its sign. The asymmetric 5:1 payoff lowers the needed win rate to ~20%, but a 0DTE stop this tight gets tripped by decay and microstructure, not just adverse direction, so the realized rate (12.1%) never reaches it.

## Results at a glance

**0DTE option trade (+100% TP / −20% SL), IV sensitivity band:**

| IV setting | n | Win rate | Mean / trade | TP-hit | SL-hit |
|---|--:|--:|--:|--:|--:|
| ×0.7 (24% IV) | 28,335 | 16.8% | −4.12% | 16.1% | 83.1% |
| ×1.0 (35% IV) | 28,335 | 12.1% | −10.11% | 10.2% | 87.4% |
| ×1.3 (45% IV) | 28,335 | 9.2% | −14.23% | 6.1% | 90.1% |

**Underlying directional gate (representative holds):**

| Dir | Hold | n | Win rate | WR vs random-in-window |
|---|--:|--:|--:|--:|
| Both | 5m | 29,816 | 48.6% | −1.4 |
| Both | 20m | 29,818 | 49.3% | −0.7 |
| Both | 30m | 29,815 | 49.4% | −0.6 |

Full per-name tables, the shuffle-null control, the volatility sensitivity, and a data-integrity note (one corrupt-data false positive, investigated and excluded) are in the **[PDF](report.pdf)**.

## Method (short version)

- One-minute OHLCV bars, regular-trading-hours, Jan 2024 – Dec 2025, 38 liquid U.S. equities (SPY + 37 single names).
- Signal on 5-minute bars (EMA9 vs session-anchored VWAP); **strictly causal** — read on a *closed* bar, filled at the *next* bar's open, no look-ahead.
- **Test A:** fixed-time exits (5/7/10/15/20/30 min) measuring directional edge vs a random-in-window shuffle-null.
- **Test B:** buy ATM 0DTE option, reprice every minute with Black–Scholes (time-to-16:00 decay), exit at +100% / −20% / close, 4% round-trip spread, with an IV sensitivity band.

## Reproducing it

The analysis code is in [`code/`](code/). It depends only on a `load(ticker, start, end)` function returning 1-minute OHLCV bars — implement [`code/data_loader.py`](code/data_loader.py) against any data source you have. The signal logic, Black–Scholes pricing, and exit simulation are fully contained in the two scripts.

---

*Figures are gross of taxes and financing; the option leg includes a modeled 4% round-trip spread. This document concerns only the public strategy described and is **not investment advice**.*
