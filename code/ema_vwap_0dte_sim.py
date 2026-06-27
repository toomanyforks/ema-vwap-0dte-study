"""EMA9 x VWAP cross -> 0DTE ATM option with SL 20% / TP 2x. Faithful payoff sim.

Signal : 5m EMA9 vs session VWAP cross, gated 9:30-11:30 / 13:00-14:30 ET. Both dirs.
Entry  : next 5m bar open (causal). Buy ATM 0DTE (call if long, put if short).
Path   : reprice option each 1-MINUTE bar via Black-Scholes, T = time-to-16:00.
Exit   : premium >= 2.0*P0 (TP +100%) | premium <= 0.8*P0 (SL -20%) | 16:00 intrinsic.
Costs  : round-trip spread haircut (default 4%).
IV     : per-ticker trailing realized vol (annualized), with a sensitivity band.

This tests EXPECTANCY under the asymmetric exit (breakeven WR ~17%), not just WR.

Usage: python3 ema_vwap_0dte_sim.py [IVMULT] TICKER...
"""
from __future__ import annotations
import sys, warnings, math
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
# --- DATA DEPENDENCY -------------------------------------------------------
# Supply 1-minute OHLCV bars however you like (yfinance, Polygon, your broker).
#   load(ticker, start, end) -> DataFrame[open,high,low,close,volume],
#                               DatetimeIndex in US/Eastern wall-clock (tz-naive)
# The two helpers below are generic and need no editing.
from data_loader import load  # <- you implement this one


def rth_only(df):
    """Regular trading hours, 09:30-15:59 ET."""
    return df.between_time("09:30", "15:59")


def resample(df, rule):
    o = df.resample(rule).agg({"open": "first", "high": "max", "low": "min",
                               "close": "last", "volume": "sum"})
    return o.dropna(subset=["open", "high", "low", "close"], how="all")
# --------------------------------------------------------------------------

warnings.filterwarnings("ignore")
MAX_WORKERS = 8
START, END = "2024-01-01", "2025-12-31"
WIN = [("09:30", "11:30"), ("13:00", "14:30")]
TP_MULT, SL_MULT = 2.0, 0.80          # +100% / -20% of entry premium
SPREAD_RT = 0.04                       # round-trip option spread haircut
CLOSE_T = pd.Timestamp("16:00").time()
TRAD_YEAR_HOURS = 252 * 6.5

DEFAULT = ["SPY", "AAPL", "NVDA", "TSLA"]
from scipy.stats import norm


def in_window(t):
    tt = t.time()
    return any(pd.Timestamp(a).time() <= tt < pd.Timestamp(b).time() for a, b in WIN)


def session_vwap(day):
    tp = (day["high"] + day["low"] + day["close"]) / 3.0
    return (tp * day["volume"]).cumsum() / day["volume"].cumsum().replace(0, np.nan)


def bs(S, K, T, sigma, call=True):
    """Vectorized Black-Scholes (r=0). S,T arrays; K,sigma scalars."""
    S = np.asarray(S, float)
    T = np.maximum(np.asarray(T, float), 1e-9)
    vt = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + 0.5 * sigma * sigma * T) / vt
    d2 = d1 - vt
    if call:
        return S * norm.cdf(d1) - K * norm.cdf(d2)
    return K * norm.cdf(-d2) - S * norm.cdf(-d1)


def run_ticker(tkr, ivmult):
    raw = load(tkr, START, END)
    if raw.empty:
        return tkr, []
    m1 = rth_only(raw)
    # per-ticker annualized vol from daily closes (robust)
    daily = m1["close"].resample("1D").last().dropna()
    daily = daily[daily > 0]
    ret = daily.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    rv = ret.std() * math.sqrt(252) if len(ret) > 20 else np.nan
    if not np.isfinite(rv) or rv <= 0:
        rv = 0.30   # fallback
    iv = float(np.clip(rv, 0.10, 2.5)) * ivmult
    b5 = resample(m1, "5min")

    out = []
    for day, d5 in b5.groupby(b5.index.normalize()):
        if len(d5) < 12:
            continue
        d1 = m1[m1.index.normalize() == day]
        if d1.empty:
            continue
        c1 = d1["close"]
        o1 = d1["open"]
        close_dt = pd.Timestamp(day) + pd.Timedelta(hours=16)
        d5 = d5.copy()
        d5["ema9"] = d5["close"].ewm(span=9, adjust=False).mean()
        d5["vwap"] = session_vwap(d5)
        diff = d5["ema9"] - d5["vwap"]
        prev = diff.shift(1)
        sig = pd.Series(0, index=d5.index)
        sig[(diff > 0) & (prev <= 0)] = 1
        sig[(diff < 0) & (prev >= 0)] = -1
        idx5 = d5.index
        for i in range(len(d5) - 1):
            s = int(sig.iloc[i])
            if s == 0 or not in_window(idx5[i]):
                continue
            entry_ts = idx5[i + 1]
            S0 = o1.asof(entry_ts)
            if not np.isfinite(S0) or S0 <= 0:
                continue
            # path = 1m closes from just after entry to close
            path = c1[(c1.index > entry_ts) & (c1.index <= close_dt)]
            if len(path) < 2:
                continue
            S = path.values
            # price-sanity guard: drop bad prints (intraday can't move >2x); skip corrupt paths
            if np.any(~np.isfinite(S)) or np.any(S <= 0) or S.max() > 2 * S0 or S.min() < 0.5 * S0:
                continue
            secs = (close_dt - path.index).total_seconds()
            T = np.maximum(secs / 3600.0 / TRAD_YEAR_HOURS, 1e-9)
            call = (s == 1)
            T0 = max((close_dt - entry_ts).total_seconds() / 3600.0 / TRAD_YEAR_HOURS, 1e-9)
            P0 = float(bs(S0, S0, T0, iv, call))
            if P0 <= 1e-6:
                continue
            prem = bs(S, S0, T, iv, call)          # vectorized along path
            # barrier hits
            tp_hit = np.where(prem >= TP_MULT * P0)[0]
            sl_hit = np.where(prem <= SL_MULT * P0)[0]
            ti = tp_hit[0] if len(tp_hit) else len(S)
            si = sl_hit[0] if len(sl_hit) else len(S)
            if ti < si and ti < len(S):
                exit_prem = TP_MULT * P0
                reason = "TP"
            elif si < len(S):
                exit_prem = SL_MULT * P0
                reason = "SL"
            else:
                exit_prem = max((S[-1] - S0) if call else (S0 - S[-1]), 0.0)  # intrinsic at close
                reason = "EOD"
            # spread haircut: pay half each leg
            gross = exit_prem / P0
            net = gross * (1 - SPREAD_RT / 2) / (1 + SPREAD_RT / 2) - 1.0
            out.append((s, reason, net, iv))
    return tkr, out


def main():
    args = sys.argv[1:]
    ivmult = 1.0
    if args and args[0].replace(".", "", 1).isdigit():
        ivmult = float(args[0]); args = args[1:]
    tickers = args or DEFAULT
    rows = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(run_ticker, t, ivmult): t for t in tickers}
        done = 0
        for f in as_completed(futs):
            tkr, o = f.result()
            rows.extend([(tkr,) + r for r in o])
            done += 1
            print(f"[{done}/{len(tickers)}] {tkr:6s} trades={len(o)}", flush=True)

    df = pd.DataFrame(rows, columns=["tkr", "dir", "reason", "net", "iv"])
    if df.empty:
        print("NO TRADES"); return
    df.to_parquet("odte_trades.parquet")
    print(f"\nIV mult={ivmult}  spread_rt={SPREAD_RT*100:.0f}%  TP=+100% SL=-20%  ATM 0DTE")
    print(f"avg per-ticker IV used: {df['iv'].mean()*100:.0f}% annualized")
    print("=" * 78)

    def rep(sub, lbl):
        if sub.empty:
            return
        net = sub["net"].values
        wr = (net > 0).mean() * 100
        tp = (sub["reason"] == "TP").mean() * 100
        sl = (sub["reason"] == "SL").mean() * 100
        eod = (sub["reason"] == "EOD").mean() * 100
        print(f"{lbl:14s} n={len(sub):6d}  WR={wr:5.1f}%  "
              f"mean={net.mean()*100:+7.2f}%  med={np.median(net)*100:+7.2f}%  "
              f"TP%={tp:4.1f} SL%={sl:4.1f} EOD%={eod:4.1f}  "
              f"$500->{500*(1+net.mean()):.0f} (x{len(sub)}={500*net.sum():+.0f})")

    rep(df, "ALL")
    rep(df[df["dir"] == 1], "  LONG")
    rep(df[df["dir"] == -1], "  SHORT")
    print("\nExpectancy check: breakeven WR for +100/-20 = 16.7%")
    print("\nPer-ticker:")
    for t in tickers:
        rep(df[df["tkr"] == t], "  " + t)


if __name__ == "__main__":
    main()
