"""EMA9 x VWAP cross — fixed TIME-EXIT grid (buy immediately, sell after N min).

Signal: 5m EMA9 vs session VWAP cross, gated to 9:30-11:30 / 13:00-14:30 ET.
Entry : next 5m bar open (causal). Each cross = independent event.
Exit  : fixed hold of N minutes, measured on 1-MINUTE bars (precise 5/7/10/...).
Grid  : horizon x direction. WR + median + mean. Shuffle-null per (dir,horizon).

Usage: python3 ema_vwap_timeexit_grid.py SPY AAPL NVDA TSLA
"""
from __future__ import annotations
import sys, warnings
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
HORIZONS = [5, 7, 10, 15, 20, 30]   # minutes

DEFAULT = ["SPY", "AAPL", "NVDA", "TSLA"]


def in_window(t):
    tt = t.time()
    return any(pd.Timestamp(a).time() <= tt < pd.Timestamp(b).time() for a, b in WIN)


def session_vwap(day):
    tp = (day["high"] + day["low"] + day["close"]) / 3.0
    return (tp * day["volume"]).cumsum() / day["volume"].cumsum().replace(0, np.nan)


def run_ticker(tkr):
    raw = load(tkr, START, END)
    if raw.empty:
        return tkr, [], {}
    m1 = rth_only(raw)
    b5 = resample(m1, "5min")
    trades = []           # (dir, horizon, ret)
    # null pool: per (horizon) list of forward N-min returns at in-window minutes
    null_pool = {h: [] for h in HORIZONS}

    for day, d5 in b5.groupby(b5.index.normalize()):
        if len(d5) < 12:
            continue
        d1 = m1[m1.index.normalize() == day]
        if d1.empty:
            continue
        opens1 = d1["open"]
        close1 = d1["close"]
        d5 = d5.copy()
        d5["ema9"] = d5["close"].ewm(span=9, adjust=False).mean()
        d5["vwap"] = session_vwap(d5)
        diff = d5["ema9"] - d5["vwap"]
        prev = diff.shift(1)
        up = (diff > 0) & (prev <= 0)
        dn = (diff < 0) & (prev >= 0)
        sig = pd.Series(0, index=d5.index)
        sig[up] = 1
        sig[dn] = -1
        idx5 = d5.index
        for i in range(len(d5) - 1):
            s = sig.iloc[i]
            if s == 0 or not in_window(idx5[i]):
                continue
            entry_ts = idx5[i + 1]                 # next 5m bar open
            ep = opens1.asof(entry_ts)
            if not np.isfinite(ep) or ep <= 0:
                continue
            for h in HORIZONS:
                xp = close1.asof(entry_ts + pd.Timedelta(minutes=h))
                if not np.isfinite(xp) or xp <= 0:
                    continue
                trades.append((int(s), h, (xp / ep - 1.0) * s))
        # null pool: every in-window 1m minute -> fwd N-min return (direction-agnostic magnitude)
        for ts in d1.index:
            if not in_window(ts):
                continue
            base = opens1.asof(ts)
            if not np.isfinite(base) or base <= 0:
                continue
            for h in HORIZONS:
                xp = close1.asof(ts + pd.Timedelta(minutes=h))
                if np.isfinite(xp) and xp > 0:
                    null_pool[h].append(xp / base - 1.0)
    null_pool = {h: np.array(v) for h, v in null_pool.items()}
    return tkr, trades, null_pool


def main():
    tickers = sys.argv[1:] or DEFAULT
    all_tr = []
    nulls = {h: [] for h in HORIZONS}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(run_ticker, t): t for t in tickers}
        done = 0
        for f in as_completed(futs):
            tkr, tr, npool = f.result()
            all_tr.extend(tr)
            for h in HORIZONS:
                if h in npool and len(npool[h]):
                    nulls[h].append(npool[h])
            done += 1
            print(f"[{done}/{len(tickers)}] {tkr:6s} events={len(tr)//len(HORIZONS)}", flush=True)

    df = pd.DataFrame(all_tr, columns=["dir", "h", "ret"])
    nulls = {h: (np.concatenate(v) if v else np.array([])) for h, v in nulls.items()}

    print("\nTickers:", ",".join(tickers))
    print("=" * 90)
    print(f"{'dir':5s}{'hold':>6s}{'n':>8s}{'WR%':>8s}{'med%':>9s}{'mean%':>9s}"
          f"{'nullWR%':>9s}{'WR-edge':>9s}{'z_mean':>8s}")
    print("-" * 90)
    for dname, dval in [("LONG", 1), ("SHORT", -1), ("BOTH", 0)]:
        for h in HORIZONS:
            sub = df[(df["h"] == h)] if dval == 0 else df[(df["h"] == h) & (df["dir"] == dval)]
            if sub.empty:
                continue
            r = sub["ret"].values
            wr = (r > 0).mean() * 100
            npool = nulls[h]
            if dval == 0:
                # null directionless: mix both signs equally -> WR of |move|>0 is ~50; compare magnitude
                nwr = 50.0
                nmean = 0.0
                nsd = npool.std() / np.sqrt(len(r)) if len(npool) else 1
            else:
                # directional null: apply this direction to random in-window moves
                nd = npool * dval
                nwr = (nd > 0).mean() * 100 if len(nd) else float("nan")
                nmean = nd.mean() if len(nd) else 0.0
                nsd = nd.std() / np.sqrt(len(r)) if len(nd) else 1
            z = (r.mean() - nmean) / (nsd + 1e-12)
            print(f"{dname:5s}{h:>5d}m{len(r):>8d}{wr:>8.1f}{np.median(r)*100:>9.3f}"
                  f"{r.mean()*100:>9.4f}{nwr:>9.1f}{wr-nwr:>+9.1f}{z:>+8.2f}")
        print("-" * 90)


if __name__ == "__main__":
    main()
