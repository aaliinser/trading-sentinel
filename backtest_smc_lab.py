#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backtest Script for Video Strategy (FIRE_FX):
- 15m Order Block breaking a swing high/low
- Price retraces into 15m OB
- Drop to 1m: identify last pullback/correction (inducement), wait for break of inducement (wick or body),
  identify 1m OB, wait for retest/touch of 1m OB, enter with SL below swing/OB and TP = 2 * risk (1:2 R:R).
"""

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None


def detect_swings(high: pd.Series, low: pd.Series, lookback: int = 3):
    """Simple fractal swing highs and swing lows."""
    swing_highs = []
    swing_lows = []
    n = len(high)
    for i in range(lookback, n - lookback):
        h_val = high.iloc[i]
        l_val = low.iloc[i]
        if h_val == high.iloc[i - lookback : i + lookback + 1].max() and (high.iloc[i - lookback : i] < h_val).any():
            swing_highs.append((i, float(h_val)))
        if l_val == low.iloc[i - lookback : i + lookback + 1].min() and (low.iloc[i - lookback : i] > l_val).any():
            swing_lows.append((i, float(l_val)))
    return swing_highs, swing_lows


def run_backtest(df_15m: pd.DataFrame, df_1m: pd.DataFrame, rr: float = 2.0, swing_lb: int = 3):
    """
    df_15m and df_1m must have DatetimeIndex (tz-aware UTC) and columns: Open, High, Low, Close.
    Returns (trades_df, summary_dict).
    """
    df_15m = df_15m.sort_index()
    df_1m = df_1m.sort_index()
    sh_15, _ = detect_swings(df_15m["High"], df_15m["Low"], lookback=swing_lb)

    trades = []
    used_15m_obs = set()

    for i in range(swing_lb + 1, len(df_15m) - 2):
        prev_sh = [lvl for idx, lvl in sh_15 if idx < i]
        if not prev_sh:
            continue
        target_high = prev_sh[-1]

        window_end = min(len(df_15m), i + 13)
        future_slice = df_15m.iloc[i + 1 : window_end]
        if future_slice.empty or future_slice["High"].max() <= target_high:
            continue

        ob_low = float(df_15m["Low"].iloc[i])
        ob_high = float(df_15m["High"].iloc[i])
        if (i, "BUY") in used_15m_obs:
            continue

        ob_start = df_15m.index[i]
        retrace_start = future_slice["High"].idxmax()
        retrace_end = df_15m.index[min(len(df_15m) - 1, window_end - 1)]

        sub_1m = df_1m[(df_1m.index >= retrace_start) & (df_1m.index <= retrace_end)]
        if len(sub_1m) < 15:
            continue

        touched = sub_1m[sub_1m["Low"] <= ob_high]
        if touched.empty:
            continue
        touch_time = touched.index[0]

        post_touch = df_1m[(df_1m.index >= touch_time) & (df_1m.index <= touch_time + pd.Timedelta(hours=2))]
        if len(post_touch) < 10:
            continue

        sh_1m, _ = detect_swings(post_touch["High"], post_touch["Low"], lookback=2)
        if not sh_1m:
            continue

        entered = False
        for k in range(2, len(post_touch) - 1):
            ind_candidates = [lvl for idx, lvl in sh_1m if idx < k]
            if not ind_candidates:
                continue
            ind_level = ind_candidates[-1]

            if post_touch["High"].iloc[k] > ind_level:
                leg_slice = post_touch.iloc[max(0, k - 5) : k]
                if leg_slice.empty:
                    continue
                m1_ob_idx = int(np.argmin(leg_slice["Low"].values))
                m1_ob_row = leg_slice.iloc[m1_ob_idx]
                m1_entry = float(m1_ob_row["High"])
                m1_sl = float(min(m1_ob_row["Low"], ob_low))
                risk = m1_entry - m1_sl
                if risk <= 0:
                    continue
                tp = m1_entry + rr * risk
                after_bos = post_touch.iloc[k + 1 :]
                retests = after_bos[after_bos["Low"] <= m1_entry]
                if retests.empty:
                    break
                fill_pos = post_touch.index.get_loc(retests.index[0])
                outcome_slice = post_touch.iloc[fill_pos + 1 :]
                if outcome_slice.empty:
                    break

                outcome = "OPEN"
                r_mult = 0.0
                for _, bar in outcome_slice.iterrows():
                    hit_sl = float(bar["Low"]) <= m1_sl
                    hit_tp = float(bar["High"]) >= tp
                    if hit_sl and hit_tp:
                        outcome = "LOSS"
                        r_mult = -1.0
                        break
                    if hit_sl:
                        outcome = "LOSS"
                        r_mult = -1.0
                        break
                    if hit_tp:
                        outcome = "WIN"
                        r_mult = rr
                        break

                if outcome in ("WIN", "LOSS"):
                    trades.append({
                        "side": "BUY",
                        "ob_15m_time": ob_start,
                        "entry_time": retests.index[0],
                        "entry": m1_entry,
                        "sl": m1_sl,
                        "tp": tp,
                        "outcome": outcome,
                        "r_mult": r_mult,
                    })
                    used_15m_obs.add((i, "BUY"))
                    entered = True
                break
        if entered:
            continue

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        return trades_df, {"trades": 0, "win_rate": 0.0, "net_r": 0.0, "expectancy_r": 0.0}

    wins = int((trades_df["outcome"] == "WIN").sum())
    total = len(trades_df)
    net_r = float(trades_df["r_mult"].sum())
    return trades_df, {
        "trades": total,
        "wins": wins,
        "losses": total - wins,
        "win_rate": round(wins / total * 100.0, 2),
        "net_r": round(net_r, 2),
        "expectancy_r": round(net_r / total, 3),
    }


if __name__ == "__main__":
    if yf is None:
        print("Install yfinance or pass your 15m/1m CSV DataFrames into run_backtest(df_15m, df_1m).")
    else:
        sym = "EURUSD=X"
        m1 = yf.Ticker(sym).history(period="7d", interval="1m", auto_adjust=False, actions=False)
        m15 = yf.Ticker(sym).history(period="30d", interval="15m", auto_adjust=False, actions=False)
        if m1 is not None and not m1.empty and m15 is not None and not m15.empty:
            m1.index = pd.to_datetime(m1.index, utc=True)
            m15.index = pd.to_datetime(m15.index, utc=True)
            _, stats = run_backtest(m15, m1)
            print("Sample Backtest Summary:", stats)
        else:
            print("Could not fetch sample yfinance data; provide df_15m and df_1m directly.")
