#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Option 2 Research for Traditional FX: Longer History (5y D1 + 2y H4) for MEAN_REV_BB_RSI
- Fetches 5y of Daily (1d) and 2y of Hourly (1h -> resampled 4h) data via yfinance.
- Evaluates Train (70%) and Out-of-Sample Test (30%) expectancy (Avg R) and Net R after spread.
"""

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None

MAJOR_FX_PAIRS = [
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X",
    "USDCAD=X", "USDCHF=X", "NZDUSD=X", "EURJPY=X",
    "GBPJPY=X", "EURGBP=X", "AUDJPY=X", "EURAUD=X",
]

SURVIVORS_7_PAIRS = [
    "EURUSD=X", "GBPUSD=X", "EURGBP=X", "AUDUSD=X",
    "EURAUD=X", "AUDJPY=X", "EURJPY=X",
]


def _rsi(close: pd.Series, period: int = 14) -> np.ndarray:
    d = close.diff()
    g = d.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    l = (-d.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = g / l.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).to_numpy()


def _atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    c = df["Close"].astype(float)
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()


def sim_fx_trades(o, h, l, c, atr, long_sig, short_sig, sl_atr=1.2, tp_atr=1.8, max_bars=24, spread_atr=0.05):
    n = len(c)
    out_r = np.full(n, np.nan, dtype=float)
    idxs = np.where(long_sig | short_sig)[0]
    for i in idxs:
        entry_i = i + 1
        end_i = min(n - 1, entry_i + max_bars)
        if entry_i >= n - 1 or end_i <= entry_i:
            continue
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        entry_px = o[entry_i]
        risk_dist = sl_atr * a
        tp_dist = tp_atr * a
        cost_r = spread_atr / max(sl_atr, 1e-9)

        is_long = bool(long_sig[i])
        if is_long:
            sl_px = entry_px - risk_dist
            tp_px = entry_px + tp_dist
        else:
            sl_px = entry_px + risk_dist
            tp_px = entry_px - tp_dist

        realized = np.nan
        for j in range(entry_i, end_i + 1):
            if is_long:
                hit_sl = l[j] <= sl_px
                hit_tp = h[j] >= tp_px
                if hit_sl and hit_tp:
                    realized = -1.0 - cost_r
                    break
                if hit_sl:
                    realized = -1.0 - cost_r
                    break
                if hit_tp:
                    realized = (tp_dist / risk_dist) - cost_r
                    break
            else:
                hit_sl = h[j] >= sl_px
                hit_tp = l[j] <= tp_px
                if hit_sl and hit_tp:
                    realized = -1.0 - cost_r
                    break
                if hit_sl:
                    realized = -1.0 - cost_r
                    break
                if hit_tp:
                    realized = (tp_dist / risk_dist) - cost_r
                    break

        if not np.isfinite(realized):
            move = (c[end_i] - entry_px) if is_long else (entry_px - c[end_i])
            realized = (move / risk_dist) - cost_r

        out_r[i] = realized
    return out_r


def run_longer_history_tests(h1_2y: dict, d1_5y: dict, train_ratio: float = 0.7):
    configs = [
        ("H4_2Y_1.2_1.8_ALL12", h1_2y, "4h", 2.0, 30, 70, 1.2, 1.8, 24, set(MAJOR_FX_PAIRS)),
        ("H4_2Y_1.2_1.8_SURV7", h1_2y, "4h", 2.0, 30, 70, 1.2, 1.8, 24, set(SURVIVORS_7_PAIRS)),
        ("H4_2Y_1.5_2.25_ALL12", h1_2y, "4h", 2.0, 30, 70, 1.5, 2.25, 30, set(MAJOR_FX_PAIRS)),
        ("H4_2Y_BB1.5_RSI35_65", h1_2y, "4h", 1.5, 35, 65, 1.2, 1.8, 24, set(MAJOR_FX_PAIRS)),
        ("D1_5Y_1.2_1.8_ALL12", d1_5y, None, 2.0, 30, 70, 1.2, 1.8, 20, set(MAJOR_FX_PAIRS)),
        ("D1_5Y_1.2_1.8_SURV7", d1_5y, None, 2.0, 30, 70, 1.2, 1.8, 20, set(SURVIVORS_7_PAIRS)),
        ("D1_5Y_1.5_2.25_ALL12", d1_5y, None, 2.0, 30, 70, 1.5, 2.25, 25, set(MAJOR_FX_PAIRS)),
        ("D1_5Y_BB1.5_RSI35_65", d1_5y, None, 1.5, 35, 65, 1.2, 1.8, 20, set(MAJOR_FX_PAIRS)),
    ]

    rows = []
    for lbl, src, rule, bb_std, r_os, r_ob, sl_a, tp_a, max_b, sub_set in configs:
        tr_all, te_all = [], []
        pos_te = act_te = 0

        for sym, df_raw in src.items():
            if sym not in sub_set or df_raw is None or df_raw.empty:
                continue
            df = df_raw if rule is None else df_raw.resample(rule).agg({
                "Open": "first", "High": "max", "Low": "min", "Close": "last"
            }).dropna()
            if len(df) < 120:
                continue

            o = df["Open"].astype(float).to_numpy()
            h = df["High"].astype(float).to_numpy()
            l = df["Low"].astype(float).to_numpy()
            c_s = df["Close"].astype(float)
            c = c_s.to_numpy()

            rsi14 = _rsi(c_s, 14)
            atr14 = _atr(df, 14)
            sma20 = c_s.rolling(20).mean().to_numpy()
            sd20 = c_s.rolling(20).std(ddof=1).to_numpy()
            bb_u = sma20 + bb_std * sd20
            bb_l = sma20 - bb_std * sd20

            l_s = (c <= bb_l) & (rsi14 <= r_os)
            s_s = (c >= bb_u) & (rsi14 >= r_ob)

            r_arr = sim_fx_trades(o, h, l, c, atr14, l_s, s_s, sl_atr=sl_a, tp_atr=tp_a, max_bars=max_b, spread_atr=0.05)

            n = len(c)
            split = int(n * train_ratio)
            warmup = min(100, max(25, n // 6))
            tr_b = np.zeros(n, dtype=bool); tr_b[warmup:split] = True
            te_b = np.zeros(n, dtype=bool); te_b[split:n] = True

            valid = np.isfinite(r_arr)
            m_tr = valid & tr_b
            m_te = valid & te_b
            if m_tr.any():
                tr_all.append(r_arr[m_tr])
            if m_te.any():
                rp = r_arr[m_te]
                te_all.append(rp)
                act_te += 1
                if float(rp.mean()) > 0:
                    pos_te += 1

        if tr_all and te_all:
            a_tr = np.concatenate(tr_all)
            a_te = np.concatenate(te_all)
            rows.append({
                "config": lbl,
                "pos_te": f"{pos_te}/{act_te}",
                "tr_n": len(a_tr),
                "tr_exp_R": round(float(a_tr.mean()), 3),
                "tr_net_R": round(float(a_tr.sum()), 1),
                "te_n": len(a_te),
                "te_exp_R": round(float(a_te.mean()), 3),
                "te_net_R": round(float(a_te.sum()), 1),
                "tot_net_R": round(float(a_tr.sum() + a_te.sum()), 1),
            })

    df_out = pd.DataFrame(rows)
    if df_out.empty:
        return df_out
    return df_out.sort_values(by=["te_exp_R", "tr_exp_R"], ascending=False)


def fetch_basket(symbols, period: str, interval: str) -> dict:
    if yf is None:
        raise RuntimeError("yfinance required")
    out = {}
    for s in symbols:
        try:
            df = yf.Ticker(s).history(period=period, interval=interval, auto_adjust=False, actions=False)
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [str(c[0]) for c in df.columns]
            cols = ["Open", "High", "Low", "Close"]
            if not all(col in df.columns for col in cols):
                continue
            df = df[cols].copy()
            df.index = pd.to_datetime(df.index, utc=True)
            df = df[~df.index.duplicated(keep="last")].sort_index().dropna()
            if not df.empty:
                out[s] = df
        except Exception:
            continue
    return out


if __name__ == "__main__":
    if yf is not None:
        h1_map = fetch_basket(MAJOR_FX_PAIRS, period="2y", interval="1h")
        d1_map = fetch_basket(MAJOR_FX_PAIRS, period="5y", interval="1d")
        print(f"Loaded H1 (2y): {len(h1_map)} pairs | Loaded D1 (5y): {len(d1_map)} pairs")
        res = run_longer_history_tests(h1_map, d1_map)
        print(res.to_string(index=False))
