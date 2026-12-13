#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Option 1 Refinement for Traditional FX: MEAN_REV_BB_RSI (1.2/1.8)
Tests timeframes (H4, H1), regime filter (NEAR_EMA200 < 2.0 ATR),
and pair subsets (ALL_12, SURVIVORS_7, TOP_4) across Train (70%) and Test (30%).
"""

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None

ALL_12_PAIRS = [
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X",
    "USDCAD=X", "USDCHF=X", "NZDUSD=X", "EURJPY=X",
    "GBPJPY=X", "EURGBP=X", "AUDJPY=X", "EURAUD=X",
]

SURVIVORS_7_PAIRS = [
    "EURUSD=X", "GBPUSD=X", "EURGBP=X", "AUDUSD=X",
    "EURAUD=X", "AUDJPY=X", "EURJPY=X",
]

TOP_4_PAIRS = [
    "EURUSD=X", "GBPUSD=X", "EURGBP=X", "AUDUSD=X",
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


def sim_fx_trades(o, h, l, c, atr, long_sig, short_sig, sl_atr=1.2, tp_atr=1.8, max_bars=36, spread_atr=0.05):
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


def run_option1_refinements(dfs_by_pair_h1: dict, train_ratio: float = 0.7):
    subsets = [
        ("ALL_12", set(ALL_12_PAIRS)),
        ("SURVIVORS_7", set(SURVIVORS_7_PAIRS)),
        ("TOP_4", set(TOP_4_PAIRS)),
    ]
    tfs = [
        ("H4", "4h", 24),
        ("H1", None, 48),
    ]
    regime_modes = [
        ("ALL_REGIMES", False),
        ("NEAR_EMA200_LT_2.0ATR", True),
    ]

    rows = []
    for tf_lbl, rule, max_b in tfs:
        tf_prepped = {}
        for sym, df1 in dfs_by_pair_h1.items():
            if df1 is None or df1.empty:
                continue
            df = df1 if rule is None else df1.resample(rule).agg({
                "Open": "first", "High": "max", "Low": "min", "Close": "last"
            }).dropna()
            if len(df) < 250:
                continue

            o = df["Open"].astype(float).to_numpy()
            h = df["High"].astype(float).to_numpy()
            l = df["Low"].astype(float).to_numpy()
            c_s = df["Close"].astype(float)
            c = c_s.to_numpy()

            rsi14 = _rsi(c_s, 14)
            atr14 = _atr(df, 14)
            ema200 = c_s.ewm(span=200, adjust=False).mean().to_numpy()

            sma20 = c_s.rolling(20).mean().to_numpy()
            sd20 = c_s.rolling(20).std(ddof=1).to_numpy()
            bb_u = sma20 + 2.0 * sd20
            bb_l = sma20 - 2.0 * sd20

            base_long = (c <= bb_l) & (rsi14 <= 30)
            base_short = (c >= bb_u) & (rsi14 >= 70)
            near_ema = (np.abs(c - ema200) / np.maximum(atr14, 1e-12)) < 2.0

            n = len(c)
            split = int(n * train_ratio)
            warmup = min(210, max(40, n // 5))
            tr_b = np.zeros(n, dtype=bool); tr_b[warmup:split] = True
            te_b = np.zeros(n, dtype=bool); te_b[split:n] = True

            tf_prepped[sym] = {
                "o": o, "h": h, "l": l, "c": c, "atr14": atr14,
                "base_long": base_long, "base_short": base_short,
                "near_ema": near_ema, "tr_b": tr_b, "te_b": te_b,
            }

        for reg_name, use_near in regime_modes:
            for sub_name, sub_set in subsets:
                tr_all, te_all = [], []
                pos_te = act_te = 0

                for sym, d in tf_prepped.items():
                    if sym not in sub_set:
                        continue
                    if use_near:
                        l_s = d["base_long"] & d["near_ema"]
                        s_s = d["base_short"] & d["near_ema"]
                    else:
                        l_s = d["base_long"]
                        s_s = d["base_short"]

                    r_arr = sim_fx_trades(
                        d["o"], d["h"], d["l"], d["c"], d["atr14"],
                        l_s, s_s, sl_atr=1.2, tp_atr=1.8, max_bars=max_b, spread_atr=0.05
                    )
                    valid = np.isfinite(r_arr)
                    m_tr = valid & d["tr_b"]
                    m_te = valid & d["te_b"]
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
                        "tf": tf_lbl,
                        "regime": reg_name,
                        "subset": sub_name,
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


def fetch_h1(symbols=None, period: str = "2y") -> dict:
    if yf is None:
        raise RuntimeError("yfinance required")
    out = {}
    for s in (symbols or ALL_12_PAIRS):
        try:
            df = yf.Ticker(s).history(period=period, interval="1h", auto_adjust=False, actions=False)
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
        h1_data = fetch_h1(ALL_12_PAIRS, period="2y")
        print(f"Loaded {len(h1_data)} pairs (H1, 2y)")
        res = run_option1_refinements(h1_data)
        print(res.to_string(index=False))
