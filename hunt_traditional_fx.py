#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Traditional FX Strategy Hunt (SL/TP with ATR & R-Multiple Evaluation)
- Tests 6 traditional FX families across SL/TP ratios on H1 (2y history)
  across major FX pairs, deducting a spread cost and separating Train/Test.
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


def sim_fx_trades(o, h, l, c, atr, long_sig, short_sig, sl_atr=1.5, tp_atr=2.25, max_bars=48, spread_atr=0.05):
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


def evaluate_fx_families(dfs_by_pair: dict, train_ratio: float = 0.7):
    sl_tp_configs = [
        (1.2, 1.8, 36),
        (1.5, 2.25, 48),
        (1.5, 3.0, 60),
    ]

    prepped = []
    for sym, df in dfs_by_pair.items():
        if df is None or len(df) < 260:
            continue
        o = df["Open"].astype(float).to_numpy()
        h = df["High"].astype(float).to_numpy()
        l = df["Low"].astype(float).to_numpy()
        c_s = df["Close"].astype(float)
        c = c_s.to_numpy()

        ema20 = c_s.ewm(span=20, adjust=False).mean().to_numpy()
        ema50 = c_s.ewm(span=50, adjust=False).mean().to_numpy()
        ema200 = c_s.ewm(span=200, adjust=False).mean().to_numpy()
        rsi14 = _rsi(c_s, 14)
        atr14 = _atr(df, 14)
        atr_avg50 = pd.Series(atr14).rolling(50).mean().to_numpy()

        sma20 = c_s.rolling(20).mean().to_numpy()
        sd20 = c_s.rolling(20).std(ddof=1).to_numpy()
        bb_u = sma20 + 2.0 * sd20
        bb_l = sma20 - 2.0 * sd20

        hh20 = df["High"].astype(float).shift(1).rolling(20).max().bfill().to_numpy()
        ll20 = df["Low"].astype(float).shift(1).rolling(20).min().bfill().to_numpy()

        body = c - o
        rng = np.maximum(h - l, 1e-12)
        up_wick = h - np.maximum(o, c)
        dn_wick = np.minimum(o, c) - l
        pin_l = (dn_wick >= 2.0 * np.abs(body)) & (dn_wick >= 0.5 * rng)
        pin_s = (up_wick >= 2.0 * np.abs(body)) & (up_wick >= 0.5 * rng)

        n = len(c)
        split = int(n * train_ratio)
        warmup = min(210, max(50, n // 5))
        tr_b = np.zeros(n, dtype=bool); tr_b[warmup:split] = True
        te_b = np.zeros(n, dtype=bool); te_b[split:n] = True

        prepped.append({
            "sym": sym, "o": o, "h": h, "l": l, "c": c,
            "ema20": ema20, "ema50": ema50, "ema200": ema200,
            "rsi14": rsi14, "atr14": atr14, "atr_avg50": atr_avg50,
            "bb_u": bb_u, "bb_l": bb_l, "hh20": hh20, "ll20": ll20,
            "pin_l": pin_l, "pin_s": pin_s,
            "tr_b": tr_b, "te_b": te_b,
        })

    families = [
        "EMA_TREND_PULLBACK",
        "DONCHIAN_BREAKOUT",
        "PINBAR_TREND_REJ",
        "VOL_EXPANSION_BREAK",
        "MEAN_REV_BB_RSI",
        "EMA_CROSS_MOMENTUM",
    ]

    summary_rows = []
    for fam in families:
        for sl_a, tp_a, max_b in sl_tp_configs:
            tr_all, te_all = [], []
            pos_te_pairs = 0
            act_te_pairs = 0

            for p in prepped:
                c = p["c"]
                if fam == "EMA_TREND_PULLBACK":
                    l_s = (c > p["ema50"]) & (p["ema50"] > p["ema200"]) & (p["rsi14"] <= 40) & (c <= p["ema20"] + 0.3 * p["atr14"])
                    s_s = (c < p["ema50"]) & (p["ema50"] < p["ema200"]) & (p["rsi14"] >= 60) & (c >= p["ema20"] - 0.3 * p["atr14"])
                elif fam == "DONCHIAN_BREAKOUT":
                    l_s = (c > p["hh20"]) & (p["ema50"] > p["ema200"])
                    s_s = (c < p["ll20"]) & (p["ema50"] < p["ema200"])
                elif fam == "PINBAR_TREND_REJ":
                    l_s = p["pin_l"] & (p["ema20"] > p["ema200"]) & (p["rsi14"] <= 45)
                    s_s = p["pin_s"] & (p["ema20"] < p["ema200"]) & (p["rsi14"] >= 55)
                elif fam == "VOL_EXPANSION_BREAK":
                    vol_ok = p["atr14"] >= 1.2 * p["atr_avg50"]
                    l_s = vol_ok & (c > p["hh20"])
                    s_s = vol_ok & (c < p["ll20"])
                elif fam == "MEAN_REV_BB_RSI":
                    l_s = (c <= p["bb_l"]) & (p["rsi14"] <= 30)
                    s_s = (c >= p["bb_u"]) & (p["rsi14"] >= 70)
                else:
                    ema20_s = pd.Series(p["ema20"])
                    ema50_s = pd.Series(p["ema50"])
                    cross_up = ((ema20_s > ema50_s) & (ema20_s.shift(1) <= ema50_s.shift(1))).fillna(False).to_numpy()
                    cross_dn = ((ema20_s < ema50_s) & (ema20_s.shift(1) >= ema50_s.shift(1))).fillna(False).to_numpy()
                    vol_ok = p["atr14"] >= 1.0 * p["atr_avg50"]
                    l_s = cross_up & (p["ema50"] > p["ema200"]) & vol_ok
                    s_s = cross_dn & (p["ema50"] < p["ema200"]) & vol_ok

                r_arr = sim_fx_trades(
                    p["o"], p["h"], p["l"], p["c"], p["atr14"],
                    l_s, s_s, sl_atr=sl_a, tp_atr=tp_a, max_bars=max_b, spread_atr=0.05
                )
                valid = np.isfinite(r_arr)
                m_tr = valid & p["tr_b"]
                m_te = valid & p["te_b"]
                if m_tr.any():
                    tr_all.append(r_arr[m_tr])
                if m_te.any():
                    r_te_pair = r_arr[m_te]
                    te_all.append(r_te_pair)
                    act_te_pairs += 1
                    if float(r_te_pair.mean()) > 0:
                        pos_te_pairs += 1

            if tr_all and te_all:
                a_tr = np.concatenate(tr_all)
                a_te = np.concatenate(te_all)
                summary_rows.append({
                    "family": fam,
                    "sl/tp_atr": f"{sl_a}/{tp_a}",
                    "pos_te": f"{pos_te_pairs}/{act_te_pairs}",
                    "tr_n": len(a_tr),
                    "tr_exp_R": round(float(a_tr.mean()), 3),
                    "tr_net_R": round(float(a_tr.sum()), 1),
                    "te_n": len(a_te),
                    "te_exp_R": round(float(a_te.mean()), 3),
                    "te_net_R": round(float(a_te.sum()), 1),
                })

    df_res = pd.DataFrame(summary_rows)
    if df_res.empty:
        return df_res
    return df_res.sort_values(by=["te_exp_R", "tr_exp_R"], ascending=False)


def fetch_h1_basket(symbols=None, period: str = "2y") -> dict:
    if yf is None:
        raise RuntimeError("yfinance required")
    out = {}
    for s in (symbols or MAJOR_FX_PAIRS):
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
        data = fetch_h1_basket(MAJOR_FX_PAIRS, period="2y")
        print(f"Loaded {len(data)} pairs (H1, 2y)")
        res = evaluate_fx_families(data)
        print(res.to_string(index=False))
