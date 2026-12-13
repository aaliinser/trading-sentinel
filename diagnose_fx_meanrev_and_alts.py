#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagnostic & Tuning Script for Traditional FX: MEAN_REV_BB_RSI (1.2/1.8) + Alternative SL/TP & H4
1. Breaks down MEAN_REV_BB_RSI (1.2/1.8) by pair, volatility regime (ATR), and distance from EMA200.
2. Tests alternative SL/TP ratios (1.0R, 1.2R) on H1 and resampled H4 timeframe.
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


def sim_fx_trades(o, h, l, c, atr, long_sig, short_sig, sl_atr=1.2, tp_atr=1.8, max_bars=48, spread_atr=0.05):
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


def analyze_mean_rev_diagnostics(dfs_by_pair: dict, train_ratio: float = 0.7):
    pair_rows = []
    reg_buckets = {
        "LOW_VOL (ATR < Avg50)": {"tr": [], "te": []},
        "HIGH_VOL (ATR >= Avg50)": {"tr": [], "te": []},
        "NEAR_EMA200 (<2.0 ATR)": {"tr": [], "te": []},
        "FAR_EMA200 (>=2.0 ATR)": {"tr": [], "te": []},
    }

    for sym, df in dfs_by_pair.items():
        if df is None or len(df) < 260:
            continue
        o = df["Open"].astype(float).to_numpy()
        h = df["High"].astype(float).to_numpy()
        l = df["Low"].astype(float).to_numpy()
        c_s = df["Close"].astype(float)
        c = c_s.to_numpy()

        rsi14 = _rsi(c_s, 14)
        atr14 = _atr(df, 14)
        atr_avg50 = pd.Series(atr14).rolling(50).mean().to_numpy()
        ema200 = c_s.ewm(span=200, adjust=False).mean().to_numpy()

        sma20 = c_s.rolling(20).mean().to_numpy()
        sd20 = c_s.rolling(20).std(ddof=1).to_numpy()
        bb_u = sma20 + 2.0 * sd20
        bb_l = sma20 - 2.0 * sd20

        l_s = (c <= bb_l) & (rsi14 <= 30)
        s_s = (c >= bb_u) & (rsi14 >= 70)

        r_arr = sim_fx_trades(o, h, l, c, atr14, l_s, s_s, sl_atr=1.2, tp_atr=1.8, max_bars=48, spread_atr=0.05)

        n = len(c)
        split = int(n * train_ratio)
        warmup = min(210, max(50, n // 5))
        tr_b = np.zeros(n, dtype=bool); tr_b[warmup:split] = True
        te_b = np.zeros(n, dtype=bool); te_b[split:n] = True

        valid = np.isfinite(r_arr)
        m_tr = valid & tr_b
        m_te = valid & te_b

        pair_rows.append({
            "pair": sym,
            "tr_n": int(m_tr.sum()),
            "tr_exp_R": round(float(r_arr[m_tr].mean()), 3) if m_tr.any() else np.nan,
            "tr_net_R": round(float(r_arr[m_tr].sum()), 1) if m_tr.any() else np.nan,
            "te_n": int(m_te.sum()),
            "te_exp_R": round(float(r_arr[m_te].mean()), 3) if m_te.any() else np.nan,
            "te_net_R": round(float(r_arr[m_te].sum()), 1) if m_te.any() else np.nan,
        })

        low_v = atr14 < atr_avg50
        high_v = atr14 >= atr_avg50
        dist_ema200 = np.abs(c - ema200) / np.maximum(atr14, 1e-12)
        near_e = dist_ema200 < 2.0
        far_e = dist_ema200 >= 2.0

        for b_name, b_mask in [
            ("LOW_VOL (ATR < Avg50)", low_v),
            ("HIGH_VOL (ATR >= Avg50)", high_v),
            ("NEAR_EMA200 (<2.0 ATR)", near_e),
            ("FAR_EMA200 (>=2.0 ATR)", far_e),
        ]:
            if (m_tr & b_mask).any():
                reg_buckets[b_name]["tr"].append(r_arr[m_tr & b_mask])
            if (m_te & b_mask).any():
                reg_buckets[b_name]["te"].append(r_arr[m_te & b_mask])

    df_pairs = pd.DataFrame(pair_rows).sort_values(by="te_net_R", ascending=False)

    reg_rows = []
    for b_name, d in reg_buckets.items():
        if d["tr"] and d["te"]:
            a_tr = np.concatenate(d["tr"])
            a_te = np.concatenate(d["te"])
            reg_rows.append({
                "regime": b_name,
                "tr_n": len(a_tr),
                "tr_exp_R": round(float(a_tr.mean()), 3),
                "tr_net_R": round(float(a_tr.sum()), 1),
                "te_n": len(a_te),
                "te_exp_R": round(float(a_te.mean()), 3),
                "te_net_R": round(float(a_te.sum()), 1),
            })
    df_reg = pd.DataFrame(reg_rows)
    return df_pairs, df_reg


def test_alternative_sl_tp_and_h4(dfs_by_pair_h1: dict, train_ratio: float = 0.7):
    alt_setups = [
        ("H1", None, "MEAN_REV_BB_RSI", 1.0, 1.0, 36),
        ("H1", None, "MEAN_REV_BB_RSI", 1.2, 1.44, 36),
        ("H1", None, "MEAN_REV_BB_RSI", 1.5, 1.8, 48),
        ("H1", None, "DONCHIAN_BREAKOUT", 1.0, 1.0, 36),
        ("H1", None, "DONCHIAN_BREAKOUT", 1.2, 1.44, 36),
        ("H4", "4h", "MEAN_REV_BB_RSI", 1.2, 1.8, 24),
        ("H4", "4h", "MEAN_REV_BB_RSI", 1.0, 1.0, 24),
        ("H4", "4h", "DONCHIAN_BREAKOUT", 1.5, 2.25, 30),
        ("H4", "4h", "DONCHIAN_BREAKOUT", 1.2, 1.8, 30),
    ]

    rows = []
    for tf_lbl, rule, fam, sl_a, tp_a, max_b in alt_setups:
        tr_all, te_all = [], []
        pos_te = act_te = 0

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
            ema50 = c_s.ewm(span=50, adjust=False).mean().to_numpy()
            ema200 = c_s.ewm(span=200, adjust=False).mean().to_numpy()

            sma20 = c_s.rolling(20).mean().to_numpy()
            sd20 = c_s.rolling(20).std(ddof=1).to_numpy()
            bb_u = sma20 + 2.0 * sd20
            bb_l = sma20 - 2.0 * sd20

            hh20 = df["High"].astype(float).shift(1).rolling(20).max().bfill().to_numpy()
            ll20 = df["Low"].astype(float).shift(1).rolling(20).min().bfill().to_numpy()

            if fam == "MEAN_REV_BB_RSI":
                l_s = (c <= bb_l) & (rsi14 <= 30)
                s_s = (c >= bb_u) & (rsi14 >= 70)
            else:
                l_s = (c > hh20) & (ema50 > ema200)
                s_s = (c < ll20) & (ema50 < ema200)

            r_arr = sim_fx_trades(o, h, l, c, atr14, l_s, s_s, sl_atr=sl_a, tp_atr=tp_a, max_bars=max_b, spread_atr=0.05)

            n = len(c)
            split = int(n * train_ratio)
            warmup = min(210, max(40, n // 5))
            tr_b = np.zeros(n, dtype=bool); tr_b[warmup:split] = True
            te_b = np.zeros(n, dtype=bool); te_b[split:n] = True

            valid = np.isfinite(r_arr)
            m_tr = valid & tr_b
            m_te = valid & te_b
            if m_tr.any():
                tr_all.append(r_arr[m_tr])
            if m_te.any():
                r_p = r_arr[m_te]
                te_all.append(r_p)
                act_te += 1
                if float(r_p.mean()) > 0:
                    pos_te += 1

        if tr_all and te_all:
            a_tr = np.concatenate(tr_all)
            a_te = np.concatenate(te_all)
            rows.append({
                "tf": tf_lbl,
                "family": fam,
                "sl/tp": f"{sl_a}/{tp_a}",
                "pos_te": f"{pos_te}/{act_te}",
                "tr_n": len(a_tr),
                "tr_exp_R": round(float(a_tr.mean()), 3),
                "tr_net_R": round(float(a_tr.sum()), 1),
                "te_n": len(a_te),
                "te_exp_R": round(float(a_te.mean()), 3),
                "te_net_R": round(float(a_te.sum()), 1),
            })

    df_alt = pd.DataFrame(rows)
    if df_alt.empty:
        return df_alt
    return df_alt.sort_values(by=["te_exp_R", "tr_exp_R"], ascending=False)


def fetch_h1(symbols=None, period: str = "2y") -> dict:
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
        h1_map = fetch_h1(MAJOR_FX_PAIRS, period="2y")
        print(f"Loaded {len(h1_map)} pairs (H1, 2y)")

        df_p, df_r = analyze_mean_rev_diagnostics(h1_map)
        print("\n=== MEAN_REV_BB_RSI (1.2/1.8) BY PAIR ===")
        print(df_p.to_string(index=False))

        print("\n=== MEAN_REV_BB_RSI (1.2/1.8) BY REGIME ===")
        print(df_r.to_string(index=False))

        print("\n=== ALTERNATIVE SL/TP & H4 TIMEFRAME ===")
        df_a = test_alternative_sl_tp_and_h4(h1_map)
        print(df_a.to_string(index=False))
