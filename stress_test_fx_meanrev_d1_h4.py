#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stress Test, Yearly Breakdown & Bot-Ready Signal Preview for Traditional FX:
- Tests D1 (5y) and H4 (2y) MEAN_REV_BB_RSI (SL=1.2x ATR, TP=1.8x ATR)
  under spread levels 0.05 / 0.10 / 0.15 ATR, by year, by pair, and latest bar.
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


def sim_fx_trades_with_meta(df: pd.DataFrame, long_sig: np.ndarray, short_sig: np.ndarray,
                            sl_atr: float = 1.2, tp_atr: float = 1.8, max_bars: int = 20,
                            spread_atr: float = 0.05):
    o = df["Open"].astype(float).to_numpy()
    h = df["High"].astype(float).to_numpy()
    l = df["Low"].astype(float).to_numpy()
    c = df["Close"].astype(float).to_numpy()
    atr = _atr(df, 14)
    idx_dt = df.index

    n = len(c)
    records = []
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
                if hit_sl or hit_tp:
                    realized = (-1.0 - cost_r) if hit_sl else ((tp_dist / risk_dist) - cost_r)
                    break
            else:
                hit_sl = h[j] >= sl_px
                hit_tp = l[j] <= tp_px
                if hit_sl or hit_tp:
                    realized = (-1.0 - cost_r) if hit_sl else ((tp_dist / risk_dist) - cost_r)
                    break

        if not np.isfinite(realized):
            move = (c[end_i] - entry_px) if is_long else (entry_px - c[end_i])
            realized = (move / risk_dist) - cost_r

        yr = int(idx_dt[i].year) if hasattr(idx_dt[i], "year") else 0
        records.append({
            "sig_idx": int(i),
            "sig_time": str(idx_dt[i]),
            "year": yr,
            "side": "LONG" if is_long else "SHORT",
            "r": float(realized),
        })

    return pd.DataFrame(records)


def build_bb_rsi_signals(df: pd.DataFrame, bb_std: float = 2.0, rsi_os: float = 30.0, rsi_ob: float = 70.0):
    c_s = df["Close"].astype(float)
    c = c_s.to_numpy()
    rsi14 = _rsi(c_s, 14)
    sma20 = c_s.rolling(20).mean().to_numpy()
    sd20 = c_s.rolling(20).std(ddof=1).to_numpy()
    bb_u = sma20 + bb_std * sd20
    bb_l = sma20 - bb_std * sd20
    l_s = (c <= bb_l) & (rsi14 <= rsi_os)
    s_s = (c >= bb_u) & (rsi14 >= rsi_ob)
    return l_s, s_s, rsi14, bb_l, bb_u


def run_stress_and_breakdown(h1_2y: dict, d1_5y: dict, train_ratio: float = 0.7):
    spread_rows = []
    for tf_lbl, src, rule, max_b in [
        ("D1_5Y", d1_5y, None, 20),
        ("H4_2Y", h1_2y, "4h", 24),
    ]:
        for sp_atr in [0.05, 0.10, 0.15]:
            tr_r, te_r = [], []
            for sym, raw in src.items():
                if raw is None or raw.empty:
                    continue
                df = raw if rule is None else raw.resample(rule).agg({
                    "Open": "first", "High": "max", "Low": "min", "Close": "last"
                }).dropna()
                if len(df) < 120:
                    continue
                l_s, s_s, _, _, _ = build_bb_rsi_signals(df)
                trades = sim_fx_trades_with_meta(df, l_s, s_s, 1.2, 1.8, max_b, spread_atr=sp_atr)
                if trades.empty:
                    continue
                n = len(df)
                split = int(n * train_ratio)
                warmup = min(100, max(25, n // 6))
                m_tr = (trades["sig_idx"] >= warmup) & (trades["sig_idx"] < split)
                m_te = (trades["sig_idx"] >= split)
                if m_tr.any():
                    tr_r.append(trades.loc[m_tr, "r"].to_numpy())
                if m_te.any():
                    te_r.append(trades.loc[m_te, "r"].to_numpy())
            if tr_r and te_r:
                a_tr = np.concatenate(tr_r)
                a_te = np.concatenate(te_r)
                spread_rows.append({
                    "tf": tf_lbl,
                    "spread_atr": sp_atr,
                    "tr_n": len(a_tr),
                    "tr_exp_R": round(float(a_tr.mean()), 3),
                    "tr_net_R": round(float(a_tr.sum()), 1),
                    "te_n": len(a_te),
                    "te_exp_R": round(float(a_te.mean()), 3),
                    "te_net_R": round(float(a_te.sum()), 1),
                })
    df_spread = pd.DataFrame(spread_rows)

    all_d1_trades = []
    pair_d1_rows = []
    for sym, df in d1_5y.items():
        if df is None or len(df) < 120:
            continue
        l_s, s_s, _, _, _ = build_bb_rsi_signals(df)
        tr_df = sim_fx_trades_with_meta(df, l_s, s_s, 1.2, 1.8, 20, spread_atr=0.05)
        if tr_df.empty:
            continue
        tr_df["pair"] = sym
        all_d1_trades.append(tr_df)

        n = len(df)
        split = int(n * train_ratio)
        warmup = min(100, max(25, n // 6))
        m_tr = (tr_df["sig_idx"] >= warmup) & (tr_df["sig_idx"] < split)
        m_te = (tr_df["sig_idx"] >= split)
        pair_d1_rows.append({
            "pair": sym,
            "tr_n": int(m_tr.sum()),
            "tr_exp_R": round(float(tr_df.loc[m_tr, "r"].mean()), 3) if m_tr.any() else np.nan,
            "te_n": int(m_te.sum()),
            "te_exp_R": round(float(tr_df.loc[m_te, "r"].mean()), 3) if m_te.any() else np.nan,
            "tot_net_R": round(float(tr_df["r"].sum()), 1),
        })

    df_pairs = pd.DataFrame(pair_d1_rows).sort_values(by="tot_net_R", ascending=False) if pair_d1_rows else pd.DataFrame()

    yr_rows = []
    if all_d1_trades:
        full_tr = pd.concat(all_d1_trades, ignore_index=True)
        for yr, grp in full_tr.groupby("year"):
            yr_rows.append({
                "year": int(yr),
                "trades": len(grp),
                "exp_R": round(float(grp["r"].mean()), 3),
                "net_R": round(float(grp["r"].sum()), 1),
            })
    df_yr = pd.DataFrame(yr_rows).sort_values(by="year") if yr_rows else pd.DataFrame()

    latest_rows = []
    for sym, df in d1_5y.items():
        if df is None or len(df) < 30:
            continue
        l_s, s_s, rsi14, bb_l, bb_u = build_bb_rsi_signals(df)
        i = len(df) - 1
        sig = "LONG" if l_s[i] else ("SHORT" if s_s[i] else "NONE")
        latest_rows.append({
            "pair": sym,
            "last_bar": str(df.index[i]),
            "close": round(float(df["Close"].iloc[i]), 5),
            "rsi14": round(float(rsi14[i]), 1),
            "bb_l": round(float(bb_l[i]), 5),
            "bb_u": round(float(bb_u[i]), 5),
            "signal": sig,
        })
    df_latest = pd.DataFrame(latest_rows)

    return df_spread, df_yr, df_pairs, df_latest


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

        df_sp, df_yr, df_pr, df_lt = run_stress_and_breakdown(h1_map, d1_map)
        print("\n=== 1. SPREAD SENSITIVITY (0.05 / 0.10 / 0.15 ATR) ===")
        print(df_sp.to_string(index=False))

        print("\n=== 2. YEAR-BY-YEAR BREAKDOWN (D1 5Y, spread=0.05 ATR) ===")
        print(df_yr.to_string(index=False))

        print("\n=== 3. PER-PAIR BREAKDOWN (D1 5Y, spread=0.05 ATR) ===")
        print(df_pr.to_string(index=False))

        print("\n=== 4. LATEST D1 BAR SNAPSHOT (BOT READY) ===")
        print(df_lt.to_string(index=False))
