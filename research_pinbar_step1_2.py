#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1 & Step 2 Research Script for PIN_BAR Candidates (16162 & 762):
- Part 1: ATR volatility filter, EMA slope filter, and UTC session window (07:00 - 20:00).
- Part 2: Multi-timeframe check (M5, M15, H1) + Traditional FX mode (1.2x ATR SL / 1.8x ATR TP).
"""

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None

ALL_28_PAIRS = [
    "EURUSD=X", "GBPUSD=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X", "USDCHF=X",
    "EURGBP=X", "EURCHF=X", "EURAUD=X", "EURCAD=X", "EURNZD=X",
    "GBPAUD=X", "GBPCHF=X", "GBPCAD=X", "GBPNZD=X",
    "AUDCAD=X", "AUDCHF=X", "AUDNZD=X",
    "CADCHF=X", "NZDCAD=X", "NZDCHF=X",
    "USDJPY=X", "EURJPY=X", "GBPJPY=X", "AUDJPY=X", "CADJPY=X", "CHFJPY=X", "NZDJPY=X",
]


def _compute_rsi(close: pd.Series, period: int) -> np.ndarray:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).to_numpy()


def _compute_atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    c = df["Close"].astype(float)
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()


def _simulate_fx_atr_series(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                            atr: np.ndarray, long_sig: np.ndarray, short_sig: np.ndarray,
                            sl_mult: float = 1.2, tp_mult: float = 1.8, max_hold: int = 36):
    n = len(c)
    r_out = np.full(n, np.nan, dtype=float)
    sig_indices = np.where(long_sig | short_sig)[0]
    for i in sig_indices:
        entry_bar = i + 1
        end_bar = min(n - 1, entry_bar + max_hold)
        if entry_bar >= n - 1 or end_bar <= entry_bar:
            continue
        atr_i = atr[i]
        if not np.isfinite(atr_i) or atr_i <= 0:
            continue
        entry_px = o[entry_bar]
        risk_dist = sl_mult * atr_i
        tp_dist = tp_mult * atr_i
        if risk_dist <= 0 or tp_dist <= 0:
            continue

        is_long = bool(long_sig[i])
        if is_long:
            sl_px = entry_px - risk_dist
            tp_px = entry_px + tp_dist
        else:
            sl_px = entry_px + risk_dist
            tp_px = entry_px - tp_dist

        realized_r = np.nan
        for j in range(entry_bar, end_bar + 1):
            if is_long:
                hit_sl = l[j] <= sl_px
                hit_tp = h[j] >= tp_px
                if hit_sl and hit_tp:
                    realized_r = -1.0
                    break
                if hit_sl:
                    realized_r = -1.0
                    break
                if hit_tp:
                    realized_r = tp_mult / sl_mult
                    break
            else:
                hit_sl = h[j] >= sl_px
                hit_tp = l[j] <= tp_px
                if hit_sl and hit_tp:
                    realized_r = -1.0
                    break
                if hit_sl:
                    realized_r = -1.0
                    break
                if hit_tp:
                    realized_r = tp_mult / sl_mult
                    break

        if not np.isfinite(realized_r):
            raw_move = (c[end_bar] - entry_px) if is_long else (entry_px - c[end_bar])
            realized_r = raw_move / risk_dist

        r_out[i] = realized_r
    return r_out


def _prep_tf_features(df: pd.DataFrame):
    o = df["Open"].astype(float)
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    c = df["Close"].astype(float)

    rsi7 = _compute_rsi(c, 7)
    rsi10 = _compute_rsi(c, 10)
    ema20 = c.ewm(span=20, adjust=False).mean().to_numpy()
    ema50 = c.ewm(span=50, adjust=False).mean().to_numpy()
    ema100 = c.ewm(span=100, adjust=False).mean().to_numpy()
    ema200 = c.ewm(span=200, adjust=False).mean().to_numpy()

    sma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std(ddof=1)
    bb_u_15 = (sma20 + 1.5 * sd20).to_numpy()
    bb_l_15 = (sma20 - 1.5 * sd20).to_numpy()
    bb_u_20 = (sma20 + 2.0 * sd20).to_numpy()
    bb_l_20 = (sma20 - 2.0 * sd20).to_numpy()

    atr14 = _compute_atr(df, 14)
    atr_avg50 = pd.Series(atr14).rolling(50).mean().to_numpy()

    ema20_s = pd.Series(ema20)
    ema50_s = pd.Series(ema50)
    ema20_slope_up = (ema20_s > ema20_s.shift(5)).fillna(False).to_numpy()
    ema20_slope_dn = (ema20_s < ema20_s.shift(5)).fillna(False).to_numpy()
    ema50_slope_up = (ema50_s > ema50_s.shift(5)).fillna(False).to_numpy()
    ema50_slope_dn = (ema50_s < ema50_s.shift(5)).fillna(False).to_numpy()

    if isinstance(df.index, pd.DatetimeIndex):
        hrs = df.index.hour.to_numpy()
        session_active = (hrs >= 7) & (hrs <= 20)
    else:
        session_active = np.ones(len(c), dtype=bool)

    body = (c - o).to_numpy()
    abs_body = np.abs(body)
    rng = np.maximum((h - l).to_numpy(), 1e-12)
    upper_wick = h.to_numpy() - np.maximum(o.to_numpy(), c.to_numpy())
    lower_wick = np.minimum(o.to_numpy(), c.to_numpy()) - l.to_numpy()

    pin_long = (lower_wick >= 2.0 * abs_body) & (lower_wick >= 0.5 * rng)
    pin_short = (upper_wick >= 2.0 * abs_body) & (upper_wick >= 0.5 * rng)

    c_arr = c.to_numpy()
    next_open = np.roll(o.to_numpy(), -1)
    rets = {}
    for hold in [3, 5]:
        exit_px = np.roll(c_arr, -hold)
        r = (exit_px - next_open) / np.maximum(next_open, 1e-12)
        r[-hold:] = np.nan
        rets[hold] = r

    return {
        "o": o.to_numpy(),
        "h": h.to_numpy(),
        "l": l.to_numpy(),
        "c": c_arr,
        "rsi7": rsi7,
        "rsi10": rsi10,
        "ema20": ema20,
        "ema50": ema50,
        "ema100": ema100,
        "ema200": ema200,
        "bb_u_15": bb_u_15,
        "bb_l_15": bb_l_15,
        "bb_u_20": bb_u_20,
        "bb_l_20": bb_l_20,
        "atr14": atr14,
        "atr_avg50": atr_avg50,
        "ema20_slope_up": ema20_slope_up,
        "ema20_slope_dn": ema20_slope_dn,
        "ema50_slope_up": ema50_slope_up,
        "ema50_slope_dn": ema50_slope_dn,
        "session_active": session_active,
        "pin_long": pin_long,
        "pin_short": pin_short,
        "rets": rets,
    }


def _base_signals(f: dict, base_id: str):
    c = f["c"]
    if base_id == "16162":
        long_sig = (f["rsi10"] <= 25) & (f["ema20"] > f["ema100"]) & (c <= f["bb_l_15"]) & f["pin_long"]
        short_sig = (f["rsi10"] >= 65) & (f["ema20"] < f["ema100"]) & (c >= f["bb_u_15"]) & f["pin_short"]
        return long_sig, short_sig, 5
    else:
        long_sig = (f["rsi7"] <= 20) & (f["ema50"] > f["ema200"]) & (c <= f["bb_l_20"]) & f["pin_long"]
        short_sig = (f["rsi7"] >= 65) & (f["ema50"] < f["ema200"]) & (c >= f["bb_u_20"]) & f["pin_short"]
        return long_sig, short_sig, 5


def run_part1_regimes(dfs_by_pair: dict, payout_rate: float = 0.85, risk_usd: float = 10.0, train_ratio: float = 0.7):
    regimes = [
        ("baseline", "none"),
        ("atr_ge_1.0x", "atr_10"),
        ("atr_ge_1.2x", "atr_12"),
        ("slope_aligned", "slope"),
        ("session_07_20_utc", "session"),
        ("slope_plus_session", "slope_session"),
    ]
    prepped = []
    for sym, df in dfs_by_pair.items():
        if df is None or len(df) < 120:
            continue
        n = len(df)
        split = int(n * train_ratio)
        warmup = min(200, max(50, n // 5))
        tr_b = np.zeros(n, dtype=bool); tr_b[warmup:split] = True
        te_b = np.zeros(n, dtype=bool); te_b[split:n] = True
        prepped.append((sym, _prep_tf_features(df), tr_b, te_b))

    rows = []
    for base_id in ["16162", "762"]:
        for reg_name, reg_type in regimes:
            tot_tr = tot_te = 0
            tr_w = te_w = 0.0
            tr_ev_s = te_ev_s = 0.0
            pos_te_pairs = act_te_pairs = 0

            for sym, f, tr_b, te_b in prepped:
                l_sig, s_sig, hold = _base_signals(f, base_id)
                if reg_type == "atr_10":
                    ok = f["atr14"] >= 1.0 * f["atr_avg50"]
                    l_sig &= ok; s_sig &= ok
                elif reg_type == "atr_12":
                    ok = f["atr14"] >= 1.2 * f["atr_avg50"]
                    l_sig &= ok; s_sig &= ok
                elif reg_type == "slope":
                    if base_id == "16162":
                        l_sig &= f["ema20_slope_up"]; s_sig &= f["ema20_slope_dn"]
                    else:
                        l_sig &= f["ema50_slope_up"]; s_sig &= f["ema50_slope_dn"]
                elif reg_type == "session":
                    ok = f["session_active"]
                    l_sig &= ok; s_sig &= ok
                elif reg_type == "slope_session":
                    if base_id == "16162":
                        l_sig &= f["ema20_slope_up"] & f["session_active"]
                        s_sig &= f["ema20_slope_dn"] & f["session_active"]
                    else:
                        l_sig &= f["ema50_slope_up"] & f["session_active"]
                        s_sig &= f["ema50_slope_dn"] & f["session_active"]

                ret_arr = f["rets"][hold]
                s_ret = np.where(l_sig, ret_arr, np.where(s_sig, -ret_arr, np.nan))
                valid = (l_sig | s_sig) & np.isfinite(ret_arr)

                tr_m = valid & tr_b
                te_m = valid & te_b
                n_tr = int(tr_m.sum())
                n_te = int(te_m.sum())

                if n_tr > 0:
                    r_tr = s_ret[tr_m]
                    w = float((r_tr > 0).sum()); l_cnt = float((r_tr < 0).sum())
                    dec = w + l_cnt
                    wr = (w / dec * 100.0) if dec > 0 else 0.0
                    ev = (w * risk_usd * payout_rate - l_cnt * risk_usd) / n_tr
                    tot_tr += n_tr; tr_w += wr * n_tr; tr_ev_s += ev * n_tr

                if n_te > 0:
                    act_te_pairs += 1
                    r_te = s_ret[te_m]
                    w = float((r_te > 0).sum()); l_cnt = float((r_te < 0).sum())
                    dec = w + l_cnt
                    wr = (w / dec * 100.0) if dec > 0 else 0.0
                    ev = (w * risk_usd * payout_rate - l_cnt * risk_usd) / n_te
                    if ev > 0:
                        pos_te_pairs += 1
                    tot_te += n_te; te_w += wr * n_te; te_ev_s += ev * n_te

            if tot_tr > 0 and tot_te > 0:
                rows.append({
                    "base": base_id,
                    "regime": reg_name,
                    "pos_te": f"{pos_te_pairs}/{act_te_pairs}",
                    "tr_n": tot_tr,
                    "tr_wr": round(tr_w / tot_tr, 1),
                    "tr_ev$": round(tr_ev_s / tot_tr, 2),
                    "te_n": tot_te,
                    "te_wr": round(te_w / tot_te, 1),
                    "te_ev$": round(te_ev_s / tot_te, 2),
                })

    df_out = pd.DataFrame(rows)
    return df_out.sort_values(by=["te_ev$", "te_wr"], ascending=False) if not df_out.empty else df_out


def run_part2_mtf_and_fx_atr(dfs_by_pair_m5: dict, payout_rate: float = 0.85, risk_usd: float = 10.0, train_ratio: float = 0.7):
    rows = []
    for tf_label, rule in [("M5", None), ("M15", "15min"), ("H1", "1h")]:
        prepped = []
        for sym, df5 in dfs_by_pair_m5.items():
            if df5 is None or df5.empty:
                continue
            df_tf = df5 if rule is None else df5.resample(rule).agg({
                "Open": "first", "High": "max", "Low": "min", "Close": "last"
            }).dropna()
            if len(df_tf) < 120:
                continue
            n = len(df_tf)
            split = int(n * train_ratio)
            warmup = min(150, max(40, n // 5))
            tr_b = np.zeros(n, dtype=bool); tr_b[warmup:split] = True
            te_b = np.zeros(n, dtype=bool); te_b[split:n] = True
            prepped.append((sym, _prep_tf_features(df_tf), tr_b, te_b))

        for base_id in ["16162", "762"]:
            tot_tr = tot_te = 0
            tr_w = te_w = 0.0
            tr_ev_s = te_ev_s = 0.0
            for sym, f, tr_b, te_b in prepped:
                l_sig, s_sig, hold = _base_signals(f, base_id)
                ret_arr = f["rets"][hold]
                s_ret = np.where(l_sig, ret_arr, np.where(s_sig, -ret_arr, np.nan))
                valid = (l_sig | s_sig) & np.isfinite(ret_arr)
                for mask_b, is_te in [(tr_b, False), (te_b, True)]:
                    m = valid & mask_b
                    cnt = int(m.sum())
                    if cnt > 0:
                        r = s_ret[m]
                        w = float((r > 0).sum()); l_cnt = float((r < 0).sum())
                        dec = w + l_cnt
                        wr = (w / dec * 100.0) if dec > 0 else 0.0
                        ev = (w * risk_usd * payout_rate - l_cnt * risk_usd) / cnt
                        if not is_te:
                            tot_tr += cnt; tr_w += wr * cnt; tr_ev_s += ev * cnt
                        else:
                            tot_te += cnt; te_w += wr * cnt; te_ev_s += ev * cnt

            if tot_tr > 0 and tot_te > 0:
                rows.append({
                    "mode": "BINARY",
                    "tf": tf_label,
                    "base": base_id,
                    "tr_n": tot_tr,
                    "tr_wr_or_exp": round(tr_w / tot_tr, 1),
                    "tr_ev$_or_netR": round(tr_ev_s / tot_tr, 2),
                    "te_n": tot_te,
                    "te_wr_or_exp": round(te_w / tot_te, 1),
                    "te_ev$_or_netR": round(te_ev_s / tot_te, 2),
                })

            fx_tr_r = []
            fx_te_r = []
            for sym, f, tr_b, te_b in prepped:
                l_sig, s_sig, _ = _base_signals(f, base_id)
                r_sim = _simulate_fx_atr_series(
                    f["o"], f["h"], f["l"], f["c"], f["atr14"],
                    l_sig, s_sig, sl_mult=1.2, tp_mult=1.8, max_hold=36
                )
                valid_fx = np.isfinite(r_sim)
                m_tr = valid_fx & tr_b
                m_te = valid_fx & te_b
                if m_tr.any():
                    fx_tr_r.append(r_sim[m_tr])
                if m_te.any():
                    fx_te_r.append(r_sim[m_te])

            if fx_tr_r and fx_te_r:
                arr_tr = np.concatenate(fx_tr_r)
                arr_te = np.concatenate(fx_te_r)
                rows.append({
                    "mode": "FX_ATR_1.5R",
                    "tf": tf_label,
                    "base": base_id,
                    "tr_n": len(arr_tr),
                    "tr_wr_or_exp": round(float(arr_tr.mean()), 3),
                    "tr_ev$_or_netR": round(float(arr_tr.sum()), 1),
                    "te_n": len(arr_te),
                    "te_wr_or_exp": round(float(arr_te.mean()), 3),
                    "te_ev$_or_netR": round(float(arr_te.sum()), 1),
                })

    return pd.DataFrame(rows)


def fetch_m5_basket(symbols=None, period: str = "60d") -> dict:
    if yf is None:
        raise RuntimeError("yfinance required")
    out = {}
    for s in (symbols or ALL_28_PAIRS):
        try:
            df = yf.Ticker(s).history(period=period, interval="5m", auto_adjust=False, actions=False)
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
        basket = fetch_m5_basket(ALL_28_PAIRS, period="60d")
        print(f"Loaded {len(basket)} pairs")
        print("\n=== PART 1: REGIMES & SESSIONS (BINARY 85% / $10) ===")
        p1 = run_part1_regimes(basket)
        print(p1.to_string(index=False))

        print("\n=== PART 2: MULTI-TF BINARY & FX ATR SL/TP ===")
        p2 = run_part2_mtf_and_fx_atr(basket)
        print(p2.to_string(index=False))
