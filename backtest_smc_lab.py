#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
50,000-Strategy Vectorized Grid Search Lab (Vectorized NumPy/Pandas)
- Evaluates 50,000 combinations across indicator filters (RSI, EMA, Bollinger Bands, ATR)
  and price-action / candle / breakout / pullback patterns.
- Uses vectorized arrays + Train/Test split to filter out-of-sample performance.
"""

import itertools
import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None


def build_50k_grid(target_count: int = 50_000):
    """Build >= target_count distinct combinations across indicators, patterns, and horizons."""
    rsi_periods = [7, 10, 14, 21]
    rsi_os_levels = [20, 25, 30, 35]
    rsi_ob_levels = [65, 70, 75, 80]

    fast_emas = [8, 12, 20, 50]
    slow_emas = [50, 100, 200]

    bb_periods = [14, 20]
    bb_stds = [1.5, 2.0, 2.5]

    atr_periods = [14]
    atr_min_mults = [0.0, 0.8, 1.2]

    patterns = [
        "PIN_BAR",
        "ENGULFING",
        "BREAKOUT_N",
        "PULLBACK_EMA",
        "INSIDE_BREAK",
    ]
    pattern_lookbacks = [5, 10, 15, 20]
    hold_bars_list = [1, 3, 5, 10]
    modes = ["BOTH", "LONG_ONLY", "SHORT_ONLY"]

    all_combos = []
    for (
        rsi_p, rsi_os, rsi_ob,
        f_ema, s_ema,
        bb_p, bb_std,
        atr_p, atr_m,
        pat, lb, h_bars, mode
    ) in itertools.product(
        rsi_periods, rsi_os_levels, rsi_ob_levels,
        fast_emas, slow_emas,
        bb_periods, bb_stds,
        atr_periods, atr_min_mults,
        patterns, pattern_lookbacks, hold_bars_list, modes
    ):
        if f_ema >= s_ema:
            continue
        all_combos.append({
            "rsi_p": rsi_p, "rsi_os": rsi_os, "rsi_ob": rsi_ob,
            "f_ema": f_ema, "s_ema": s_ema,
            "bb_p": bb_p, "bb_std": bb_std,
            "atr_p": atr_p, "atr_m": atr_m,
            "pat": pat, "lb": lb, "hold": h_bars, "mode": mode,
        })

    total_raw = len(all_combos)
    if total_raw >= target_count:
        idx = np.linspace(0, total_raw - 1, target_count, dtype=int)
        return [all_combos[i] for i in idx]

    selected = list(all_combos)
    for h2 in [2, 4, 6, 8, 12, 15, 20]:
        for c in all_combos:
            c2 = dict(c)
            c2["hold"] = h2
            selected.append(c2)
            if len(selected) >= target_count:
                break
        if len(selected) >= target_count:
            break
    return selected[:target_count]


def precompute_features(df: pd.DataFrame):
    """Precompute indicator series and price-action patterns once per dataset."""
    o = df["Open"].astype(float)
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    c = df["Close"].astype(float)

    feats = {}

    for p in [7, 10, 14, 21]:
        delta = c.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / p, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / p, adjust=False).mean()
        rs = gain / loss.replace(0.0, np.nan)
        rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).to_numpy()
        feats[f"rsi_{p}"] = rsi

    for p in [8, 12, 20, 50, 100, 200]:
        feats[f"ema_{p}"] = c.ewm(span=p, adjust=False).mean().to_numpy()

    for p in [14, 20]:
        sma = c.rolling(p).mean()
        sd = c.rolling(p).std(ddof=1)
        for std_mult in [1.5, 2.0, 2.5]:
            feats[f"bb_u_{p}_{std_mult}"] = (sma + std_mult * sd).to_numpy()
            feats[f"bb_l_{p}_{std_mult}"] = (sma - std_mult * sd).to_numpy()

    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14, adjust=False).mean()
    feats["atr_14"] = atr14.to_numpy()
    feats["atr_avg_50"] = atr14.rolling(50).mean().to_numpy()

    body = (c - o).to_numpy()
    abs_body = np.abs(body)
    rng = np.maximum((h - l).to_numpy(), 1e-12)
    upper_wick = (h.to_numpy() - np.maximum(o.to_numpy(), c.to_numpy()))
    lower_wick = (np.minimum(o.to_numpy(), c.to_numpy()) - l.to_numpy())

    feats["PIN_BAR_LONG"] = (lower_wick >= 2.0 * abs_body) & (lower_wick >= 0.5 * rng)
    feats["PIN_BAR_SHORT"] = (upper_wick >= 2.0 * abs_body) & (upper_wick >= 0.5 * rng)

    prev_body = np.roll(body, 1)
    prev_body[0] = 0.0
    feats["ENGULFING_LONG"] = (body > 0) & (prev_body < 0) & (abs_body > np.abs(prev_body))
    feats["ENGULFING_SHORT"] = (body < 0) & (prev_body > 0) & (abs_body > np.abs(prev_body))

    prev_h = np.roll(h.to_numpy(), 1)
    prev_l = np.roll(l.to_numpy(), 1)
    prev2_h = np.roll(h.to_numpy(), 2)
    prev2_l = np.roll(l.to_numpy(), 2)
    was_inside = (prev_h <= prev2_h) & (prev_l >= prev2_l)
    was_inside[:2] = False
    feats["INSIDE_BREAK_LONG"] = was_inside & (c.to_numpy() > prev_h)
    feats["INSIDE_BREAK_SHORT"] = was_inside & (c.to_numpy() < prev_l)

    c_arr = c.to_numpy()
    for lb in [5, 10, 15, 20]:
        roll_max = h.shift(1).rolling(lb).max().bfill().to_numpy()
        roll_min = l.shift(1).rolling(lb).min().bfill().to_numpy()
        feats[f"BREAKOUT_N_LONG_{lb}"] = c_arr > roll_max
        feats[f"BREAKOUT_N_SHORT_{lb}"] = c_arr < roll_min

    ema20 = feats["ema_20"]
    near_ema = np.abs(c_arr - ema20) <= 0.35 * feats["atr_14"]
    for lb in [5, 10, 15, 20]:
        feats[f"PULLBACK_EMA_LONG_{lb}"] = near_ema & (c_arr > o.to_numpy())
        feats[f"PULLBACK_EMA_SHORT_{lb}"] = near_ema & (c_arr < o.to_numpy())

    next_open = np.roll(o.to_numpy(), -1)
    for hold in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]:
        exit_px = np.roll(c_arr, -hold)
        ret = (exit_px - next_open) / np.maximum(next_open, 1e-12)
        ret[-hold:] = np.nan
        feats[f"ret_{hold}"] = ret

    return feats


def evaluate_grid(df: pd.DataFrame, configs: list, train_ratio: float = 0.7, top_n: int = 10):
    n = len(df)
    split = int(n * train_ratio)
    feats = precompute_features(df)
    c_arr = df["Close"].to_numpy(dtype=float)

    warmup = min(200, max(50, n // 5))
    train_mask_base = np.zeros(n, dtype=bool)
    train_mask_base[warmup:split] = True

    test_mask_base = np.zeros(n, dtype=bool)
    test_mask_base[split:n] = True

    results = []
    for idx_cfg, cfg in enumerate(configs):
        rsi = feats[f"rsi_{cfg['rsi_p']}"]
        f_ema = feats[f"ema_{cfg['f_ema']}"]
        s_ema = feats[f"ema_{cfg['s_ema']}"]
        bb_u = feats[f"bb_u_{cfg['bb_p']}_{cfg['bb_std']}"]
        bb_l = feats[f"bb_l_{cfg['bb_p']}_{cfg['bb_std']}"]
        atr = feats["atr_14"]
        atr_avg = feats["atr_avg_50"]

        pat = cfg["pat"]
        lb = cfg["lb"]
        if pat in ("BREAKOUT_N", "PULLBACK_EMA"):
            p_long = feats[f"{pat}_LONG_{lb}"]
            p_short = feats[f"{pat}_SHORT_{lb}"]
        else:
            p_long = feats[f"{pat}_LONG"]
            p_short = feats[f"{pat}_SHORT"]

        vol_ok = (atr >= cfg["atr_m"] * atr_avg) if cfg["atr_m"] > 0 else np.ones(n, dtype=bool)
        trend_long = f_ema > s_ema
        trend_short = f_ema < s_ema

        long_sig = vol_ok & trend_long & (rsi <= cfg["rsi_os"]) & (c_arr <= bb_l) & p_long
        short_sig = vol_ok & trend_short & (rsi >= cfg["rsi_ob"]) & (c_arr >= bb_u) & p_short

        if cfg["mode"] == "LONG_ONLY":
            short_sig = np.zeros(n, dtype=bool)
        elif cfg["mode"] == "SHORT_ONLY":
            long_sig = np.zeros(n, dtype=bool)

        ret_arr = feats[f"ret_{cfg['hold']}"]
        valid_ret = np.isfinite(ret_arr)

        tr_ret = np.where(long_sig, ret_arr, np.where(short_sig, -ret_arr, np.nan))
        active = (long_sig | short_sig) & valid_ret

        tr_act = active & train_mask_base
        te_act = active & test_mask_base

        n_tr = int(tr_act.sum())
        n_te = int(te_act.sum())
        if n_tr < 15 or n_te < 10:
            continue

        r_tr = tr_ret[tr_act]
        r_te = tr_ret[te_act]

        results.append({
            "cfg_id": idx_cfg,
            "pat": pat,
            "lb": lb,
            "rsi": f"{cfg['rsi_p']}({cfg['rsi_os']}/{cfg['rsi_ob']})",
            "ema": f"{cfg['f_ema']}/{cfg['s_ema']}",
            "bb": f"{cfg['bb_p']}x{cfg['bb_std']}",
            "hold": cfg["hold"],
            "mode": cfg["mode"],
            "tr_n": n_tr,
            "tr_wr": round(float((r_tr > 0).mean() * 100.0), 1),
            "tr_avg_bps": round(float(r_tr.mean() * 10000.0), 2),
            "te_n": n_te,
            "te_wr": round(float((r_te > 0).mean() * 100.0), 1),
            "te_avg_bps": round(float(r_te.mean() * 10000.0), 2),
        })

    res_df = pd.DataFrame(results)
    if res_df.empty:
        return res_df, res_df
    ranked = res_df.sort_values(by=["te_avg_bps", "te_wr", "tr_avg_bps"], ascending=False).head(top_n)
    return res_df, ranked


if __name__ == "__main__":
    configs = build_50k_grid(50_000)
    print(f"Generated configurations: {len(configs)}")

    if yf is not None:
        df_sample = yf.Ticker("EURUSD=X").history(period="60d", interval="5m", auto_adjust=False, actions=False)
        if df_sample is not None and not df_sample.empty:
            if isinstance(df_sample.columns, pd.MultiIndex):
                df_sample.columns = [str(c[0]) for c in df_sample.columns]
            df_sample.index = pd.to_datetime(df_sample.index, utc=True)
            all_res, top_res = evaluate_grid(df_sample, configs)
            print("Evaluated setups with minimum sample size:", len(all_res))
            print(top_res.to_string(index=False))