#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Pair Sample Expansion & Robustness Tester for PIN_BAR Candidates
- Tests top PIN_BAR setups (1389, 4510, 16162, 762) + relaxed filter variants
  across a wider basket of up to 28 FX pairs with Train (70%) / Test (30%) split.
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


def build_candidate_variants():
    base_candidates = [
        {
            "name": "1389_base",
            "pat": "PIN_BAR", "lb": 5, "rsi_p": 7, "rsi_os": 20, "rsi_ob": 70,
            "f_ema": 20, "s_ema": 200, "bb_p": 20, "bb_std": 1.5,
            "hold": 5, "mode": "SHORT_ONLY",
            "use_bb": True, "use_ema": True, "use_rsi": True,
        },
        {
            "name": "4510_base",
            "pat": "PIN_BAR", "lb": 5, "rsi_p": 7, "rsi_os": 25, "rsi_ob": 70,
            "f_ema": 20, "s_ema": 200, "bb_p": 20, "bb_std": 1.5,
            "hold": 5, "mode": "SHORT_ONLY",
            "use_bb": True, "use_ema": True, "use_rsi": True,
        },
        {
            "name": "16162_base",
            "pat": "PIN_BAR", "lb": 20, "rsi_p": 10, "rsi_os": 25, "rsi_ob": 65,
            "f_ema": 20, "s_ema": 100, "bb_p": 20, "bb_std": 1.5,
            "hold": 5, "mode": "BOTH",
            "use_bb": True, "use_ema": True, "use_rsi": True,
        },
        {
            "name": "762_base",
            "pat": "PIN_BAR", "lb": 15, "rsi_p": 7, "rsi_os": 20, "rsi_ob": 65,
            "f_ema": 50, "s_ema": 200, "bb_p": 20, "bb_std": 2.0,
            "hold": 5, "mode": "BOTH",
            "use_bb": True, "use_ema": True, "use_rsi": True,
        },
    ]

    variants = list(base_candidates)
    for c in base_candidates:
        v_no_bb = dict(c)
        v_no_bb["name"] = f"{c['name']}_noBB"
        v_no_bb["use_bb"] = False
        variants.append(v_no_bb)

        v_no_ema = dict(c)
        v_no_ema["name"] = f"{c['name']}_noEMA"
        v_no_ema["use_ema"] = False
        variants.append(v_no_ema)

        v_pure_rsi = dict(c)
        v_pure_rsi["name"] = f"{c['name']}_pureRSI"
        v_pure_rsi["use_bb"] = False
        v_pure_rsi["use_ema"] = False
        variants.append(v_pure_rsi)

        v_h3 = dict(c)
        v_h3["name"] = f"{c['name']}_hold3"
        v_h3["hold"] = 3
        variants.append(v_h3)

    return variants


def precompute_pair(df: pd.DataFrame):
    o = df["Open"].astype(float)
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    c = df["Close"].astype(float)

    feats = {}
    for p in [7, 10]:
        delta = c.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / p, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / p, adjust=False).mean()
        rs = gain / loss.replace(0.0, np.nan)
        feats[f"rsi_{p}"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).to_numpy()

    for p in [20, 50, 100, 200]:
        feats[f"ema_{p}"] = c.ewm(span=p, adjust=False).mean().to_numpy()

    sma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std(ddof=1)
    for std_mult in [1.5, 2.0]:
        feats[f"bb_u_20_{std_mult}"] = (sma20 + std_mult * sd20).to_numpy()
        feats[f"bb_l_20_{std_mult}"] = (sma20 - std_mult * sd20).to_numpy()

    body = (c - o).to_numpy()
    abs_body = np.abs(body)
    rng = np.maximum((h - l).to_numpy(), 1e-12)
    upper_wick = h.to_numpy() - np.maximum(o.to_numpy(), c.to_numpy())
    lower_wick = np.minimum(o.to_numpy(), c.to_numpy()) - l.to_numpy()

    feats["PIN_BAR_LONG"] = (lower_wick >= 2.0 * abs_body) & (lower_wick >= 0.5 * rng)
    feats["PIN_BAR_SHORT"] = (upper_wick >= 2.0 * abs_body) & (upper_wick >= 0.5 * rng)

    c_arr = c.to_numpy()
    next_open = np.roll(o.to_numpy(), -1)
    for hold in [3, 5]:
        exit_px = np.roll(c_arr, -hold)
        ret = (exit_px - next_open) / np.maximum(next_open, 1e-12)
        ret[-hold:] = np.nan
        feats[f"ret_{hold}"] = ret

    return feats


def run_validation(dfs_by_pair: dict, payout_rate: float = 0.85, risk_usd: float = 10.0, train_ratio: float = 0.7):
    variants = build_candidate_variants()
    prepared = []
    for sym, df in dfs_by_pair.items():
        if df is None or len(df) < 120:
            continue
        n = len(df)
        split = int(n * train_ratio)
        warmup = min(200, max(50, n // 5))
        tr_base = np.zeros(n, dtype=bool)
        tr_base[warmup:split] = True
        te_base = np.zeros(n, dtype=bool)
        te_base[split:n] = True
        prepared.append({
            "sym": sym,
            "c_arr": df["Close"].to_numpy(dtype=float),
            "feats": precompute_pair(df),
            "tr_base": tr_base,
            "te_base": te_base,
        })

    rows = []
    for var in variants:
        tot_tr = tot_te = 0
        tr_w = te_w = 0.0
        tr_ev_sum = te_ev_sum = 0.0
        tr_bps_sum = te_bps_sum = 0.0
        pos_pairs = 0
        active_pairs = 0

        for item in prepared:
            feats = item["feats"]
            c_arr = item["c_arr"]
            n = len(c_arr)

            rsi = feats[f"rsi_{var['rsi_p']}"]
            rsi_ok_long = (rsi <= var["rsi_os"]) if var["use_rsi"] else np.ones(n, dtype=bool)
            rsi_ok_short = (rsi >= var["rsi_ob"]) if var["use_rsi"] else np.ones(n, dtype=bool)

            if var["use_ema"]:
                f_ema = feats[f"ema_{var['f_ema']}"]
                s_ema = feats[f"ema_{var['s_ema']}"]
                ema_ok_long = f_ema > s_ema
                ema_ok_short = f_ema < s_ema
            else:
                ema_ok_long = np.ones(n, dtype=bool)
                ema_ok_short = np.ones(n, dtype=bool)

            if var["use_bb"]:
                bb_l = feats[f"bb_l_20_{var['bb_std']}"]
                bb_u = feats[f"bb_u_20_{var['bb_std']}"]
                bb_ok_long = c_arr <= bb_l
                bb_ok_short = c_arr >= bb_u
            else:
                bb_ok_long = np.ones(n, dtype=bool)
                bb_ok_short = np.ones(n, dtype=bool)

            long_sig = rsi_ok_long & ema_ok_long & bb_ok_long & feats["PIN_BAR_LONG"]
            short_sig = rsi_ok_short & ema_ok_short & bb_ok_short & feats["PIN_BAR_SHORT"]

            if var["mode"] == "LONG_ONLY":
                short_sig = np.zeros(n, dtype=bool)
            elif var["mode"] == "SHORT_ONLY":
                long_sig = np.zeros(n, dtype=bool)

            ret_arr = feats[f"ret_{var['hold']}"]
            signed_ret = np.where(long_sig, ret_arr, np.where(short_sig, -ret_arr, np.nan))
            valid = (long_sig | short_sig) & np.isfinite(ret_arr)

            tr_mask = valid & item["tr_base"]
            te_mask = valid & item["te_base"]
            n_tr = int(tr_mask.sum())
            n_te = int(te_mask.sum())

            if n_te > 0:
                active_pairs += 1
                r_te = signed_ret[te_mask]
                w_te = float((r_te > 0).sum())
                l_te = float((r_te < 0).sum())
                ev_te = (w_te * risk_usd * payout_rate - l_te * risk_usd) / n_te
                if ev_te > 0:
                    pos_pairs += 1

            if n_tr > 0:
                r_tr = signed_ret[tr_mask]
                w_tr = float((r_tr > 0).sum())
                l_tr = float((r_tr < 0).sum())
                dec_tr = w_tr + l_tr
                wr_tr = (w_tr / dec_tr * 100.0) if dec_tr > 0 else 0.0
                ev_tr = (w_tr * risk_usd * payout_rate - l_tr * risk_usd) / n_tr
                tot_tr += n_tr
                tr_w += wr_tr * n_tr
                tr_ev_sum += ev_tr * n_tr
                tr_bps_sum += float(r_tr.mean() * 10000.0) * n_tr

            if n_te > 0:
                r_te = signed_ret[te_mask]
                w_te = float((r_te > 0).sum())
                l_te = float((r_te < 0).sum())
                dec_te = w_te + l_te
                wr_te = (w_te / dec_te * 100.0) if dec_te > 0 else 0.0
                ev_te = (w_te * risk_usd * payout_rate - l_te * risk_usd) / n_te
                tot_te += n_te
                te_w += wr_te * n_te
                te_ev_sum += ev_te * n_te
                te_bps_sum += float(r_te.mean() * 10000.0) * n_te

        if tot_tr == 0 or tot_te == 0:
            continue

        rows.append({
            "variant": var["name"],
            "pairs_pos_te": f"{pos_pairs}/{active_pairs}",
            "tr_n": tot_tr,
            "tr_wr": round(tr_w / tot_tr, 1),
            "tr_ev$": round(tr_ev_sum / tot_tr, 2),
            "tr_bps": round(tr_bps_sum / tot_tr, 2),
            "te_n": tot_te,
            "te_wr": round(te_w / tot_te, 1),
            "te_ev$": round(te_ev_sum / tot_te, 2),
            "te_bps": round(te_bps_sum / tot_te, 2),
        })

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        return out_df
    return out_df.sort_values(by=["te_ev$", "te_wr", "te_n"], ascending=False)


def fetch_basket(symbols=None, period: str = "60d", interval: str = "5m") -> dict:
    if yf is None:
        raise RuntimeError("yfinance required")
    out = {}
    for s in (symbols or ALL_28_PAIRS):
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
        basket = fetch_basket(ALL_28_PAIRS, period="60d", interval="5m")
        print(f"Loaded {len(basket)} pairs")
        df_res = run_validation(basket, payout_rate=0.85, risk_usd=10.0)
        print(df_res.to_string(index=False))
