#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SMC & Price Action 90-Strategy Quant Lab (backtest_smc_90_lab.py)
مختبر فحص 90 استراتيجية من عائلة SMC / Order Blocks / Liquidity Sweeps / CHoCH / FVG
- 15 نموذج دخول مؤسساتي (Order Blocks, FVG, Liquidity Sweeps, Breaker Blocks, Asian Sweep, OTE, M5 SMC)
- 6 أنظمة إدارة مخاطر وفلاتر (تأمين 1:1 أو 1.5R، بدون تأمين، فلتر اتجاه EMA200 + جلسات لندن/نيويورك، وقف 60/100/120/150 نقطة)
- يحفظ النتائج كاملة في backtest_trend_result.json و backtest_trend_trades.csv
"""
import json
import logging
import time
import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("SMC_90_LAB")

PAIRS = [
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X", "USDCHF=X",
    "EURGBP=X", "EURJPY=X", "GBPJPY=X", "AUDJPY=X", "EURAUD=X", "EURCHF=X", "GBPAUD=X",
]

MAJORS = {"EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X", "USDCHF=X"}
RISK_USD = 10.0
SL_BUFFER_PIPS = 0.2


# ═══════════════════════════════════════════════════════════════════════════
# 1. أدوات استخراج مناطق السيولة والأوردر بلوك (HTF POI Detectors)
# ═══════════════════════════════════════════════════════════════════════════

def detect_order_blocks(df: pd.DataFrame, tf_mins: int, require_fvg: bool = False) -> list[dict]:
    """استخراج مناطق Order Block مع توقيت تفعيل دقيق بعد إغلاق شمعة الكسر (بدون أي استباق مستقبلي)."""
    obs = []
    n = len(df)
    if n < 20:
        return obs

    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    times = df.index
    tf_delta = pd.Timedelta(minutes=tf_mins)

    lookback = 6
    for i in range(lookback, n - 3):
        sh = np.max(highs[i - lookback : i])
        sl = np.min(lows[i - lookback : i])

        # Bullish OB
        if closes[i] < opens[i]:
            imp_h = np.max(highs[i + 1 : i + 4])
            imp_c = np.max(closes[i + 1 : i + 4])
            has_fvg = lows[i + 2] > highs[i]
            if imp_c > sh and imp_h > highs[i]:
                if (not require_fvg) or has_fvg:
                    obs.append({
                        "dir": "BUY",
                        "low": float(lows[i]),
                        "high": float(highs[i]),
                        "active_from": times[i + 2] + tf_delta,
                    })

        # Bearish OB
        elif closes[i] > opens[i]:
            imp_l = np.min(lows[i + 1 : i + 4])
            imp_c = np.min(closes[i + 1 : i + 4])
            has_fvg = highs[i + 2] < lows[i]
            if imp_c < sl and imp_l < lows[i]:
                if (not require_fvg) or has_fvg:
                    obs.append({
                        "dir": "SELL",
                        "low": float(lows[i]),
                        "high": float(highs[i]),
                        "active_from": times[i + 2] + tf_delta,
                    })
    return obs


def detect_fvg_zones(df: pd.DataFrame, tf_mins: int) -> list[dict]:
    """استخراج مناطق الفجوات السعرية Fair Value Gaps (FVG)."""
    fvgs = []
    n = len(df)
    if n < 10:
        return fvgs

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    opens = df["open"].to_numpy()
    times = df.index
    tf_delta = pd.Timedelta(minutes=tf_mins)

    for i in range(2, n):
        body = abs(closes[i - 1] - opens[i - 1])
        rng = highs[i - 1] - lows[i - 1]
        if rng <= 0 or (body / rng) < 0.45:
            continue

        # Bullish FVG
        if lows[i] > highs[i - 2] and closes[i - 1] > opens[i - 1]:
            fvgs.append({
                "dir": "BUY",
                "low": float(highs[i - 2]),
                "high": float(lows[i]),
                "active_from": times[i] + tf_delta,
            })
        # Bearish FVG
        elif highs[i] < lows[i - 2] and closes[i - 1] < opens[i - 1]:
            fvgs.append({
                "dir": "SELL",
                "low": float(highs[i]),
                "high": float(lows[i - 2]),
                "active_from": times[i] + tf_delta,
            })
    return fvgs


def detect_liquidity_sweeps(df: pd.DataFrame, tf_mins: int, lookback: int = 12) -> list[dict]:
    """استخراج مناطق سحب السيولة (Liquidity Sweep / Turtle Soup) فوق القمم أو تحت القيعان."""
    sweeps = []
    n = len(df)
    if n < lookback + 5:
        return sweeps

    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    times = df.index
    tf_delta = pd.Timedelta(minutes=tf_mins)

    for i in range(lookback, n):
        prev_h = float(np.max(highs[i - lookback : i]))
        prev_l = float(np.min(lows[i - lookback : i]))

        # سحب سيولة القيعان (Bullish Sweep)
        if lows[i] < prev_l and closes[i] > prev_l:
            sweeps.append({
                "dir": "BUY",
                "low": float(lows[i]),
                "high": float(max(opens[i], closes[i])),
                "active_from": times[i] + tf_delta,
            })
        # سحب سيولة القمم (Bearish Sweep)
        elif highs[i] > prev_h and closes[i] < prev_h:
            sweeps.append({
                "dir": "SELL",
                "low": float(min(opens[i], closes[i])),
                "high": float(highs[i]),
                "active_from": times[i] + tf_delta,
            })
    return sweeps


def detect_breaker_blocks(df: pd.DataFrame, tf_mins: int) -> list[dict]:
    """استخراج مناطق Breaker Blocks (أوردر بلوك فاشل تم كسره بقوة وتحول لمنطقة انعكاس)."""
    breakers = []
    n = len(df)
    if n < 25:
        return breakers

    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    times = df.index
    tf_delta = pd.Timedelta(minutes=tf_mins)

    for i in range(6, n - 6):
        # Bullish Breaker: قمة سابقة كُسرت ثم انهارت ثم عاد السعر واخترقها بقوة
        if closes[i] > opens[i] and highs[i] == np.max(highs[i - 5 : i + 1]):
            for j in range(i + 2, min(i + 7, n)):
                if closes[j] > highs[i] and closes[j - 1] < lows[i]:
                    breakers.append({
                        "dir": "BUY",
                        "low": float(lows[i]),
                        "high": float(highs[i]),
                        "active_from": times[j] + tf_delta,
                    })
                    break

        # Bearish Breaker
        elif closes[i] < opens[i] and lows[i] == np.min(lows[i - 5 : i + 1]):
            for j in range(i + 2, min(i + 7, n)):
                if closes[j] < lows[i] and closes[j - 1] > highs[i]:
                    breakers.append({
                        "dir": "SELL",
                        "low": float(lows[i]),
                        "high": float(highs[i]),
                        "active_from": times[j] + tf_delta,
                    })
                    break
    return breakers


def detect_ote_zones(df: pd.DataFrame, tf_mins: int) -> list[dict]:
    """استخراج مناطق التصحيح الذهبي ICT OTE (61.8% - 78.6% Fibonacci) بعد كسر هيكل."""
    otes = []
    n = len(df)
    if n < 20:
        return otes

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    times = df.index
    tf_delta = pd.Timedelta(minutes=tf_mins)

    for i in range(10, n - 2):
        swing_l = float(np.min(lows[i - 10 : i]))
        swing_h = float(np.max(highs[i - 10 : i]))
        rng = swing_h - swing_l
        if rng <= 0:
            continue

        # موجة صعود تكسر القمة -> منطقة OTE للشراء
        if closes[i] > swing_h and closes[i - 1] <= swing_h:
            top_ote = closes[i] - 0.618 * (closes[i] - swing_l)
            bot_ote = closes[i] - 0.786 * (closes[i] - swing_l)
            otes.append({
                "dir": "BUY",
                "low": float(bot_ote),
                "high": float(top_ote),
                "active_from": times[i] + tf_delta,
            })
        # موجة هبوط تكسر القاع -> منطقة OTE للبيع
        elif closes[i] < swing_l and closes[i - 1] >= swing_l:
            bot_ote = closes[i] + 0.618 * (swing_h - closes[i])
            top_ote = closes[i] + 0.786 * (swing_h - closes[i])
            otes.append({
                "dir": "SELL",
                "low": float(bot_ote),
                "high": float(top_ote),
                "active_from": times[i] + tf_delta,
            })
    return otes


def detect_asian_session_sweeps(df_1m: pd.DataFrame) -> list[dict]:
    """استخراج مناطق السيولة للجلسة الآسيوية (00:00 - 07:00 UTC) لاستهدافها في لندن ونيويورك."""
    zones = []
    df_copy = df_1m.copy()
    df_copy["date"] = df_copy.index.date
    df_copy["hour"] = df_copy.index.hour

    for dt_val, grp in df_copy.groupby("date"):
        asian = grp[(grp["hour"] >= 0) & (grp["hour"] < 7)]
        if len(asian) < 60:
            continue
        a_high = float(asian["high"].max())
        a_low = float(asian["low"].min())
        a_rng = a_high - a_low
        if a_rng <= 0:
            continue
        active_t = asian.index[-1] + pd.Timedelta(minutes=1)
        # منطقة شراء أسفل قاع آسيا
        zones.append({
            "dir": "BUY",
            "low": a_low - 0.35 * a_rng,
            "high": a_low + 0.05 * a_rng,
            "active_from": active_t,
        })
        # منطقة بيع أعلى قمة آسيا
        zones.append({
            "dir": "SELL",
            "low": a_high - 0.05 * a_rng,
            "high": a_high + 0.35 * a_rng,
            "active_from": active_t,
        })
    return zones


# ═══════════════════════════════════════════════════════════════════════════
# 2. محركات استخراج إشارات الدخول على فريم التنفيذ (LTF Execution Engines)
# ═══════════════════════════════════════════════════════════════════════════

def is_confirm_candle(o_prev: float, c_prev: float, o_curr: float, c_curr: float, direction: str) -> bool:
    prev_top = max(o_prev, c_prev)
    prev_bot = min(o_prev, c_prev)
    prev_body = abs(c_prev - o_prev)
    curr_body = abs(c_curr - o_curr)

    if direction == "BUY":
        if c_curr <= o_curr:
            return False
        return (c_curr > prev_top) or (c_curr > prev_top and o_curr <= prev_bot and curr_body > prev_body)
    else:
        if c_curr >= o_curr:
            return False
        return (c_curr < prev_bot) or (c_curr < prev_bot and o_curr >= prev_top and curr_body > prev_body)


def generate_candidates_ltf(
    df_ltf: pd.DataFrame,
    zones: list[dict],
    mode: str,
    wait_bars: int = 60,
    htf_ema_series: pd.Series | None = None,
    pip_size: float = 0.0001,
) -> list[dict]:
    """
    استخراج جميع فرص الدخول المكتملة وفق أحد أوضاع التنفيذ:
    - 'IDM_OB_CONFIRM' : كسر إنديوسمنت -> عودة لأوردر بلوك LTF -> شمعة تأكيد (نموذج المستخدم)
    - 'CHOCH_CONFIRM'  : كسر إنديوسمنت/هيكل -> شمعة تأكيد مباشرة بدون انتظار إعادة اختبار ثانية
    - 'DIRECT_ENGULF'  : لمس المنطقة + شمعة ابتلاعية/قوية مباشرة للخروج من المنطقة
    - 'DOUBLE_SWEEP'   : لمس المنطقة + سحب قاع/قمة فرعي داخل المنطقة + كسر هيكل وتأكيد
    """
    candidates = []
    n = len(df_ltf)
    if n < 30 or not zones:
        return candidates

    times = df_ltf.index
    opens = df_ltf["open"].to_numpy()
    highs = df_ltf["high"].to_numpy()
    lows = df_ltf["low"].to_numpy()
    closes = df_ltf["close"].to_numpy()
    ema_vals = htf_ema_series.to_numpy() if htf_ema_series is not None else None

    pool = [{**z, "used": False} for z in zones]
    setup = None

    for i in range(10, n):
        t = times[i]
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]

        # إبطال المناطق التي اخترقت بالكامل
        for z in pool:
            if z["used"] or z["active_from"] > t:
                continue
            if z["dir"] == "BUY" and c < z["low"]:
                z["used"] = True
            elif z["dir"] == "SELL" and c > z["high"]:
                z["used"] = True

        # البحث عن لمس منطقة نشطة
        if setup is None:
            for z in pool:
                if z["used"] or z["active_from"] > t:
                    continue
                if (l <= z["high"]) and (h >= z["low"]):
                    idm = float(np.max(highs[max(0, i - 8) : i])) if z["dir"] == "BUY" else float(np.min(lows[max(0, i - 8) : i]))
                    setup = {
                        "dir": z["dir"],
                        "z_low": z["low"],
                        "z_high": z["high"],
                        "tap_idx": i,
                        "idm": idm,
                        "idm_broken": False,
                        "swept_micro": False,
                        "micro_extreme": float(l) if z["dir"] == "BUY" else float(h),
                        "ltf_ob_low": None,
                        "ltf_ob_high": None,
                        "retested": False,
                    }
                    z["used"] = True
                    break
            if setup is None:
                continue

        # فحص انتهاء المهلة أو كسر المنطقة
        if (i - setup["tap_idx"]) > wait_bars:
            setup = None
            continue
        if setup["dir"] == "BUY" and c < setup["z_low"]:
            setup = None
            continue
        if setup["dir"] == "SELL" and c > setup["z_high"]:
            setup = None
            continue

        d = setup["dir"]

        # الوضع 1: دخول مباشر بشمعة تأكيد قوية عند الارتداد من المنطقة
        if mode == "DIRECT_ENGULF":
            if i > setup["tap_idx"] and is_confirm_candle(opens[i - 1], closes[i - 1], o, c, d):
                raw_sl = float(min(lows[setup["tap_idx"] : i + 1])) if d == "BUY" else float(max(highs[setup["tap_idx"] : i + 1]))
                candidates.append(_pack_candidate(i, t, d, c, raw_sl, ema_vals, pip_size))
                setup = None
            continue

        # الوضع 2: سحب سيولة مزدوج (Double Sweep) داخل المنطقة ثم كسر الهيكل
        if mode == "DOUBLE_SWEEP":
            if d == "BUY":
                if l < setup["micro_extreme"] and c >= setup["micro_extreme"]:
                    setup["swept_micro"] = True
                    setup["micro_extreme"] = float(l)
                elif l < setup["micro_extreme"]:
                    setup["micro_extreme"] = float(l)
                if setup["swept_micro"] and c > setup["idm"] and is_confirm_candle(opens[i - 1], closes[i - 1], o, c, d):
                    candidates.append(_pack_candidate(i, t, d, c, setup["micro_extreme"], ema_vals, pip_size))
                    setup = None
            else:
                if h > setup["micro_extreme"] and c <= setup["micro_extreme"]:
                    setup["swept_micro"] = True
                    setup["micro_extreme"] = float(h)
                elif h > setup["micro_extreme"]:
                    setup["micro_extreme"] = float(h)
                if setup["swept_micro"] and c < setup["idm"] and is_confirm_candle(opens[i - 1], closes[i - 1], o, c, d):
                    candidates.append(_pack_candidate(i, t, d, c, setup["micro_extreme"], ema_vals, pip_size))
                    setup = None
            continue

        # المرحلة A المشتركة لـ CHoCH_CONFIRM و IDM_OB_CONFIRM: كسر الإنديوسمنت
        if not setup["idm_broken"]:
            if d == "BUY":
                if i >= 2 and highs[i - 1] < setup["idm"] and highs[i - 1] > highs[i - 2] and highs[i - 1] > h:
                    setup["idm"] = float(highs[i - 1])
                if c > setup["idm"]:
                    ob_idx = None
                    for k in range(i - 1, max(setup["tap_idx"] - 3, 0) - 1, -1):
                        if closes[k] < opens[k]:
                            ob_idx = k
                            break
                    if ob_idx is not None:
                        setup["idm_broken"] = True
                        setup["ltf_ob_low"] = float(lows[ob_idx])
                        setup["ltf_ob_high"] = float(highs[ob_idx])
                    else:
                        setup = None
            else:
                if i >= 2 and lows[i - 1] > setup["idm"] and lows[i - 1] < lows[i - 2] and lows[i - 1] < l:
                    setup["idm"] = float(lows[i - 1])
                if c < setup["idm"]:
                    ob_idx = None
                    for k in range(i - 1, max(setup["tap_idx"] - 3, 0) - 1, -1):
                        if closes[k] > opens[k]:
                            ob_idx = k
                            break
                    if ob_idx is not None:
                        setup["idm_broken"] = True
                        setup["ltf_ob_low"] = float(lows[ob_idx])
                        setup["ltf_ob_high"] = float(highs[ob_idx])
                    else:
                        setup = None

            if setup is not None and setup["idm_broken"] and mode == "CHOCH_CONFIRM":
                raw_sl = setup["ltf_ob_low"] if d == "BUY" else setup["ltf_ob_high"]
                candidates.append(_pack_candidate(i, t, d, c, raw_sl, ema_vals, pip_size))
                setup = None
            continue

        # المرحلة B و C لوضع IDM_OB_CONFIRM: العودة إلى أوردر بلوك LTF + شمعة تأكيد
        if mode == "IDM_OB_CONFIRM" and setup["idm_broken"]:
            if not setup["retested"]:
                if d == "BUY":
                    if c < setup["ltf_ob_low"]:
                        setup = None
                        continue
                    if l <= setup["ltf_ob_high"]:
                        setup["retested"] = True
                else:
                    if c > setup["ltf_ob_high"]:
                        setup = None
                        continue
                    if h >= setup["ltf_ob_low"]:
                        setup["retested"] = True

            if setup is not None and setup["retested"]:
                if d == "BUY" and c < setup["ltf_ob_low"]:
                    setup = None
                    continue
                if d == "SELL" and c > setup["ltf_ob_high"]:
                    setup = None
                    continue
                if is_confirm_candle(opens[i - 1], closes[i - 1], o, c, d):
                    raw_sl = setup["ltf_ob_low"] if d == "BUY" else setup["ltf_ob_high"]
                    candidates.append(_pack_candidate(i, t, d, c, raw_sl, ema_vals, pip_size))
                    setup = None

    return candidates


def _pack_candidate(idx: int, t: pd.Timestamp, d: str, close_px: float, raw_sl: float, ema_vals, pip_size: float) -> dict:
    trend_ok = True
    if ema_vals is not None and np.isfinite(ema_vals[idx]):
        trend_ok = (close_px > ema_vals[idx]) if d == "BUY" else (close_px < ema_vals[idx])
    return {
        "idx": idx,
        "time": t,
        "hour": int(t.hour),
        "dir": d,
        "close": float(close_px),
        "raw_sl": float(raw_sl),
        "trend_ok": bool(trend_ok),
        "pip_size": pip_size,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 3. محرك محاكاة الصفقات السريع مع خصم السبريد الحقيقي (Bid/Ask)
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_candidates(
    df_ltf: pd.DataFrame,
    candidates: list[dict],
    spread_pips: float,
    max_sl_points: float,
    rr_target: float,
    be_at_r: float | None,
    require_trend: bool = False,
    session_hours: tuple[int, int] | None = None,
) -> list[dict]:
    """تقييم قائمة فرص الدخول وفق قواعد إدارة المخاطر والسبريد بدقة."""
    if not candidates:
        return []

    highs = df_ltf["high"].to_numpy()
    lows = df_ltf["low"].to_numpy()
    times = df_ltf.index
    n = len(df_ltf)

    trades = []
    last_exit_idx = -1

    for cand in candidates:
        idx = cand["idx"]
        if idx <= last_exit_idx or idx >= n - 2:
            continue

        if require_trend and not cand["trend_ok"]:
            continue

        if session_hours is not None:
            h_start, h_end = session_hours
            if not (h_start <= cand["hour"] < h_end):
                continue

        pip_size = cand["pip_size"]
        spread_px = spread_pips * pip_size
        buf_px = SL_BUFFER_PIPS * pip_size
        max_sl_px = (max_sl_points / 10.0) * pip_size
        d = cand["dir"]

        if d == "BUY":
            entry = cand["close"] + spread_px
            sl = cand["raw_sl"] - buf_px
            sl_dist = entry - sl
            if sl_dist <= 0 or sl_dist > max_sl_px:
                continue
            tp = entry + rr_target * sl_dist
            be_trig = (entry + be_at_r * sl_dist) if be_at_r is not None else None
            be_locked = False

            for j in range(idx + 1, n):
                if lows[j] <= sl:
                    r_res = 0.0 if be_locked else -1.0
                    trades.append({
                        "entry_time": cand["time"],
                        "exit_time": times[j],
                        "outcome": "BE" if be_locked else "WIN" if r_res > 0 else "LOSS",
                        "r": r_res,
                        "sl_pts": round((sl_dist / pip_size) * 10.0, 1),
                    })
                    last_exit_idx = j
                    break
                if be_trig is not None and (not be_locked) and highs[j] >= be_trig:
                    be_locked = True
                    sl = entry
                if highs[j] >= tp:
                    trades.append({
                        "entry_time": cand["time"],
                        "exit_time": times[j],
                        "outcome": "WIN",
                        "r": rr_target,
                        "sl_pts": round((sl_dist / pip_size) * 10.0, 1),
                    })
                    last_exit_idx = j
                    break

        else:  # SELL (يُراعى السبريد عند ضرب الوقف أو الهدف لأن البيع يُغلق على Ask)
            entry = cand["close"]
            sl = cand["raw_sl"] + buf_px + spread_px
            sl_dist = sl - entry
            if sl_dist <= 0 or sl_dist > max_sl_px:
                continue
            tp = entry - rr_target * sl_dist
            be_trig = (entry - be_at_r * sl_dist) if be_at_r is not None else None
            be_locked = False

            for j in range(idx + 1, n):
                ask_high = highs[j] + spread_px
                ask_low = lows[j] + spread_px
                if ask_high >= sl:
                    r_res = 0.0 if be_locked else -1.0
                    trades.append({
                        "entry_time": cand["time"],
                        "exit_time": times[j],
                        "outcome": "BE" if be_locked else "LOSS",
                        "r": r_res,
                        "sl_pts": round((sl_dist / pip_size) * 10.0, 1),
                    })
                    last_exit_idx = j
                    break
                if be_trig is not None and (not be_locked) and ask_low <= be_trig:
                    be_locked = True
                    sl = entry
                if ask_low <= tp:
                    trades.append({
                        "entry_time": cand["time"],
                        "exit_time": times[j],
                        "outcome": "WIN",
                        "r": rr_target,
                        "sl_pts": round((sl_dist / pip_size) * 10.0, 1),
                    })
                    last_exit_idx = j
                    break

    return trades


# ═══════════════════════════════════════════════════════════════════════════
# 4. حساب الإحصائيات وفحص الثبات (In-Sample vs Hold-Out)
# ═══════════════════════════════════════════════════════════════════════════

def compute_metrics(strat_id: str, model_name: str, profile_name: str, trades: list[dict]) -> dict:
    total = len(trades)
    if total == 0:
        return {
            "id": strat_id, "model": model_name, "profile": profile_name,
            "trades": 0, "wins": 0, "be": 0, "losses": 0,
            "win_rate": 0.0, "non_loss": 0.0, "net_r": 0.0, "net_usd": 0.0,
            "pf": 0.0, "max_dd_usd": 0.0, "is_r": 0.0, "ho_r": 0.0, "stable": False,
        }

    ordered = sorted(trades, key=lambda x: x["entry_time"])
    wins = sum(1 for t in ordered if t["outcome"] == "WIN")
    be = sum(1 for t in ordered if t["outcome"] == "BE")
    losses = sum(1 for t in ordered if t["outcome"] == "LOSS")

    net_r = sum(t["r"] for t in ordered)
    gross_win = sum(t["r"] * RISK_USD for t in ordered if t["r"] > 0)
    gross_loss = sum(abs(t["r"]) * RISK_USD for t in ordered if t["r"] < 0)
    pf = (gross_win / gross_loss) if gross_loss > 0 else 99.0

    eq = peak = max_dd = 0.0
    for t in ordered:
        eq += t["r"] * RISK_USD
        if eq > peak:
            peak = eq
        max_dd = max(max_dd, peak - eq)

    split = max(1, int(total * 0.70))
    is_r = sum(t["r"] for t in ordered[:split])
    ho_r = sum(t["r"] for t in ordered[split:])
    stable = (total >= 15) and (net_r > 0) and (is_r > 0) and (ho_r > 0) and (pf >= 1.15)

    return {
        "id": strat_id,
        "model": model_name,
        "profile": profile_name,
        "trades": total,
        "wins": wins,
        "be": be,
        "losses": losses,
        "win_rate": round((wins / total) * 100.0, 1),
        "non_loss": round(((wins + be) / total) * 100.0, 1),
        "net_r": round(net_r, 2),
        "net_usd": round(net_r * RISK_USD, 1),
        "pf": round(pf, 2),
        "max_dd_usd": round(max_dd, 1),
        "is_r": round(is_r, 2),
        "ho_r": round(ho_r, 2),
        "stable": stable,
    }


def main():
    t0 = time.time()
    logger.info("=" * 110)
    logger.info("SMC & PRICE ACTION 90-STRATEGY QUANT LAB (15 Entry Models x 6 Risk/Filter Profiles)")
    logger.info("=" * 110)

    # تعريف الـ 15 نموذج دخول من عائلة SMC / Order Blocks / Liquidity / CHoCH
    entry_models = [
        ("M01_OB_15m_M1_IDM",        "1m", "IDM_OB_CONFIRM", 60),
        ("M02_OB_FVG_15m_M1_IDM",    "1m", "IDM_OB_CONFIRM", 60),
        ("M03_OB_1H_M1_IDM",         "1m", "IDM_OB_CONFIRM", 90),
        ("M04_OB_FVG_1H_M1_CHOCH",   "1m", "CHOCH_CONFIRM",  90),
        ("M05_FVG_15m_M1_CHOCH",     "1m", "CHOCH_CONFIRM",  60),
        ("M06_LiqSweep_15m_M1_CHOCH","1m", "CHOCH_CONFIRM",  60),
        ("M07_LiqSweep_1H_M1_IDM",   "1m", "IDM_OB_CONFIRM", 90),
        ("M08_Breaker_15m_M1_IDM",   "1m", "IDM_OB_CONFIRM", 60),
        ("M09_AsianSweep_M1_CHOCH",  "1m", "CHOCH_CONFIRM",  90),
        ("M10_OB_FVG_15m_M1_Direct", "1m", "DIRECT_ENGULF",  45),
        ("M11_OB_FVG_5m_M1_IDM",     "1m", "IDM_OB_CONFIRM", 45),
        ("M12_M5_OB_15m_M5_IDM",     "5m", "IDM_OB_CONFIRM", 24),
        ("M13_M5_LiqSweep_1H_M5",    "5m", "CHOCH_CONFIRM",  24),
        ("M14_OTE_Fib_15m_M1_CHOCH", "1m", "CHOCH_CONFIRM",  60),
        ("M15_DoubleSweep_15m_M1",   "1m", "DOUBLE_SWEEP",   60),
    ]

    # تعريف الـ 6 أنظمة إدارة مخاطر وفلاتر (15 x 6 = 90 استراتيجية)
    risk_profiles = [
        ("P1_Orig_60pt_BE1_TP2",      60.0,  2.0, 1.0,  False, None),
        ("P2_NoBE_60pt_TP2",          60.0,  2.0, None, False, None),
        ("P3_Killzone_Trend_100_TP2", 100.0, 2.0, None, True,  (7, 17)),
        ("P4_Killzone_Trend_120_TP25",120.0, 2.5, 1.5,  True,  (7, 17)),
        ("P5_Killzone_Trend_150_TP3", 150.0, 3.0, 1.5,  True,  (7, 17)),
        ("P6_AllHrs_150pt_BE15_TP25", 150.0, 2.5, 1.5,  False, None),
    ]

    # تجميع الفرص لكل نموذج عبر الـ 14 زوجاً
    all_candidates = {m[0]: {} for m in entry_models}
    pair_frames = {}
    loaded_pairs = 0

    for pair in PAIRS:
        df_1m = yf.download(pair, period="7d", interval="1m", progress=False, auto_adjust=False)
        if df_1m.empty or len(df_1m) < 400:
            df_1m = yf.download(pair, period="5d", interval="1m", progress=False, auto_adjust=False)
        if df_1m.empty or len(df_1m) < 400:
            logger.warning(f"Skipping {pair}: insufficient 1m candles")
            continue

        if isinstance(df_1m.columns, pd.MultiIndex):
            df_1m.columns = df_1m.columns.get_level_values(0)
        df_1m.columns = [c.lower() for c in df_1m.columns]
        df_1m = df_1m[["open", "high", "low", "close"]].dropna()
        if df_1m.index.tz is None:
            df_1m.index = df_1m.index.tz_localize("UTC")

        agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
        df_5m = df_1m.resample("5min", label="left", closed="left").agg(agg).dropna()
        df_15m = df_1m.resample("15min", label="left", closed="left").agg(agg).dropna()
        df_1h = df_1m.resample("1h", label="left", closed="left").agg(agg).dropna()

        # اتجاه 1H عبر EMA 200 (مُسقط على 1m و 5m بدون أي استباق مستقبلي)
        ema200_1h = df_1h["close"].ewm(span=200, adjust=False).mean().shift(1)
        ema_on_1m = ema200_1h.reindex(df_1m.index, method="ffill")
        ema_on_5m = ema200_1h.reindex(df_5m.index, method="ffill")

        pip_size = 0.01 if "JPY" in pair else 0.0001
        pair_frames[pair] = {"1m": df_1m, "5m": df_5m, "pip_size": pip_size}

        # استخراج مناطق HTF مرة واحدة لكل زوج
        zones_map = {
            "M01_OB_15m_M1_IDM":         detect_order_blocks(df_15m, 15, require_fvg=False),
            "M02_OB_FVG_15m_M1_IDM":     detect_order_blocks(df_15m, 15, require_fvg=True),
            "M03_OB_1H_M1_IDM":          detect_order_blocks(df_1h,  60, require_fvg=False),
            "M04_OB_FVG_1H_M1_CHOCH":    detect_order_blocks(df_1h,  60, require_fvg=True),
            "M05_FVG_15m_M1_CHOCH":      detect_fvg_zones(df_15m, 15),
            "M06_LiqSweep_15m_M1_CHOCH": detect_liquidity_sweeps(df_15m, 15, lookback=12),
            "M07_LiqSweep_1H_M1_IDM":    detect_liquidity_sweeps(df_1h,  60, lookback=10),
            "M08_Breaker_15m_M1_IDM":    detect_breaker_blocks(df_15m, 15),
            "M09_AsianSweep_M1_CHOCH":   detect_asian_session_sweeps(df_1m),
            "M10_OB_FVG_15m_M1_Direct":  detect_order_blocks(df_15m, 15, require_fvg=True),
            "M11_OB_FVG_5m_M1_IDM":      detect_order_blocks(df_5m,   5, require_fvg=True),
            "M12_M5_OB_15m_M5_IDM":      detect_order_blocks(df_15m, 15, require_fvg=False),
            "M13_M5_LiqSweep_1H_M5":     detect_liquidity_sweeps(df_1h,  60, lookback=10),
            "M14_OTE_Fib_15m_M1_CHOCH":  detect_ote_zones(df_15m, 15),
            "M15_DoubleSweep_15m_M1":    detect_liquidity_sweeps(df_15m, 15, lookback=12),
        }

        for m_name, ltf_key, exec_mode, wait_b in entry_models:
            df_exec = df_1m if ltf_key == "1m" else df_5m
            ema_ref = ema_on_1m if ltf_key == "1m" else ema_on_5m
            cands = generate_candidates_ltf(
                df_ltf=df_exec,
                zones=zones_map[m_name],
                mode=exec_mode,
                wait_bars=wait_b,
                htf_ema_series=ema_ref,
                pip_size=pip_size,
            )
            all_candidates[m_name][pair] = cands

        loaded_pairs += 1
        logger.info(f"[{loaded_pairs:02d}/{len(PAIRS)}] {pair:<10} | 1m bars={len(df_1m)} | 5m bars={len(df_5m)}")

    # تشغيل التقييم الكامل للـ 90 استراتيجية
    all_results = []
    best_trades_export = []
    strat_idx = 0

    for m_name, ltf_key, _, _ in entry_models:
        for p_name, max_pts, rr_tgt, be_r, req_trend, sess in risk_profiles:
            strat_idx += 1
            sid = f"S{strat_idx:02d}"
            strat_trades = []

            for pair, frames in pair_frames.items():
                spread = 0.5 if pair in MAJORS else 0.7
                tr = evaluate_candidates(
                    df_ltf=frames[ltf_key],
                    candidates=all_candidates[m_name].get(pair, []),
                    spread_pips=spread,
                    max_sl_points=max_pts,
                    rr_target=rr_tgt,
                    be_at_r=be_r,
                    require_trend=req_trend,
                    session_hours=sess,
                )
                for item in tr:
                    item["pair"] = pair
                    item["strategy"] = f"{sid}_{m_name}__{p_name}"
                strat_trades.extend(tr)

            metrics = compute_metrics(sid, m_name, p_name, strat_trades)
            all_results.append(metrics)

    # ترتيب الاستراتيجيات الـ 90 حسب صافي الربح (Net R) ومعامل الربح (PF)
    ranked = sorted(all_results, key=lambda x: (x["stable"], x["net_r"], x["pf"]), reverse=True)

    # تصدير صفقات أفضل استراتيجية رابحة (إن وجدت)
    if ranked and ranked[0]["trades"] > 0:
        top_m = ranked[0]["model"]
        top_p = ranked[0]["profile"]
        p_cfg = next(p for p in risk_profiles if p[0] == top_p)
        m_ltf = next(m[1] for m in entry_models if m[0] == top_m)
        for pair, frames in pair_frames.items():
            spread = 0.5 if pair in MAJORS else 0.7
            tr = evaluate_candidates(
                df_ltf=frames[m_ltf],
                candidates=all_candidates[top_m].get(pair, []),
                spread_pips=spread,
                max_sl_points=p_cfg[1],
                rr_target=p_cfg[2],
                be_at_r=p_cfg[3],
                require_trend=p_cfg[4],
                session_hours=p_cfg[5],
            )
            for item in tr:
                best_trades_export.append({
                    "pair": pair,
                    "entry_time": str(item["entry_time"]),
                    "exit_time": str(item["exit_time"]),
                    "outcome": item["outcome"],
                    "r": item["r"],
                    "sl_pts": item["sl_pts"],
                })

    elapsed = round(time.time() - t0, 1)
    winners_count = sum(1 for r in ranked if r["net_r"] > 0 and r["trades"] >= 10)
    stable_count = sum(1 for r in ranked if r["stable"])

    print("\n" + "=" * 145)
    print(f"SMC 90-STRATEGY LAB RESULTS | Pairs={loaded_pairs} | Profitable(>=10 tr)={winners_count}/90 | Stable(IS+HO)={stable_count}/90 | Time={elapsed}s")
    print("=" * 145)
    print(
        f"{'Rank':<4} | {'ID':<3} | {'Entry Model':<25} | {'Risk & Filter Profile':<26} | "
        f"{'Trd':>4} | {'Win':>3} | {'BE':>3} | {'Los':>3} | {'Win%':>5} | {'NonL%':>5} | "
        f"{'Net R':>7} | {'Net $':>8} | {'PF':>5} | {'DD $':>6} | {'IS R':>6} | {'HO R':>6} | {'Status':<6}"
    )
    print("-" * 145)
    for rank_i, r in enumerate(ranked[:30], 1):
        st = "STABLE" if r["stable"] else ("PROFIT" if r["net_r"] > 0 else "LOSS")
        print(
            f"{rank_i:<4} | {r['id']:<3} | {r['model']:<25} | {r['profile']:<26} | "
            f"{r['trades']:>4} | {r['wins']:>3} | {r['be']:>3} | {r['losses']:>3} | "
            f"{r['win_rate']:>4.1f}% | {r['non_loss']:>4.1f}% | "
            f"{r['net_r']:>+6.1f}R | {r['net_usd']:>+7.1f}$ | {r['pf']:>5.2f} | {r['max_dd_usd']:>5.1f}$ | "
            f"{r['is_r']:>+5.1f} | {r['ho_r']:>+5.1f} | {st:<6}"
        )
    print("=" * 145)

    print("\n--- BOTTOM 5 WORST STRATEGIES (FOR COMPARISON) ---")
    for r in ranked[-5:]:
        print(
            f"{r['id']:<3} | {r['model']:<25} | {r['profile']:<26} | Trd={r['trades']:>4} | "
            f"Win%={r['win_rate']:>4.1f}% | Net={r['net_r']:>+6.1f}R ({r['net_usd']:>+7.1f}$) | PF={r['pf']:>4.2f}"
        )

    with open("backtest_trend_result.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "lab": "SMC_90_Strategies_Quant_Lab",
                "pairs_tested": loaded_pairs,
                "total_strategies": len(ranked),
                "profitable_strategies": winners_count,
                "stable_strategies": stable_count,
                "top_30": ranked[:30],
                "all_90": ranked,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    if best_trades_export:
        pd.DataFrame(best_trades_export).to_csv("backtest_trend_trades.csv", index=False)

    print("\n[DONE] Full 90-strategy report saved to backtest_trend_result.json")


if __name__ == "__main__":
    main()
