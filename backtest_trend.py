import json
import logging
import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("SMC_M1_LAB")

# أزواج الفوركس الرئيسية والتقاطعية عالية السيولة (مناسبة لفريم الدقيقة والسبريد المنخفض)
PAIRS = [
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X", "USDCHF=X",
    "EURGBP=X", "EURJPY=X", "GBPJPY=X", "AUDJPY=X", "EURAUD=X", "EURCHF=X", "GBPAUD=X",
]

RISK_USD = 10.0           # مخاطرة ثابتة 10$ لكل صفقة
SPREAD_PIPS = 0.5         # خصم سبريد واقعي 0.5 بيب (5 بوينت)
SL_BUFFER_PIPS = 0.2      # هامش أمان 2 بوينت فوق/تحت أوردر بلوك الدقيقة
MAX_SETUP_WAIT_MINS = 90  # أقصى مدة انتظار لاكتمال شروط الدقيقة بعد لمس منطقة الفريم الأكبر


def detect_htf_order_blocks(df: pd.DataFrame, tf_label: str, require_fvg: bool = False) -> list[dict]:
    """
    استخراج مناطق الأوردر بلوك (Order Blocks) على الفريمات الأكبر (15m, 5m, 3m):
    - Bullish OB: آخر شمعة هابطة قبل موجة صعود تكسر قمة سابقة (BOS)
    - Bearish OB: آخر شمعة صاعدة قبل موجة هبوط تكسر قاع سابق (BOS)
    """
    obs = []
    n = len(df)
    if n < 20:
        return obs

    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    times = df.index

    swing_lookback = 6
    for i in range(swing_lookback, n - 3):
        recent_swing_high = np.max(highs[i - swing_lookback : i])
        recent_swing_low = np.min(lows[i - swing_lookback : i])

        # 1) Bullish Order Block (شمعة هابطة يتبعها اندفاع صاعد يكسر القمة)
        if closes[i] < opens[i]:
            impulse_high = np.max(highs[i + 1 : i + 4])
            impulse_close = np.max(closes[i + 1 : i + 4])
            has_fvg = lows[i + 2] > highs[i]
            if impulse_close > recent_swing_high and impulse_high > highs[i]:
                if (not require_fvg) or has_fvg:
                    obs.append({
                        "tf": tf_label,
                        "dir": "BUY",
                        "low": float(lows[i]),
                        "high": float(highs[i]),
                        "created_time": times[i + 2],
                        "active": True,
                    })

        # 2) Bearish Order Block (شمعة صاعدة يتبعها اندفاع هابط يكسر القاع)
        elif closes[i] > opens[i]:
            impulse_low = np.min(lows[i + 1 : i + 4])
            impulse_close = np.min(closes[i + 1 : i + 4])
            has_fvg = highs[i + 2] < lows[i]
            if impulse_close < recent_swing_low and impulse_low < lows[i]:
                if (not require_fvg) or has_fvg:
                    obs.append({
                        "tf": tf_label,
                        "dir": "SELL",
                        "low": float(lows[i]),
                        "high": float(highs[i]),
                        "created_time": times[i + 2],
                        "active": True,
                    })
    return obs


def is_confirmation_candle(
    o_prev: float, c_prev: float,
    o_curr: float, c_curr: float,
    direction: str
) -> bool:
    """
    الشرط 3: شمعة تأكيد على فريم الدقيقة:
    - شمعة تكسر جسم اللي قبلها (إغلاق يتجاوز أعلى/أدنى جسم الشمعة السابقة)
    - أو شمعة ابتلاعية (Engulfing)
    """
    prev_body_top = max(o_prev, c_prev)
    prev_body_bot = min(o_prev, c_prev)
    prev_body_size = abs(c_prev - o_prev)
    curr_body_size = abs(c_curr - o_curr)

    if direction == "BUY":
        if c_curr <= o_curr:
            return False
        breaks_prev_body = c_curr > prev_body_top
        is_engulfing = (c_curr > prev_body_top) and (o_curr <= prev_body_bot) and (curr_body_size > prev_body_size)
        return breaks_prev_body or is_engulfing

    else:  # SELL
        if c_curr >= o_curr:
            return False
        breaks_prev_body = c_curr < prev_body_bot
        is_engulfing = (c_curr < prev_body_bot) and (o_curr >= prev_body_top) and (curr_body_size > prev_body_size)
        return breaks_prev_body or is_engulfing


def simulate_pair_smc(
    df_1m: pd.DataFrame,
    htf_obs: list[dict],
    pip_size: float,
    max_sl_points: float = 60.0,
    use_be_at_1r: bool = True,
    spread_pips: float = SPREAD_PIPS,
) -> list[dict]:
    """
    محاكاة الاستراتيجية خطوة بخطوة على فريم الدقيقة (1m):
    1. وصول السعر لمنطقة HTF OB (15m / 5m / 3m)
    2. تحديد آخر تصحيح / إنديوسمنت (IDM) على 1m وانتظار كسره
    3. تحديد 1m OB وانتظار العودة إليه + شمعة تأكيد (كسر جسم أو ابتلاعية)
    4. فحص شرط وقف الخسارة <= max_sl_points (60 نقطة = 6.0 بيب)
    5. إدارة الصفقة: تأمين عند 1:1 (Breakeven) وهدف 1:2
    """
    trades = []
    n = len(df_1m)
    if n < 50:
        return trades

    times = df_1m.index
    opens = df_1m["open"].to_numpy()
    highs = df_1m["high"].to_numpy()
    lows = df_1m["low"].to_numpy()
    closes = df_1m["close"].to_numpy()

    max_sl_price = (max_sl_points / 10.0) * pip_size
    spread_price = spread_pips * pip_size
    buffer_price = SL_BUFFER_PIPS * pip_size

    obs_pool = [dict(ob) for ob in htf_obs]

    setup = None
    in_trade = False
    trade_data = None

    for i in range(10, n):
        t = times[i]
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]

        # ─── أولاً: إدارة الصفقة المفتوحة حالياً ───
        if in_trade and trade_data is not None:
            d = trade_data["dir"]
            entry = trade_data["entry"]
            sl = trade_data["sl"]
            tp = trade_data["tp"]
            be_trigger = trade_data["be_trigger"]
            be_locked = trade_data["be_locked"]

            if d == "BUY":
                if l <= sl:
                    r_mult = 0.0 if be_locked else -1.0
                    outcome = "BE" if be_locked else "LOSS"
                    trades.append({**trade_data, "exit_time": t, "outcome": outcome, "r": r_mult})
                    in_trade = False
                    trade_data = None
                    continue

                if use_be_at_1r and (not be_locked) and h >= be_trigger:
                    be_locked = True
                    sl = entry
                    trade_data["be_locked"] = True
                    trade_data["sl"] = sl

                if h >= tp:
                    trades.append({**trade_data, "exit_time": t, "outcome": "WIN", "r": 2.0})
                    in_trade = False
                    trade_data = None
                    continue

            else:  # SELL
                if h >= sl:
                    r_mult = 0.0 if be_locked else -1.0
                    outcome = "BE" if be_locked else "LOSS"
                    trades.append({**trade_data, "exit_time": t, "outcome": outcome, "r": r_mult})
                    in_trade = False
                    trade_data = None
                    continue

                if use_be_at_1r and (not be_locked) and l <= be_trigger:
                    be_locked = True
                    sl = entry
                    trade_data["be_locked"] = True
                    trade_data["sl"] = sl

                if l <= tp:
                    trades.append({**trade_data, "exit_time": t, "outcome": "WIN", "r": 2.0})
                    in_trade = False
                    trade_data = None
                    continue

            continue

        # ─── ثانياً: تحديث صلاحية مناطق HTF OB ───
        for ob in obs_pool:
            if not ob["active"] or ob["created_time"] >= t:
                continue
            if ob["dir"] == "BUY" and c < ob["low"]:
                ob["active"] = False
            elif ob["dir"] == "SELL" and c > ob["high"]:
                ob["active"] = False

        # ─── ثالثاً: البحث عن لمس منطقة HTF OB إذا لم يكن هناك إعداد نشط ───
        if setup is None:
            for ob in obs_pool:
                if not ob["active"] or ob["created_time"] >= t:
                    continue
                touched = (l <= ob["high"]) and (h >= ob["low"])
                if touched:
                    lookback_slice_h = highs[max(0, i - 8) : i]
                    lookback_slice_l = lows[max(0, i - 8) : i]
                    if ob["dir"] == "BUY":
                        idm_level = float(np.max(lookback_slice_h))
                    else:
                        idm_level = float(np.min(lookback_slice_l))

                    setup = {
                        "htf_tf": ob["tf"],
                        "dir": ob["dir"],
                        "htf_low": ob["low"],
                        "htf_high": ob["high"],
                        "tap_time": t,
                        "tap_idx": i,
                        "idm_level": idm_level,
                        "idm_broken": False,
                        "m1_ob_low": None,
                        "m1_ob_high": None,
                        "m1_ob_retested": False,
                    }
                    ob["active"] = False
                    break
            continue

        # ─── رابعاً: تتبع مراحل فريم الدقيقة (1m) داخل الإعداد النشط ───
        if (t - setup["tap_time"]).total_seconds() > MAX_SETUP_WAIT_MINS * 60:
            setup = None
            continue
        if setup["dir"] == "BUY" and c < setup["htf_low"]:
            setup = None
            continue
        if setup["dir"] == "SELL" and c > setup["htf_high"]:
            setup = None
            continue

        # المرحلة A: انتظار كسر الإنديوسمنت / آخر تصحيح على 1m
        if not setup["idm_broken"]:
            if setup["dir"] == "BUY":
                if i >= 2 and highs[i - 1] < setup["idm_level"] and highs[i - 1] > highs[i - 2] and highs[i - 1] > h:
                    setup["idm_level"] = float(highs[i - 1])

                if c > setup["idm_level"]:
                    ob_idx = None
                    for k in range(i - 1, max(setup["tap_idx"] - 3, 0) - 1, -1):
                        if closes[k] < opens[k]:
                            ob_idx = k
                            break
                    if ob_idx is not None:
                        setup["idm_broken"] = True
                        setup["m1_ob_low"] = float(lows[ob_idx])
                        setup["m1_ob_high"] = float(highs[ob_idx])
                    else:
                        setup = None
            else:  # SELL
                if i >= 2 and lows[i - 1] > setup["idm_level"] and lows[i - 1] < lows[i - 2] and lows[i - 1] < l:
                    setup["idm_level"] = float(lows[i - 1])

                if c < setup["idm_level"]:
                    ob_idx = None
                    for k in range(i - 1, max(setup["tap_idx"] - 3, 0) - 1, -1):
                        if closes[k] > opens[k]:
                            ob_idx = k
                            break
                    if ob_idx is not None:
                        setup["idm_broken"] = True
                        setup["m1_ob_low"] = float(lows[ob_idx])
                        setup["m1_ob_high"] = float(highs[ob_idx])
                    else:
                        setup = None
            continue

        # المرحلة B: انتظار عودة السعر إلى أوردر بلوك الدقيقة (1m OB)
        if not setup["m1_ob_retested"]:
            if setup["dir"] == "BUY":
                if c < setup["m1_ob_low"]:
                    setup = None
                    continue
                if l <= setup["m1_ob_high"]:
                    setup["m1_ob_retested"] = True
            else:
                if c > setup["m1_ob_high"]:
                    setup = None
                    continue
                if h >= setup["m1_ob_low"]:
                    setup["m1_ob_retested"] = True

        # المرحلة C: انتظار شمعة التأكيد (كسر جسم الشمعة السابقة أو ابتلاعية) بعد لمس 1m OB
        if setup["m1_ob_retested"]:
            if setup["dir"] == "BUY" and c < setup["m1_ob_low"]:
                setup = None
                continue
            if setup["dir"] == "SELL" and c > setup["m1_ob_high"]:
                setup = None
                continue

            if is_confirmation_candle(opens[i - 1], closes[i - 1], o, c, setup["dir"]):
                if setup["dir"] == "BUY":
                    entry = c + spread_price
                    sl = setup["m1_ob_low"] - buffer_price
                    sl_dist = entry - sl
                else:
                    entry = c - spread_price
                    sl = setup["m1_ob_high"] + buffer_price
                    sl_dist = sl - entry

                # الشرط 5: في حالة أن الخسارة تتعدى 60 نقطة (6.0 بيب) لا نفعل الصفقة
                if sl_dist <= 0 or sl_dist > max_sl_price:
                    setup = None
                    continue

                tp = entry + (2.0 * sl_dist) if setup["dir"] == "BUY" else entry - (2.0 * sl_dist)
                be_trigger = entry + (1.0 * sl_dist) if setup["dir"] == "BUY" else entry - (1.0 * sl_dist)

                in_trade = True
                trade_data = {
                    "htf_tf": setup["htf_tf"],
                    "dir": setup["dir"],
                    "entry_time": t,
                    "entry": float(entry),
                    "sl": float(sl),
                    "tp": float(tp),
                    "be_trigger": float(be_trigger),
                    "be_locked": False,
                    "sl_points": round((sl_dist / pip_size) * 10.0, 1),
                }
                setup = None

    return trades


def summarize_trades(trades: list[dict], label: str) -> dict:
    total = len(trades)
    if total == 0:
        return {
            "config": label, "trades": 0, "wins": 0, "be": 0, "losses": 0,
            "win_rate": 0.0, "non_loss_rate": 0.0, "net_r": 0.0, "net_usd": 0.0,
            "profit_factor": 0.0, "max_dd_usd": 0.0, "avg_sl_pts": 0.0,
        }

    wins = sum(1 for t in trades if t["outcome"] == "WIN")
    be = sum(1 for t in trades if t["outcome"] == "BE")
    losses = sum(1 for t in trades if t["outcome"] == "LOSS")

    net_r = sum(t["r"] for t in trades)
    net_usd = net_r * RISK_USD
    gross_profit = wins * 2.0 * RISK_USD
    gross_loss = losses * 1.0 * RISK_USD
    pf = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in sorted(trades, key=lambda x: x["entry_time"]):
        equity += t["r"] * RISK_USD
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > max_dd:
            max_dd = dd

    avg_sl_pts = float(np.mean([t["sl_points"] for t in trades]))
    win_rate = (wins / total) * 100.0
    non_loss_rate = ((wins + be) / total) * 100.0

    return {
        "config": label,
        "trades": total,
        "wins": wins,
        "be": be,
        "losses": losses,
        "win_rate": round(win_rate, 2),
        "non_loss_rate": round(non_loss_rate, 2),
        "net_r": round(net_r, 2),
        "net_usd": round(net_usd, 1),
        "profit_factor": round(pf, 2) if pf != float("inf") else 99.0,
        "max_dd_usd": round(max_dd, 1),
        "avg_sl_pts": round(avg_sl_pts, 1),
    }


def main():
    logger.info("=" * 105)
    logger.info("SMC MULTI-TIMEFRAME BACKTEST LAB (15m/5m/3m OB -> 1m IDM + 1m OB + Confirm | 1:1 BE | 1:2 TP)")
    logger.info("=" * 105)

    pair_data = {}
    for pair in PAIRS:
        df_1m = yf.download(pair, period="7d", interval="1m", progress=False, auto_adjust=False)
        if df_1m.empty or len(df_1m) < 300:
            df_1m = yf.download(pair, period="5d", interval="1m", progress=False, auto_adjust=False)
        if df_1m.empty or len(df_1m) < 300:
            logger.warning(f"تخطي {pair}: بيانات الدقيقة غير كافية")
            continue

        if isinstance(df_1m.columns, pd.MultiIndex):
            df_1m.columns = df_1m.columns.get_level_values(0)
        df_1m.columns = [c.lower() for c in df_1m.columns]
        df_1m = df_1m[["open", "high", "low", "close"]].dropna()
        if df_1m.index.tz is None:
            df_1m.index = df_1m.index.tz_localize("UTC")

        # بناء الفريمات الأكبر بدقة من بيانات الدقيقة (3m, 5m, 15m)
        agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
        df_3m = df_1m.resample("3min").agg(agg).dropna()
        df_5m = df_1m.resample("5min").agg(agg).dropna()
        df_15m = df_1m.resample("15min").agg(agg).dropna()

        obs_no_fvg = (
            detect_htf_order_blocks(df_15m, "15m", require_fvg=False)
            + detect_htf_order_blocks(df_5m, "5m", require_fvg=False)
            + detect_htf_order_blocks(df_3m, "3m", require_fvg=False)
        )
        obs_with_fvg = (
            detect_htf_order_blocks(df_15m, "15m", require_fvg=True)
            + detect_htf_order_blocks(df_5m, "5m", require_fvg=True)
            + detect_htf_order_blocks(df_3m, "3m", require_fvg=True)
        )
        obs_15m_only = detect_htf_order_blocks(df_15m, "15m", require_fvg=False)

        pair_data[pair] = {
            "df_1m": df_1m,
            "obs_no_fvg": obs_no_fvg,
            "obs_with_fvg": obs_with_fvg,
            "obs_15m_only": obs_15m_only,
        }
        logger.info(
            f"تم تجهيز {pair:<10} | 1m={len(df_1m)} شمعة | OBs(15/5/3m)={len(obs_no_fvg)} | OBs(FVG)={len(obs_with_fvg)}"
        )

    # اختبار 8 سيناريوهات مقارنة للإعداد الأصلي والتعديلات
    scenarios = [
        ("1. الأصلي (60pt=6pip | 1:1 BE | 0.5p)", "obs_no_fvg", 60.0, True, 0.5),
        ("2. الأصلي بدون سبريد (خام 0.0p)",     "obs_no_fvg", 60.0, True, 0.0),
        ("3. الأصلي + شرط FVG للأوردر بلوك",   "obs_with_fvg", 60.0, True, 0.5),
        ("4. فريم 15m فقط + 60pt + 1:1 BE",     "obs_15m_only", 60.0, True, 0.5),
        ("5. توسيع الوقف إلى 100pt (10 pip)",   "obs_no_fvg", 100.0, True, 0.5),
        ("6. توسيع الوقف إلى 150pt (15 pip)",   "obs_no_fvg", 150.0, True, 0.5),
        ("7. بدون تأمين 1:1 (هدف 1:2 مباشر)",   "obs_no_fvg", 60.0, False, 0.5),
        ("8. FVG + وقف 100pt + تأمين 1:1",      "obs_with_fvg", 100.0, True, 0.5),
    ]

    results = []
    all_raw_trades_base = []

    for label, ob_key, max_pts, use_be, spr in scenarios:
        scen_trades = []
        for pair, pdata in pair_data.items():
            pip_size = 0.01 if "JPY" in pair else 0.0001
            tr = simulate_pair_smc(
                df_1m=pdata["df_1m"],
                htf_obs=pdata[ob_key],
                pip_size=pip_size,
                max_sl_points=max_pts,
                use_be_at_1r=use_be,
                spread_pips=spr,
            )
            for item in tr:
                item["pair"] = pair
            scen_trades.extend(tr)

        if label.startswith("1."):
            all_raw_trades_base = scen_trades
        results.append(summarize_trades(scen_trades, label))

    print("\n" + "=" * 136)
    print("نتائج اختبار استراتيجية SMC (15m/5m/3m OB -> 1m IDM + 1m OB + تأكيد | 1:1 تأمين | 1:2 هدف)")
    print("=" * 136)
    print(
        f"{'السيناريو':<38} | {'صفقات':>5} | {'ربح':>4} | {'تأمين':>5} | {'خسارة':>5} | "
        f"{'فوز %':>6} | {'عدم خسارة':>9} | {'صافي R':>7} | {'صافي $':>8} | {'PF':>5} | {'تراجع $':>7} | {'متوسط SL':>8}"
    )
    print("-" * 136)
    for r in results:
        print(
            f"{r['config']:<38} | {r['trades']:>5} | {r['wins']:>4} | {r['be']:>5} | {r['losses']:>5} | "
            f"{r['win_rate']:>5.1f}% | {r['non_loss_rate']:>8.1f}% | {r['net_r']:>+6.1f}R | "
            f"{r['net_usd']:>+7.1f}$ | {r['profit_factor']:>5.2f} | {r['max_dd_usd']:>6.1f}$ | {r['avg_sl_pts']:>6.1f}pt"
        )
    print("=" * 136)

    if all_raw_trades_base:
        print("\n📊 تفصيل صفقات الإعداد الأصلي حسب فريم الأوردر بلوك:")
        for tf in ("15m", "5m", "3m"):
            sub = [t for t in all_raw_trades_base if t["htf_tf"] == tf]
            s = summarize_trades(sub, f"فريم {tf}")
            print(
                f"  • {tf:<4}: صفقات={s['trades']:>3} | ربح={s['wins']} | تأمين={s['be']} | خسارة={s['losses']} | "
                f"فوز={s['win_rate']:.1f}% | صافي={s['net_r']:+.1f}R ({s['net_usd']:+.1f}$)"
            )

    with open("backtest_trend_result.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "strategy": "SMC_HTF_OB_M1_IDM_Confirm",
                "pairs_tested": len(pair_data),
                "scenarios": results,
                "base_trades_sample": [
                    {**t, "entry_time": str(t["entry_time"]), "exit_time": str(t["exit_time"])}
                    for t in all_raw_trades_base[:100]
                ],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print("\n✅ تم حفظ التقرير الكامل في: backtest_trend_result.json")


if __name__ == "__main__":
    main()
