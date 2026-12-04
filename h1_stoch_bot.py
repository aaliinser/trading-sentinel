#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M5 RSI14 Sniper Bot - v1.9 (5m Expiry | Production Hardened Edition | Night Ban 22:00-10:00 + Reports @ 22:05)
يعمل داخل نفس الملف h1_stoch_bot.py باستراتيجية الـ 5 دقائق المعتمدة:
BB(20, 2.0) + Wilder RSI(14) <25/>75 + Wilder ADX(14) <25 | 28 زوجاً | انتهاء 5 دقائق (شمعة واحدة).
- ساعات العمل: من 10:00 صباحاً حتى 22:00 ليلاً (توقيت غزة/الخليل).
- الحظر الليلي: من 22:00 ليلاً حتى 10:00 صباحاً (لا إشارات جديدة، مع استمرار حسم الصفقات المفتوحة).
- التقارير (اليومي / الأسبوعي / الشهري): تُرسل بعد الساعة 22:05 ليلاً بتوقيت غزة/الخليل.
"""
import os
import re
import sys
import time
import json
import logging
import uuid
import shutil
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Optional
import requests
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

try:
    import yfinance as yf
except ImportError:
    print("pip install yfinance")
    sys.exit(1)

# ═══════════════════════════════════════════════
# 1. الإعدادات العامة (استراتيجية الـ 5 دقائق — انتهاء 5 دقائق + الحظر الليلي)
# ═══════════════════════════════════════════════
BOT_NAME = "M5_RSI14_Sniper_V1"
STATE_FILE = "state_m5_rsi14_v1.json"
LOG_LEVEL = logging.INFO

# جدول العمل والحظر الليلي وموعد التقارير (بتوقيت غزة/الخليل)
TRADING_START_HOUR = 10            # بداية العمل: 10:00 صباحاً
TRADING_END_HOUR = 22              # بداية الحظر الليلي: 22:00 (10:00 ليلاً)
REPORT_HOUR = 22                   # ساعة التقارير (اليومي/الأسبوعي/الشهري): 22
REPORT_MINUTE = 5                  # دقيقة التقارير: 05 -> الساعة 22:05 (10:05 ليلاً)
REPORT_OPEN_TRADE_DEFER_MINS = 45  # أقصى مهلة لانتظار حسم صفقة مفتوحة من نفس الفترة قبل إرسال التقرير

# جميع أزواج الفوركس الـ 28 (شامل أزواج الين JPY)
TRADING_SYMBOLS = [
    "EURUSD=X", "GBPUSD=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X", "USDCHF=X",
    "EURGBP=X", "EURCHF=X", "EURAUD=X", "EURCAD=X", "EURNZD=X",
    "GBPAUD=X", "GBPCHF=X", "GBPCAD=X", "GBPNZD=X",
    "AUDCAD=X", "AUDCHF=X", "AUDNZD=X",
    "CADCHF=X", "NZDCAD=X", "NZDCHF=X",
    "USDJPY=X", "EURJPY=X", "GBPJPY=X", "AUDJPY=X", "CADJPY=X", "CHFJPY=X", "NZDJPY=X",
]

CANDLE_INTERVAL = "5m"
CANDLE_PERIOD = "5d"
CANDLE_DURATION_MINUTES = 5
TRADE_DURATION_MINUTES = 5         # مدة الصفقة: 5 دقائق (شمعة واحدة)
FREEZE_DURATION_MINUTES = 0        # تجميد فقط طوال مدة الصفقة (5 دقائق)
MAX_SIGNAL_AGE_MINUTES = 3         # تجاهل الشموع القديمة التي أغلقت قبل أكثر من 3 دقائق (مناسب لانتهاء 5م)
MAX_FUTURE_EXIT_GAP_MINUTES = 2    # أقصى تسامح زمني في طابع شمعة الإغلاق (< 5 دقائق منعاً لحسم صفقة 5م بشمعة 10م)
EXIT_RESOLUTION_TIMEOUT_MINS = 30  # مهلة انتظار نشر شمعة الإغلاق من المصدر قبل إلغاء الصفقة
STALE_TRADE_DROP_HOURS = 48        # إسقاط أي صفقة يتيمة تعذر جلب بياناتها لأكثر من 48 ساعة
LEGACY_TRADE_DURATION_MINUTES = 10  # صفقات محفوظة قبل v1.8 بدون حقل duration_minutes كانت 10 دقائق
OHLC_FLOAT_REL_TOL = 1e-5          # تسامح تقريب float32 من Yahoo Finance قبل إسقاط الشمعة

BB_PERIOD = 20
BB_STD = 2.0
BB_DDOF = 1                        # 1 = انحراف معياري عينة (pandas الافتراضي، مطابق للباك-تست)
MIN_BARS = 100                     # أقل عدد شموع لاستقرار Wilder RSI/ADX
RSI_PERIOD = 14
RSI_OVERSOLD = 25.0
RSI_OVERBOUGHT = 75.0
ADX_PERIOD = 14
ADX_MAX = 25.0

RISK_PER_TRADE_USD = 10.0
PAYOUT_RATE = 0.85
DRIFT_WARN_PIPS = 3.0              # تنبيه الانجراف المناسب لفريم 5 دقائق

TG_MAX_LEN = 3800
HISTORY_CAP = 20000

MAX_DAILY_CATCHUP = 31
MAX_WEEKLY_CATCHUP = 8
MAX_MONTHLY_CATCHUP = 6
MAX_REPORTS_PER_RUN = 3

TG_TOKEN = os.getenv("TG_TOKEN", "").strip()
TG_CHAT = os.getenv("TG_CHAT", "").strip()

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
log = logging.getLogger(BOT_NAME)


class _SecretMaskFilter(logging.Filter):
    """يخفي توكن تيليجرام من كل سجلات logging (الرسائل والـ tracebacks) قبل وصولها لأي Handler."""
    _TOKEN_RE = re.compile(r"bot\d{6,}:[A-Za-z0-9_-]{20,}")

    def _mask(self, text: str) -> str:
        if TG_TOKEN:
            text = text.replace(TG_TOKEN, "***")
        return self._TOKEN_RE.sub("bot***", text)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = self._mask(record.getMessage())
            record.args = ()
            if record.exc_info:
                record.exc_text = self._mask(logging.Formatter().formatException(record.exc_info))
                record.exc_info = None
            elif record.exc_text:
                record.exc_text = self._mask(record.exc_text)
            if record.stack_info:
                record.stack_info = self._mask(record.stack_info)
        except Exception:
            pass
        return True


_secret_filter = _SecretMaskFilter()
log.addFilter(_secret_filter)
for _h in logging.getLogger().handlers:
    _h.addFilter(_secret_filter)


# ═══════════════════════════════════════════════
# 2. ثوابت وأدوات التوقيت والتنسيق الآمنة (Asia/Hebron)
# ═══════════════════════════════════════════════
try:
    HEBRON_TZ = ZoneInfo("Asia/Hebron")
except Exception:
    try:
        HEBRON_TZ = ZoneInfo("Asia/Gaza")
    except Exception:
        HEBRON_TZ = None
        log.warning(
            "tzdata missing: using approximate DST fallback (may be wrong by up to weeks). "
            "Run: pip install tzdata"
        )


def _is_palestine_summer(dt_utc: datetime) -> bool:
    def last_saturday(year: int, month: int) -> datetime:
        nxt = datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=timezone.utc)
        last_day = nxt - timedelta(days=1)
        return last_day - timedelta(days=(last_day.weekday() - 5) % 7)
    return last_saturday(dt_utc.year, 3) <= dt_utc < last_saturday(dt_utc.year, 10)


def to_gaza(dt_obj: datetime) -> datetime:
    if isinstance(dt_obj, pd.Timestamp):
        dt_obj = dt_obj.to_pydatetime()
    if dt_obj.tzinfo is None:
        dt_obj = dt_obj.replace(tzinfo=timezone.utc)
    if HEBRON_TZ is not None:
        return dt_obj.astimezone(HEBRON_TZ)
    off = 3 if _is_palestine_summer(dt_obj.astimezone(timezone.utc)) else 2
    return dt_obj.astimezone(timezone(timedelta(hours=off)))


def get_palestine_now_safe() -> datetime:
    return to_gaza(datetime.now(timezone.utc))


def _strip_tz(d: datetime) -> datetime:
    """تجريد المنطقة الزمنية للمقارنات التقويمية الآمنة."""
    if isinstance(d, pd.Timestamp):
        d = d.to_pydatetime()
    return d.replace(tzinfo=None) if d.tzinfo is not None else d


def _to_utc_dt(value) -> Optional[datetime]:
    try:
        if value is None or str(value).strip() == "":
            return None
        d = pd.to_datetime(str(value), errors='coerce', utc=True)
        if pd.isna(d):
            return None
        return d.to_pydatetime()
    except Exception:
        return None


def _clean_zero(val: float) -> float:
    """تجنب طباعة السالب صفر (-0.0) في التقارير والرسائل."""
    if not np.isfinite(val):
        return 0.0
    return 0.0 if abs(val) < 1e-9 else float(val)


def _safe_int(val, default: int = 0, min_val: int = 0) -> int:
    """تحويل آمن إلى عدد صحيح مع الحماية من bool و NaN و ±inf (OverflowError)."""
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
        if not np.isfinite(f):
            return default
        return max(min_val, int(f))
    except (TypeError, ValueError, OverflowError):
        return default


def _trade_duration_mins(trade: dict) -> int:
    """إرجاع مدة الصفقة المحفوظة (أو الافتراضية 5 دقائق) بأمان ضد القيم التالفة أو inf/NaN."""
    if "duration_minutes" not in trade:
        return LEGACY_TRADE_DURATION_MINUTES
    raw = trade.get("duration_minutes")
    d = _safe_int(raw, default=TRADE_DURATION_MINUTES, min_val=0)
    return d if d > 0 else TRADE_DURATION_MINUTES


def is_night_ban(local_dt: datetime) -> bool:
    """
    الحظر الليلي بتوقيت غزة/الخليل:
    - العمل مسموح من 10:00 صباحاً حتى 21:59 ليلاً (10 <= hour < 22).
    - الحظر الليلي يبدأ من 22:00 ليلاً حتى 09:59 صباحاً.
    """
    return not (TRADING_START_HOUR <= local_dt.hour < TRADING_END_HOUR)


def is_after_report_time(local_dt: datetime) -> bool:
    """التحقق من تجاوز موعد التقارير (22:05 ليلاً بتوقيت غزة/الخليل)."""
    return (local_dt.hour, local_dt.minute) >= (REPORT_HOUR, REPORT_MINUTE)


def format_pair(symbol: str) -> str:
    try:
        s = str(symbol).replace("=X", "").replace("/", "").strip().upper()
        if len(s) == 6:
            return f"{s[:3]}/{s[3:]}"
        return s
    except Exception:
        return str(symbol)


def format_price(price: float, symbol: str) -> str:
    decimals = 3 if "JPY" in str(symbol).upper() else 5
    return f"{float(price):.{decimals}f}"


def _mask_secret(text: str) -> str:
    if TG_TOKEN:
        return str(text).replace(TG_TOKEN, "***")
    return str(text)


def get_live_price(symbol: str) -> Optional[float]:
    try:
        df = yf.Ticker(symbol).history(
            period="1d", interval="1m", auto_adjust=False, actions=False
        )
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [str(c[0]) for c in df.columns]
        if 'Close' not in df.columns:
            return None
        close_s = (
            pd.to_numeric(df['Close'], errors='coerce')
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if close_s.empty:
            return None
        val = float(close_s.iloc[-1])
        if not np.isfinite(val) or val <= 0:
            return None
        return val
    except Exception:
        return None


def build_drift_text(live_px: Optional[float], signal_px: float, symbol: str, signal_type: str):
    if live_px is None:
        return "_غير متاح_", None
    try:
        pip_mult = 100.0 if "JPY" in str(symbol).upper() else 10000.0
        raw = (float(live_px) - float(signal_px)) * pip_mult
        drift = _clean_zero(raw if signal_type == "CALL" else -raw)
        txt = f"`{format_price(live_px, symbol)}` (انجراف: `{drift:+.1f}` نقطة)"
        if drift < -DRIFT_WARN_PIPS:
            txt += " ⚠️ _السعر ابتعد ضد الاتجاه — يُفضّل التجاهل_"
        elif drift > DRIFT_WARN_PIPS:
            txt += " ℹ️ _السعر تحرك لصالح الاتجاه مسبقاً_"
        return txt, round(drift, 1)
    except Exception:
        return "_غير متاح_", None


# ═══════════════════════════════════════════════
# 3. أدوات الاتصال بـ Telegram وإدارة الحالة الذرية
# ═══════════════════════════════════════════════

def _split_message(msg: str, limit: int = TG_MAX_LEN) -> list:
    if len(msg) <= limit:
        return [msg]
    parts = []
    cur = ""
    for line in msg.split("\n"):
        while len(line) > limit:
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(line[:limit])
            line = line[limit:]
        if len(cur) + len(line) + 1 > limit:
            if cur:
                parts.append(cur)
            cur = line
        else:
            cur = cur + "\n" + line if cur else line
    if cur:
        parts.append(cur)
    return parts


def _send_one(msg: str) -> bool:
    url = f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage"
    payload = {"chat_id": TG_CHAT, "text": msg, "parse_mode": "Markdown"}

    for attempt in range(3):
        is_last = (attempt == 2)
        try:
            resp = requests.post(url, json=payload, timeout=15)
            if resp.status_code == 200:
                return True
            elif resp.status_code == 429:
                try:
                    wait = int(resp.json().get('parameters', {}).get('retry_after', 5))
                except Exception:
                    wait = 5
                if not is_last:
                    time.sleep(max(1, min(wait, 30)))
            elif resp.status_code == 400:
                log.warning("TG Markdown parse error, retrying as plain text...")
                plain_text = msg.replace("*", "").replace("`", "").replace("_", "")
                plain = {"chat_id": TG_CHAT, "text": plain_text}
                resp_plain = requests.post(url, json=plain, timeout=15)
                if resp_plain.status_code == 200:
                    return True
                log.error(f"TG Plain Retry Failed: {resp_plain.status_code} | {_mask_secret(resp_plain.text)}")
                break
            elif resp.status_code >= 500:
                log.warning(f"TG Server Error {resp.status_code} (Attempt {attempt + 1}).")
                if not is_last:
                    time.sleep(2)
            else:
                log.error(f"TG API Error: {resp.status_code} | {_mask_secret(resp.text)}")
                break
        except Exception as e:
            log.error(f"TG Send Failed (Attempt {attempt + 1}): {_mask_secret(e)}")
            if not is_last:
                time.sleep(2)
    return False


def send_telegram(msg: str) -> bool:
    if not TG_TOKEN or not TG_CHAT:
        log.warning("Telegram credentials missing.")
        return False
    ok = True
    for chunk in _split_message(msg):
        if not _send_one(chunk):
            ok = False
    return ok


class StateManager:
    def __init__(self, filepath: str):
        self.filepath = Path(filepath)
        self.defaults = {
            "frozen_pairs": {},
            "open_trades": [],
            "trade_history": [],
            "daily_counter_date": "",
            "daily_signal_count": 0,
            "last_daily_report": "",
            "last_weekly_report": "",
            "last_monthly_report": ""
        }
        self.data = json.loads(json.dumps(self.defaults))
        self.load()

    def load(self):
        if self.filepath.exists():
            try:
                with open(self.filepath, 'r', encoding='utf-8') as f:
                    loaded_data = json.load(f)
                if not isinstance(loaded_data, dict):
                    raise ValueError("state file root is not a JSON object")
                for key, default_val in self.defaults.items():
                    if key not in loaded_data:
                        continue
                    val = loaded_data[key]
                    if isinstance(default_val, int) and not isinstance(default_val, bool):
                        self.data[key] = _safe_int(val, default=default_val, min_val=0)
                    elif isinstance(default_val, list) and isinstance(val, list):
                        self.data[key] = [item for item in val if isinstance(item, dict)]
                    elif isinstance(val, type(default_val)):
                        self.data[key] = val
                self.cleanup_expired_freezes()
                log.info(f"State loaded successfully from {self.filepath}")
            except Exception as e:
                log.error(f"Failed to load state: {e}. Backing up the file and starting with safe defaults.")
                self._backup_corrupt()
                self.save()
        else:
            log.info("State file does not exist yet. Creating initial state file.")
            self.save()

    def _backup_corrupt(self):
        try:
            bak = self.filepath.with_name(
                f"{self.filepath.name}.corrupt-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
            )
            shutil.copy2(str(self.filepath), str(bak))
            log.error(f"Corrupt state file preserved at {bak}")
        except Exception as e:
            log.error(f"Could not back up corrupt state: {e}")

    def save(self) -> bool:
        tmp = self.filepath.with_suffix('.tmp')
        try:
            self.filepath.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, indent=2, default=str, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(str(tmp), str(self.filepath))
            return True
        except Exception as e:
            log.critical(f"STATE SAVE CRITICAL FAILURE: {e}")
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
            return False

    def cleanup_expired_freezes(self):
        try:
            expired = [s for s in list(self.data["frozen_pairs"].keys()) if not self.is_frozen(s)]
            if expired:
                for s in expired:
                    self.data["frozen_pairs"].pop(s, None)
                self.save()
        except Exception as e:
            log.error(f"Error cleaning freezes: {e}")

    def log_summary(self):
        try:
            frozen_active = [s for s in self.data["frozen_pairs"] if self.is_frozen(s)]
            log.info(
                f"STATE SUMMARY | open={len(self.data['open_trades'])} | "
                f"frozen={len(frozen_active)} | history={len(self.data['trade_history'])} | "
                f"daily={self.data.get('last_daily_report')} | "
                f"weekly={self.data.get('last_weekly_report')} | "
                f"monthly={self.data.get('last_monthly_report')}"
            )
        except Exception as e:
            log.error(f"State summary failed: {e}")

    def peek_next_signal_number(self) -> int:
        today_str = get_palestine_now_safe().strftime("%Y-%m-%d")
        if self.data.get("daily_counter_date") != today_str:
            return 1
        current_count = _safe_int(self.data.get("daily_signal_count", 0), default=0, min_val=0)
        return current_count + 1

    def is_frozen(self, symbol: str) -> bool:
        if symbol not in self.data["frozen_pairs"]:
            return False
        freeze_until = _to_utc_dt(self.data["frozen_pairs"][symbol])
        if freeze_until is None:
            return False
        return datetime.now(timezone.utc) < freeze_until

    def has_open_trade(self, symbol: str) -> bool:
        return any(t.get("symbol") == symbol for t in self.data.get("open_trades", []))

    def was_candle_signaled(self, symbol: str, candle_time: datetime) -> bool:
        """مقارنة زمنية دقيقة (UTC) لمنع تكرار نفس الشمعة مهما اختلف تنسيق النص المحفوظ."""
        target_dt = _to_utc_dt(candle_time)
        if target_dt is None:
            return False
        for t in self.data.get("open_trades", []):
            if t.get("symbol") != symbol:
                continue
            t_dt = _to_utc_dt(t.get("entry_time"))
            if t_dt is not None and abs((t_dt - target_dt).total_seconds()) < 1.0:
                return True
        for t in self.data.get("trade_history", [])[-200:]:
            if t.get("symbol") != symbol:
                continue
            t_dt = _to_utc_dt(t.get("entry_time"))
            if t_dt is not None and abs((t_dt - target_dt).total_seconds()) < 1.0:
                return True
        return False

    def is_archived_id(self, tid: str) -> bool:
        return any(t.get("id") == tid for t in self.data.get("trade_history", [])[-500:])

    def freeze_pair(self, symbol: str, base_time: datetime, duration_minutes: int = FREEZE_DURATION_MINUTES):
        if isinstance(base_time, pd.Timestamp):
            base_time = base_time.to_pydatetime()
        if base_time.tzinfo is None:
            base_time = base_time.replace(tzinfo=timezone.utc)
        release_time = base_time + timedelta(
            minutes=CANDLE_DURATION_MINUTES + TRADE_DURATION_MINUTES + duration_minutes
        )
        now_utc = datetime.now(timezone.utc)
        if release_time <= now_utc:
            release_time = now_utc + timedelta(minutes=TRADE_DURATION_MINUTES)
        self.data["frozen_pairs"][symbol] = release_time.isoformat()

    def record_sent_signal(self, symbol: str, base_time: datetime, trade: dict, sig_num: int) -> bool:
        """حفظ ذري واحد بعد نجاح إرسال الإشارة (العداد + التجميد + الصفقة المفتوحة)."""
        today_str = get_palestine_now_safe().strftime("%Y-%m-%d")
        self.data["daily_counter_date"] = today_str
        self.data["daily_signal_count"] = max(1, int(sig_num))
        self.freeze_pair(symbol, base_time=base_time)
        self.data["open_trades"].append(trade)
        return self.save()

    def complete_trade_atomic(self, tid: str, result: dict) -> bool:
        """إزالة الصفقة من open_trades وأرشفتها في trade_history بحفظ ذري واحد."""
        self.data["open_trades"] = [t for t in self.data["open_trades"] if t.get("id") != tid]
        if not self.is_archived_id(tid):
            self.data["trade_history"].append(result)
            if len(self.data["trade_history"]) > HISTORY_CAP:
                self.data["trade_history"] = self.data["trade_history"][-HISTORY_CAP:]
        return self.save()

    def remove_open_trade(self, tid: str) -> bool:
        self.data["open_trades"] = [t for t in self.data["open_trades"] if t.get('id') != tid]
        return self.save()


# ═══════════════════════════════════════════════
# 4. محرك البيانات والاستراتيجية (M5 RSI14_25 | 5m)
# ═══════════════════════════════════════════════

def compute_indicators(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    حساب مؤشرات BB(20, 2.0) و Wilder RSI(14) و Wilder ADX(14) بدقة مطابقة
    تماماً لمعادلات الباك-تست بدون تلويث فترة الإحماء وبدون قسمة على صفر.
    """
    if df is None or len(df) < MIN_BARS:
        return None

    df = df.copy()
    c = df['Close']
    h = df['High']
    l = df['Low']

    # 1. Bollinger Bands (20, 2.0)
    sma20 = c.rolling(window=BB_PERIOD, min_periods=BB_PERIOD).mean()
    std20 = c.rolling(window=BB_PERIOD, min_periods=BB_PERIOD).std(ddof=BB_DDOF)
    df['BB_UPPER'] = sma20 + (BB_STD * std20)
    df['BB_LOWER'] = sma20 - (BB_STD * std20)

    # 2. Wilder RSI (14) مع حماية القسمة على صفر دون المساس بـ NaN فترة الإحماء
    delta = c.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / RSI_PERIOD, min_periods=RSI_PERIOD, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / RSI_PERIOD, min_periods=RSI_PERIOD, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, np.where(avg_gain > 0.0, 100.0, 50.0))
    df['RSI14'] = rsi

    # 3. Wilder ADX (14) — يحافظ على NaN في فترة الإحماء ويعالج atr==0 فقط
    tr = pd.concat([
        h - l,
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / ADX_PERIOD, min_periods=ADX_PERIOD, adjust=False).mean()

    up_move = h - h.shift(1)
    down_move = l.shift(1) - l
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr_safe = atr.replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1.0 / ADX_PERIOD, min_periods=ADX_PERIOD, adjust=False
    ).mean() / atr_safe
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1.0 / ADX_PERIOD, min_periods=ADX_PERIOD, adjust=False
    ).mean() / atr_safe

    plus_di = plus_di.where(atr != 0.0, 0.0)
    minus_di = minus_di.where(atr != 0.0, 0.0)

    di_sum = plus_di + minus_di
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum.replace(0.0, np.nan)
    dx = dx.where(di_sum != 0.0, 0.0)
    df['ADX14'] = dx.ewm(alpha=1.0 / ADX_PERIOD, min_periods=ADX_PERIOD, adjust=False).mean()

    df.dropna(subset=['Open', 'High', 'Low', 'Close', 'BB_UPPER', 'BB_LOWER', 'RSI14', 'ADX14'], inplace=True)
    return df


def get_raw_candles(symbol: str, interval: str = CANDLE_INTERVAL, period: str = CANDLE_PERIOD) -> Optional[pd.DataFrame]:
    """
    جلب شموع OHLC المغلقة والموجبة فقط، مع رفض الشموع الفاسدة فعلياً
    وتصحيح فروق تقريب float32 الطفيفة (<= 1e-5 نسبياً) دون إسقاط شمعة صالحة.
    """
    df = None
    for attempt in range(3):
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval, auto_adjust=False, actions=False)
            if df is not None and not df.empty:
                break
        except Exception:
            pass
        if attempt < 2:
            time.sleep(2)

    if df is None or df.empty:
        return None

    try:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [str(c[0]) for c in df.columns]
        required_cols = ['Open', 'High', 'Low', 'Close']
        if not all(col in df.columns for col in required_cols):
            return None

        df = df[required_cols].copy()
        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df.index = pd.to_datetime(df.index, utc=True)
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df[~df.index.duplicated(keep='last')].sort_index().dropna()

        body_max = df[['Open', 'Close']].max(axis=1)
        body_min = df[['Open', 'Close']].min(axis=1)
        tol = body_max * OHLC_FLOAT_REL_TOL

        df = df[
            (df['Open'] > 0) & (df['High'] > 0) & (df['Low'] > 0) & (df['Close'] > 0)
            & (df['High'] >= df['Low'])
            & (df['High'] + tol >= body_max)
            & (df['Low'] - tol <= body_min)
        ].copy()

        if df.empty:
            return None

        # ضمان اتساق High/Low الرياضي بعد قبول فروق تقريب float32 الطفيفة
        df['High'] = np.maximum(df['High'], df[['Open', 'Close']].max(axis=1))
        df['Low'] = np.minimum(df['Low'], df[['Open', 'Close']].min(axis=1))

        # استبعاد الشمعة الحالية غير المغلقة على فريم 5 دقائق
        now_utc = pd.Timestamp.now(tz="UTC")
        while not df.empty and (df.index[-1] + pd.Timedelta(minutes=CANDLE_DURATION_MINUTES)) > now_utc:
            df = df.iloc[:-1]

        return df if not df.empty else None
    except Exception as e:
        log.error(f"Raw Data Processing Error [{symbol}]: {e}")
        return None


def get_data(symbol: str, interval: str = CANDLE_INTERVAL, period: str = CANDLE_PERIOD) -> Optional[pd.DataFrame]:
    raw = get_raw_candles(symbol, interval=interval, period=period)
    if raw is None:
        return None
    try:
        return compute_indicators(raw)
    except Exception as e:
        log.error(f"Indicator Processing Error [{symbol}]: {e}")
        return None


def analyze_market_smart(symbol: str) -> Optional[dict]:
    df = get_data(symbol)
    if df is None or len(df) < 2:
        return None

    curr = df.iloc[-1]
    candle_time = df.index[-1].to_pydatetime()

    # التحقق من حداثة الشمعة (أغلقت خلال آخر MAX_SIGNAL_AGE_MINUTES دقائق ولم تتجاوز الوقت الحالي)
    now_utc = datetime.now(timezone.utc)
    candle_close_time = candle_time + timedelta(minutes=CANDLE_DURATION_MINUTES)
    age = now_utc - candle_close_time
    if age < timedelta(0) or age > timedelta(minutes=MAX_SIGNAL_AGE_MINUTES):
        return None

    # التحقق من أن وقت إغلاق الشمعة نفسه داخل ساعات العمل (10:00 - 21:59 غزة)
    if is_night_ban(to_gaza(candle_close_time)):
        return None

    open_p = float(curr['Open'])
    close_p = float(curr['Close'])
    bb_u = float(curr['BB_UPPER'])
    bb_l = float(curr['BB_LOWER'])
    rsi14 = float(curr['RSI14'])
    adx14 = float(curr['ADX14'])

    if not all(np.isfinite([open_p, close_p, bb_u, bb_l, rsi14, adx14])):
        return None

    if adx14 >= ADX_MAX:
        return None

    signal_type = None
    if close_p < open_p and close_p < bb_l and rsi14 < RSI_OVERSOLD:
        signal_type = "CALL"
    elif close_p > open_p and close_p > bb_u and rsi14 > RSI_OVERBOUGHT:
        signal_type = "PUT"

    if signal_type is None:
        return None

    return {
        "symbol": symbol,
        "type": signal_type,
        "price": close_p,
        "time": candle_time,
        "rsi14": rsi14,
        "adx14": adx14,
        "bb_upper": bb_u,
        "bb_lower": bb_l,
    }


# ═══════════════════════════════════════════════
# 5. نظام الحسم التلقائي الذري (انتهاء 5 دقائق = شمعة واحدة 5m)
# ═══════════════════════════════════════════════

def resolve_pending_trades(sm: StateManager):
    open_snapshot = list(sm.data.get("open_trades", []))
    if not open_snapshot:
        log.info("No open trades pending resolution.")
        return

    now_utc = datetime.now(timezone.utc)
    log.info(f"Checking {len(open_snapshot)} open trade(s) for resolution...")

    for trade in open_snapshot:
        try:
            trade_id = trade.get('id') or str(uuid.uuid4())[:8]
            trade['id'] = trade_id

            # منع التكرار إذا كانت الصفقة مؤرشفة مسبقاً بسبب انقطاع سابق
            if sm.is_archived_id(trade_id):
                log.warning(f"Trade {trade_id} already archived. Removing duplicate from open_trades.")
                sm.remove_open_trade(trade_id)
                continue

            # التحقق الصارم من سلامة بيانات السجل (إسقاط السجل التالف فوراً حتى لا يعلق للأبد)
            entry_dt_raw = _to_utc_dt(trade.get('entry_time'))
            sym = trade.get('symbol')
            dr = trade.get('direction') or trade.get('type')
            try:
                entry_px = float(trade.get('entry_price'))
            except (TypeError, ValueError):
                entry_px = float('nan')

            if (
                entry_dt_raw is None
                or not sym
                or dr not in ('CALL', 'PUT')
                or not np.isfinite(entry_px)
                or entry_px <= 0
            ):
                log.error(f"Trade {trade_id} has corrupted fields ({sym}, {dr}, {entry_px}). Dropping record.")
                sm.remove_open_trade(trade_id)
                continue

            trade_dur = _trade_duration_mins(trade)
            actual_entry_close_time = entry_dt_raw + timedelta(minutes=CANDLE_DURATION_MINUTES)
            expected_exit_close_time = actual_entry_close_time + timedelta(minutes=trade_dur)
            check_ready_time = expected_exit_close_time + timedelta(seconds=30)

            if now_utc < check_ready_time:
                mins_left = max(1, int((check_ready_time - now_utc).total_seconds() // 60))
                log.info(f"Trade {sym} ({trade_id}) still active. ~{mins_left}m remaining.")
                continue

            log.info(
                f"Resolving {sym} ({trade_id}) | Duration: {trade_dur}m | Target Exit Close: "
                f"{expected_exit_close_time.strftime('%Y-%m-%d %H:%M')} UTC"
            )

            df_exit_full = get_raw_candles(sym)
            if df_exit_full is None or df_exit_full.empty:
                if now_utc > expected_exit_close_time + timedelta(hours=STALE_TRADE_DROP_HOURS):
                    log.error(f"Dropping orphaned trade {sym} ({trade_id}): no data for >{STALE_TRADE_DROP_HOURS}h.")
                    sm.remove_open_trade(trade_id)
                else:
                    log.warning(f"No market data returned for {sym}. Keeping trade open for next cycle.")
                continue

            target_candle_start = expected_exit_close_time - timedelta(minutes=CANDLE_DURATION_MINUTES)

            mask = (
                (df_exit_full.index >= target_candle_start - timedelta(minutes=1)) &
                (df_exit_full.index <= target_candle_start + timedelta(minutes=1))
            )
            matching_candles = df_exit_full[mask]

            if not matching_candles.empty:
                exit_px = float(matching_candles.iloc[0]['Close'])
            else:
                # تسامح طفيف (<= 2 دقيقة) لتذبذب الطابع الزمني فقط — لا يُقبل أبداً حسم صفقة 5م بشمعة 10م (+5م)
                near_future = df_exit_full[
                    (df_exit_full.index >= target_candle_start) &
                    (df_exit_full.index <= target_candle_start + timedelta(minutes=MAX_FUTURE_EXIT_GAP_MINUTES))
                ]
                if not near_future.empty:
                    exit_px = float(near_future.iloc[0]['Close'])
                    log.info(f"Used timestamp-tolerant exit candle >= {target_candle_start} for {sym}.")
                else:
                    if now_utc < expected_exit_close_time + timedelta(minutes=EXIT_RESOLUTION_TIMEOUT_MINS):
                        log.warning(
                            f"Exit candle ({target_candle_start.strftime('%H:%M')} UTC) not published yet for {sym}. "
                            f"Waiting for next pulse..."
                        )
                        continue
                    # بعد انتهاء المهلة: الصفقة تُلغى (تعادل/لاغي) بدل حسمها بسعر شمعة لاحقة خاطئة
                    exit_px = None
                    log.warning(f"Timeout on {sym} ({trade_id}): no exact exit candle available. Marking as void.")

            pip_mult = 100.0 if "JPY" in str(sym).upper() else 10000.0
            void_no_exit = exit_px is None
            diff = 0.0 if void_no_exit else exit_px - entry_px
            pips_abs = abs(diff) * pip_mult

            if void_no_exit:
                emoji, is_win, status_text = "⚪ تعادل/لاغي", None, "_(لاغية: تعذر الحصول على شمعة الإغلاق)_"
                pips_display_str = "0.0"
            elif pips_abs < 0.1:
                emoji, is_win, status_text = "⚪ تعادل/لاغي", None, "_(Market Flat)_"
                pips_display_str = "0.0"
            else:
                is_win = (diff > 0) if dr == 'CALL' else (diff < 0)
                emoji = "✅ صفقة رابحة" if is_win else "❌ صفقة خاسرة"
                status_text = ""
                display_pips = _clean_zero(pips_abs if is_win else -pips_abs)
                pips_display_str = f"{display_pips:+.1f}"

            entry_gaza_str = to_gaza(actual_entry_close_time).strftime('%H:%M')
            exit_gaza_str = to_gaza(expected_exit_close_time).strftime('%H:%M')

            result_msg = (
                f"{emoji} *| نتيجة استراتيجية الـ 5 دقائق:* `{format_pair(sym)}`\n\n"
                f"📈 *الاتجاه:* `{dr}`\n"
                f"⏰ *وقت الدخول:* `{actual_entry_close_time.strftime('%H:%M')} UTC` (`{entry_gaza_str}` غزة)\n"
                f"🏁 *وقت الإغلاق ({trade_dur}م):* `{expected_exit_close_time.strftime('%H:%M')} UTC` (`{exit_gaza_str}` غزة)\n"
                f"💰 *سعر الدخول:* `{format_price(entry_px, sym)}`\n"
                f"💸 *سعر الإغلاق:* `{'غير متاح' if exit_px is None else format_price(exit_px, sym)}`\n"
                f"📊 *الفارق:* `{pips_display_str} نقطة (Pips)` {status_text}"
            )

            sent = send_telegram(result_msg)
            if not sent:
                log.error(f"Telegram failed to send resolution for {sym} ({trade_id}). Will retry next cycle.")
                continue

            saved_ok = sm.complete_trade_atomic(trade_id, {
                "id": trade_id,
                "symbol": sym,
                "type": dr,
                "duration_minutes": trade_dur,
                "entry_price": entry_px,
                "exit_price": exit_px,
                "entry_time": trade['entry_time'],
                "exit_time": expected_exit_close_time.isoformat(),
                "win": is_win,
                "pips": round(float(pips_abs), 2)
            })
            if not saved_ok:
                log.error(f"State save failed after archiving trade {sym} ({trade_id}).")
            log.info(f"Trade {sym} ({trade_id}) resolved & archived atomically: win={is_win}, pips={pips_display_str}")

        except Exception as e:
            log.error(f"Critical Error resolving trade {trade.get('id')}: {e}", exc_info=True)


# ═══════════════════════════════════════════════
# 6. نظام التقارير والتحليل الشامل (بعد 22:05 ليلاً)
# ═══════════════════════════════════════════════

AR_MONTHS = {
    "01": "يناير", "02": "فبراير", "03": "مارس", "04": "أبريل",
    "05": "مايو", "06": "يونيو", "07": "يوليو", "08": "أغسطس",
    "09": "سبتمبر", "10": "أكتوبر", "11": "نوفمبر", "12": "ديسمبر"
}
AR_DAYS = {
    0: 'الاثنين', 1: 'الثلاثاء', 2: 'الأربعاء', 3: 'الخميس',
    4: 'الجمعة', 5: 'السبت', 6: 'الأحد'
}


def _actual_entry_utc_dt(t: dict) -> Optional[datetime]:
    """
    حساب وقت الدخول الفعلي للصفقة (إغلاق شمعة الإشارة = entry_time + 5 دقائق)
    لضمان نسب إشارات الساعة 10:00 (شمعة 09:55) إلى الساعة 10:00 وليس 09:00.
    """
    d = _to_utc_dt(t.get('entry_time'))
    if d is not None:
        return d + timedelta(minutes=CANDLE_DURATION_MINUTES)
    return _to_utc_dt(t.get('exit_time'))


def _trade_gaza_date(t: dict) -> str:
    d = _actual_entry_utc_dt(t)
    return to_gaza(d).strftime("%Y-%m-%d") if d else ""


def _trade_gaza_dt(t: dict) -> Optional[datetime]:
    d = _actual_entry_utc_dt(t)
    return to_gaza(d) if d else None


def _signed_pips(t: dict) -> float:
    try:
        p = float(t.get('pips', 0.0) or 0.0)
        if not np.isfinite(p):
            return 0.0
        p = abs(p)
    except (TypeError, ValueError):
        return 0.0
    w = t.get('win')
    return p if w is True else (-p if w is False else 0.0)


def _stats(trades: list) -> dict:
    total = len(trades)
    wins = sum(1 for t in trades if t.get('win') is True)
    losses = sum(1 for t in trades if t.get('win') is False)
    voids = total - wins - losses
    valid = wins + losses
    wr = (wins / valid * 100.0) if valid else 0.0
    net = _clean_zero(sum(_signed_pips(t) for t in trades))
    return {"total": total, "wins": wins, "losses": losses,
            "voids": voids, "valid": valid, "wr": wr, "net": net}


def _wr_emoji(wr: float, valid: int = 1) -> str:
    if valid <= 0:
        return "⚪ لا توجد صفقات محسومة"
    return "🟢 ممتاز" if wr >= 60 else ("🟡 جيد" if wr >= 54 else "🔴 يحتاج مراجعة")


def _pair_analysis(trades: list) -> dict:
    pm = {}
    for t in trades:
        sym = str(t.get('symbol', 'UNKNOWN'))
        d = pm.setdefault(sym, {"trades": 0, "wins": 0, "losses": 0, "net": 0.0})
        d["trades"] += 1
        w = t.get('win')
        if w is True:
            d["wins"] += 1
        elif w is False:
            d["losses"] += 1
        d["net"] += _signed_pips(t)
    for d in pm.values():
        v = d["wins"] + d["losses"]
        d["wr"] = (d["wins"] / v * 100.0) if v else 0.0
        d["net"] = _clean_zero(d["net"])
    return pm


def _hour_analysis(trades: list) -> dict:
    hm = {}
    for t in trades:
        gdt = _trade_gaza_dt(t)
        if gdt is None:
            continue
        h = gdt.hour
        d = hm.setdefault(h, {"trades": 0, "wins": 0, "losses": 0, "net": 0.0})
        d["trades"] += 1
        w = t.get('win')
        if w is True:
            d["wins"] += 1
        elif w is False:
            d["losses"] += 1
        d["net"] += _signed_pips(t)
    for d in hm.values():
        v = d["wins"] + d["losses"]
        d["wr"] = (d["wins"] / v * 100.0) if v else 0.0
        d["net"] = _clean_zero(d["net"])
    return hm


def _first_trade_per_day(trades: list) -> list:
    by_day = {}
    for t in trades:
        d = _actual_entry_utc_dt(t)
        if d is None:
            continue
        key = to_gaza(d).strftime("%Y-%m-%d")
        if key not in by_day or d < by_day[key][0]:
            by_day[key] = (d, t)
    return [(k, by_day[k][1]) for k in sorted(by_day.keys())]


def _streaks(seq: list) -> tuple:
    mw = ml = cw = cl = 0
    for w in seq:
        if w is True:
            cw += 1
            cl = 0
        elif w is False:
            cl += 1
            cw = 0
        else:
            cw = cl = 0
        mw = max(mw, cw)
        ml = max(ml, cl)
    return mw, ml


def build_first_trade_section(trades: list, show_details: bool = False) -> str:
    picks = _first_trade_per_day(trades)
    if not picks:
        return ("*🎯 استراتيجية الصفقة الأولى يومياً:*\n"
                "ℹ️ _لا توجد صفقات كافية لحساب هذه الاستراتيجية في هذه الفترة._\n\n")

    fl = [t for _, t in picks]
    s = _stats(fl)
    mw, ml = _streaks([t.get('win') for t in fl])
    capital = _clean_zero(s["wins"] * RISK_PER_TRADE_USD * PAYOUT_RATE - s["losses"] * RISK_PER_TRADE_USD)

    lines = [
        "*🎯 استراتيجية الصفقة الأولى يومياً:*",
        "ℹ️ _محاكاة: صفقة واحدة كل يوم — أول إشارة ثم إغلاق المنصة._",
        f"• *عدد الأيام المتداولة:* `{s['total']}` يوم",
        f"• *النتيجة:* ✅ `{s['wins']}` رابحة | ❌ `{s['losses']}` خاسرة | ⚪ `{s['voids']}` تعادل",
        f"• *نسبة النجاح:* {_wr_emoji(s['wr'], s['valid'])} `{s['wr']:.1f}%`",
        f"• *صافي النقاط:* `{s['net']:+.1f} Pips`",
        f"• *أطول سلسلة ربح:* `{mw}` | *أطول سلسلة خسارة:* `{ml}`",
        f"• *محاكاة رأس المال:* مخاطرة `{RISK_PER_TRADE_USD:.0f}$` وعائد `{PAYOUT_RATE*100:.0f}%` → `{capital:+.2f}$`"
    ]

    if show_details:
        lines.append("")
        lines.append("*📅 سجل الأيام:*")
        for day, t in picks:
            w = t.get('win')
            mark = "✅" if w is True else ("❌" if w is False else "⚪")
            gdt = _trade_gaza_dt(t)
            hs = gdt.strftime("%H:%M") if gdt is not None else "--:--"
            sp = _clean_zero(_signed_pips(t))
            lines.append(
                f"• `{day}` {hs} | `{format_pair(t.get('symbol', 'UNKNOWN'))}` | "
                f"{t.get('type', '?')} | {mark} `{sp:+.1f}`"
            )

    return "\n".join(lines) + "\n\n"


def build_report_message(trades_list: list, report_type: str, period_name: str,
                         include_first: bool = True, show_details: bool = False) -> str:
    header = (f"*📊 التقرير {report_type} — بوت استراتيجية الـ 5 دقائق* (`RSI14_25` | `5m`)\n"
              f"🗓 *الفترة:* `{period_name}`\n"
              f"🕒 *ساعات التداول:* `10:00 ص – 10:00 م` (توقيت غزة)\n\n")

    if not trades_list:
        return (header
                + "📈 *إجمالي الصفقات:* `0`\n"
                + "ℹ️ _لم تُسجل أي صفقات مكتملة خلال هذه الفترة._\n\n"
                + (build_first_trade_section([], show_details) if include_first else "")
                + "_البوت يعمل بكفاءة ويراقب الفرص وفق الفلاتر الصارمة!_")

    s = _stats(trades_list)
    body = (
        f"📈 *إجمالي الصفقات:* `{s['total']}` (✅ رابحة: `{s['wins']}` | ❌ خاسرة: `{s['losses']}` | ⚪ تعادل: `{s['voids']}`)\n"
        f"🏆 *نسبة الفوز (Win Rate):* {_wr_emoji(s['wr'], s['valid'])} `{s['wr']:.1f}%`\n"
        f"💰 *صافي النقاط (Net Pips):* `{s['net']:+.1f} Pips`\n\n"
    )

    pm = _pair_analysis(trades_list)
    best_txt = worst_txt = "غير متاح"
    if pm:
        sp = sorted(pm.items(), key=lambda kv: (kv[1]["net"], kv[1]["wr"]), reverse=True)
        bs, bi = sp[0]
        best_txt = (f"🥇 `{format_pair(bs)}` ({bi['net']:+.1f} Pips | "
                    f"فوز: {bi['wr']:.0f}% | {bi['trades']} صفقات)")
        if len(sp) > 1:
            ws, wi = sp[-1]
            worst_txt = (f"⚠️ `{format_pair(ws)}` ({wi['net']:+.1f} Pips | "
                         f"فوز: {wi['wr']:.0f}% | {wi['trades']} صفقات)")
        else:
            worst_txt = "لا يوجد (تم التداول على زوج واحد فقط)"

    body += "*🔍 تحليل أداء الأزواج:*\n"
    body += f"• *أفضل زوج:* {best_txt}\n"
    body += f"• *أسوأ زوج:* {worst_txt}\n\n"

    hm = _hour_analysis(trades_list)
    bh_txt = wh_txt = "غير متاح"
    if hm:
        sh = sorted(hm.items(), key=lambda kv: (kv[1]["wr"], kv[1]["net"]), reverse=True)
        bh, bd = sh[0]
        bh_txt = (f"`{bh:02d}:00 - {(bh+1)%24:02d}:00` (فوز: {bd['wr']:.0f}% | "
                  f"{bd['net']:+.1f} Pips | {bd['trades']} صفقات)")
        if len(sh) > 1:
            wh, wd = sh[-1]
            wh_txt = (f"`{wh:02d}:00 - {(wh+1)%24:02d}:00` (فوز: {wd['wr']:.0f}% | "
                      f"{wd['net']:+.1f} Pips | {wd['trades']} صفقات)")
        else:
            wh_txt = "لا يوجد (ساعة تداول واحدة فقط)"

    body += "*🕒 تحليل أفضل وقت تداول (توقيت غزة):*\n"
    body += f"• *أفضل ساعة:* {bh_txt}\n"
    body += f"• *أسوأ ساعة:* {wh_txt}\n\n"

    if include_first:
        body += build_first_trade_section(trades_list, show_details)

    body += f"_انتهت جلسة التقرير {report_type}. استمر في الانضباط!_"
    return header + body


def _has_active_open_trade_in_period(open_trades: list, start_day: str, end_day: str, now_utc: datetime) -> bool:
    """
    التحقق مما إذا كانت هناك صفقة مفتوحة حديثة تنتظر الحسم ضمن نفس فترة التقرير
    لتأجيل التقرير لدورة واحدة حتى تندرج الصفقة في التقرير بدقة، بحد أقصى 45 دقيقة.
    """
    if not open_trades:
        return False
    for tr in open_trades:
        try:
            entry_dt = _to_utc_dt(tr.get("entry_time"))
            if entry_dt is None:
                continue
            trade_dur = _trade_duration_mins(tr)
            actual_entry = entry_dt + timedelta(minutes=CANDLE_DURATION_MINUTES)
            expected_exit = actual_entry + timedelta(minutes=trade_dur)
            if now_utc > expected_exit + timedelta(minutes=REPORT_OPEN_TRADE_DEFER_MINS):
                continue
            entry_day_gaza = to_gaza(actual_entry).strftime("%Y-%m-%d")
            exit_day_gaza = to_gaza(expected_exit).strftime("%Y-%m-%d")
            if (start_day <= exit_day_gaza <= end_day) or (start_day <= entry_day_gaza <= end_day):
                return True
        except Exception:
            continue
    return False


def _pending_days(last_daily: str, today_local: datetime, max_back: int = MAX_DAILY_CATCHUP) -> list:
    """
    التقرير اليومي: يصبح يوم التداول جاهزاً للتقرير بمجرد الوصول إلى الساعة 22:05 ليلاً.
    قبل الساعة 22:05 يكون آخر يوم مكتمل هو الأمس (مع دعم تعويض الأيام الفائتة).
    """
    local_dt = _strip_tz(today_local)
    today_00 = local_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    last_completed = today_00 if is_after_report_time(local_dt) else (today_00 - timedelta(days=1))

    start = None
    if last_daily and re.match(r"^\d{4}-\d{2}-\d{2}$", str(last_daily)):
        try:
            start = datetime.strptime(str(last_daily), "%Y-%m-%d") + timedelta(days=1)
        except Exception:
            start = None
    if start is None:
        start = last_completed
    if start > last_completed:
        return []
    if (last_completed - start).days + 1 > max_back:
        start = last_completed - timedelta(days=max_back - 1)

    out = []
    cur = start
    while cur <= last_completed:
        out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def _pending_weeks(last_weekly: str, today_local: datetime, max_back: int = MAX_WEEKLY_CATCHUP) -> list:
    """
    التقرير الأسبوعي: يصبح الأسبوع جاهزاً للتقرير يوم الجمعة الساعة 22:05 ليلاً
    (نهاية أسبوع التداول الفعلي الاثنين–الجمعة)، مع دعم تعويض الأسابيع الفائتة.
    """
    local_dt = _strip_tz(today_local)
    today_00 = local_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    this_monday = today_00 - timedelta(days=today_00.weekday())

    current_week_done = (
        (today_00.weekday() == 4 and is_after_report_time(local_dt))
        or (today_00.weekday() >= 5)
    )
    cur = this_monday if current_week_done else (this_monday - timedelta(days=7))

    def pack(d: datetime):
        yy, wn, _ = d.isocalendar()
        return (
            f"{yy}-W{wn:02d}",
            d.strftime("%Y-%m-%d"),
            (d + timedelta(days=4)).strftime("%Y-%m-%d"),
            (d + timedelta(days=6)).strftime("%Y-%m-%d"),
        )

    valid_last = str(last_weekly) if (last_weekly and re.match(r"^\d{4}-W(0[1-9]|[1-4]\d|5[0-3])$", str(last_weekly))) else ""
    if not valid_last:
        return [pack(cur)]

    out = []
    for _ in range(max_back):
        wid, a, disp_end, query_end = pack(cur)
        if wid <= valid_last:
            break
        out.append((wid, a, disp_end, query_end))
        cur -= timedelta(days=7)
    return list(reversed(out))


def _pending_months(last_monthly: str, today_local: datetime, max_back: int = MAX_MONTHLY_CATCHUP) -> list:
    """
    التقرير الشهري: يصبح الشهر جاهزاً للتقرير في آخر يوم من الشهر الساعة 22:05 ليلاً،
    مع دعم تعويض الأشهر الفائتة.
    """
    local_dt = _strip_tz(today_local)
    today_00 = local_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    first_this = today_00.replace(day=1)
    next_month_first = (first_this + timedelta(days=32)).replace(day=1)
    last_day_this_month = next_month_first - timedelta(days=1)

    if today_00 == last_day_this_month and is_after_report_time(local_dt):
        cur = last_day_this_month
    else:
        cur = first_this - timedelta(days=1)

    def pack(d: datetime):
        return (
            d.strftime("%Y-%m"),
            d.replace(day=1).strftime("%Y-%m-%d"),
            d.strftime("%Y-%m-%d"),
        )

    valid_last = str(last_monthly) if (last_monthly and re.match(r"^\d{4}-(0[1-9]|1[0-2])$", str(last_monthly))) else ""
    if not valid_last:
        return [pack(cur)]

    out = []
    for _ in range(max_back):
        mid, a, b = pack(cur)
        if mid <= valid_last:
            break
        out.append((mid, a, b))
        cur = cur.replace(day=1) - timedelta(days=1)
    return list(reversed(out))


def generate_advanced_reports(sm: StateManager, local_now: Optional[datetime] = None, now_utc: Optional[datetime] = None):
    if local_now is None:
        local_now = get_palestine_now_safe()
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)

    history_raw = sm.data.get("trade_history", [])
    open_trades = sm.data.get("open_trades", [])

    records = []
    if isinstance(history_raw, list):
        for t in history_raw:
            if not isinstance(t, dict):
                continue
            key = _trade_gaza_date(t)
            if not key:
                continue
            r = dict(t)
            r["_day"] = key
            records.append(r)

    sent_count = 0

    # 1. التقرير اليومي (بعد الساعة 22:05 ليلاً)
    for day_str in _pending_days(sm.data.get("last_daily_report", ""), local_now):
        if sent_count >= MAX_REPORTS_PER_RUN:
            break
        if _has_active_open_trade_in_period(open_trades, day_str, day_str, now_utc):
            log.info(f"Deferring daily report for {day_str}: open trade still settling.")
            break
        try:
            d = datetime.strptime(day_str, "%Y-%m-%d")
            recs = [r for r in records if r["_day"] == day_str]
            name = f"{AR_DAYS[d.weekday()]} {d.day} {AR_MONTHS[d.strftime('%m')]} {d.year}"
            msg = build_report_message(recs, "اليومي", name,
                                       include_first=True, show_details=False)
            if send_telegram(msg):
                sm.data["last_daily_report"] = day_str
                if not sm.save():
                    break
                sent_count += 1
            else:
                break
        except Exception as e:
            log.error(f"Daily report error for {day_str}: {e}", exc_info=True)
            break

    # 2. التقرير الأسبوعي (الجمعة بعد الساعة 22:05 ليلاً)
    for wid, a, disp_end, query_end in _pending_weeks(sm.data.get("last_weekly_report", ""), local_now):
        if sent_count >= MAX_REPORTS_PER_RUN:
            break
        if _has_active_open_trade_in_period(open_trades, a, query_end, now_utc):
            log.info(f"Deferring weekly report for {wid}: open trade still settling.")
            break
        try:
            ds = datetime.strptime(a, "%Y-%m-%d")
            de = datetime.strptime(disp_end, "%Y-%m-%d")
            wn = int(wid.split("-W")[1])
            recs = [r for r in records if a <= r["_day"] <= query_end]
            name = (f"الأسبوع {wn} ({ds.day} {AR_MONTHS[ds.strftime('%m')]} – "
                    f"{de.day} {AR_MONTHS[de.strftime('%m')]} {de.year})")
            msg = build_report_message(recs, "الأسبوعي", name,
                                       include_first=True, show_details=True)
            if send_telegram(msg):
                sm.data["last_weekly_report"] = wid
                if not sm.save():
                    break
                sent_count += 1
            else:
                break
        except Exception as e:
            log.error(f"Weekly report error for {wid}: {e}", exc_info=True)
            break

    # 3. التقرير الشهري (آخر يوم في الشهر بعد الساعة 22:05 ليلاً)
    for mid, a, b in _pending_months(sm.data.get("last_monthly_report", ""), local_now):
        if sent_count >= MAX_REPORTS_PER_RUN:
            break
        if _has_active_open_trade_in_period(open_trades, a, b, now_utc):
            log.info(f"Deferring monthly report for {mid}: open trade still settling.")
            break
        try:
            de = datetime.strptime(b, "%Y-%m-%d")
            recs = [r for r in records if a <= r["_day"] <= b]
            name = f"{AR_MONTHS[de.strftime('%m')]} {de.year}"
            msg = build_report_message(recs, "الشهري", name,
                                       include_first=True, show_details=True)
            if send_telegram(msg):
                sm.data["last_monthly_report"] = mid
                if not sm.save():
                    break
                sent_count += 1
            else:
                break
        except Exception as e:
            log.error(f"Monthly report error for {mid}: {e}", exc_info=True)
            break

    if sent_count == 0:
        log.info("Reports up to date. Nothing pending.")


# ═══════════════════════════════════════════════
# 7. الحلقة الرئيسية وقفل التشغيل
# ═══════════════════════════════════════════════

def main():
    local_now = get_palestine_now_safe()
    log.info("=" * 60)
    log.info(
        f"STARTING {BOT_NAME} | M5 -> {TRADE_DURATION_MINUTES}m (28 Pairs | "
        f"Hours: {TRADING_START_HOUR:02d}:00-{TRADING_END_HOUR:02d}:00 | "
        f"Reports @ {REPORT_HOUR:02d}:{REPORT_MINUTE:02d})"
    )
    log.info(
        f"UTC Time: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} | "
        f"Gaza/Hebron Time: {local_now.strftime('%Y-%m-%d %H:%M:%S')}"
    )
    log.info("=" * 60)

    if not TG_TOKEN or not TG_CHAT:
        log.critical("MISSING TELEGRAM CREDS. ABORTING.")
        sys.exit(1)

    sm = StateManager(STATE_FILE)
    sm.log_summary()

    # 1. حسم أي صفقات مفتوحة دائماً (حتى لو دخل وقت الحظر الليلي أو العطلة)
    resolve_pending_trades(sm)

    # تحديث التوقيت المحلي بعد الحسم لتفادي أي تأخير حول 22:00 أو 22:05
    local_now = get_palestine_now_safe()

    # 2. فحص وإرسال التقارير (اليومي/الأسبوعي/الشهري بعد الساعة 22:05)
    generate_advanced_reports(sm, local_now=local_now)

    # 3. فحص عطلة نهاية الأسبوع (السبت والأحد)
    if local_now.weekday() >= 5:
        log.info("Weekend. Skipping new signals.")
        return

    # 4. فحص الحظر الليلي (يبدأ 22:00 ليلاً وينتهي 10:00 صباحاً)
    if is_night_ban(local_now):
        log.info(
            f"Night Ban Active ({TRADING_END_HOUR:02d}:00 - {TRADING_START_HOUR:02d}:00 Gaza/Hebron). "
            f"Current local time: {local_now.strftime('%H:%M')}. Skipping new signals."
        )
        return

    signals_found = 0

    for sym in TRADING_SYMBOLS:
        # إعادة فحص الحظر الليلي أثناء المسح لمنع إرسال أي إشارة بعد عبور 22:00:00
        if is_night_ban(get_palestine_now_safe()):
            log.info("Clock crossed 22:00 Night Ban during scan. Stopping new signals immediately.")
            break

        if sm.is_frozen(sym) or sm.has_open_trade(sym):
            continue

        try:
            result = analyze_market_smart(sym)
            if result is None:
                continue

            if sm.was_candle_signaled(sym, result['time']):
                continue

            signal_num = sm.peek_next_signal_number()
            arrival_time_gaza = get_palestine_now_safe().strftime("%H:%M")

            arrow = "🟢 CALL (صعود)" if result['type'] == "CALL" else "🔴 PUT (هبوط)"
            entry_close_utc = result['time'] + timedelta(minutes=CANDLE_DURATION_MINUTES)
            expiry_utc = entry_close_utc + timedelta(minutes=TRADE_DURATION_MINUTES)
            expiry_gaza = to_gaza(expiry_utc).strftime("%H:%M")

            live_px = get_live_price(sym)
            drift_txt, drift_val = build_drift_text(live_px, result['price'], sym, result['type'])
            if drift_val is not None:
                log.info(
                    f"{sym} {result['type']} | signal={format_price(result['price'], sym)} "
                    f"live={format_price(live_px, sym)} drift={drift_val:+.1f} pips"
                )
            else:
                log.info(f"{sym} {result['type']} | live price unavailable (display only)")

            msg = (
                f"*⚡ إشارة استراتيجية الـ 5 دقائق #{signal_num}*\n\n"
                f"📊 *الزوج:* `{format_pair(result['symbol'])}`\n"
                f"📈 *الاتجاه:* {arrow}\n"
                f"💰 *سعر الإشارة (إغلاق 5m):* `{format_price(result['price'], sym)}`\n"
                f"⚡ *السعر الآن:* {drift_txt}\n\n"
                f"*تحليل الشروط* (`RSI14_25`):\n"
                f"✅ تشبّع حاد: `RSI(14) = {result['rsi14']:.1f}`\n"
                f"✅ سوق عرضي مناسب: `ADX(14) = {result['adx14']:.1f} < 25`\n"
                f"✅ إغلاق خارج `BB(20, 2.0)` مع تأكيد لون الشمعة\n\n"
                f"⏱️ *مدة الصفقة:* `5 دقائق` (شمعة واحدة)\n"
                f"⌛ *انتهاء الصفقة:* `{expiry_utc.strftime('%H:%M')} UTC` (`{expiry_gaza}` غزة)\n"
                f"💰 *شرط الـ payout:* 85% فأعلى فقط\n\n"
                f"🕒 *وقت وصول الإشارة:* {arrival_time_gaza} (غزة)\n"
                f"📝 *الاستراتيجية:* `M5 RSI14_25` | `10:00–22:00` | `5m`"
            )

            if send_telegram(msg):
                signals_found += 1
                saved_ok = sm.record_sent_signal(
                    symbol=sym,
                    base_time=result['time'],
                    trade={
                        "id": str(uuid.uuid4())[:8],
                        "symbol": result['symbol'],
                        "type": result['type'],
                        "duration_minutes": TRADE_DURATION_MINUTES,
                        "entry_price": float(result['price']),
                        "entry_time": result['time'].isoformat(),
                        "signal_sent": True
                    },
                    sig_num=signal_num,
                )
                if not saved_ok:
                    log.error(f"State save failed after sending signal for {sym} (#{signal_num}).")
                log.info(f"Signal Sent & Saved atomically: {sym} {result['type']} (#{signal_num})")
            else:
                log.error(f"Failed to send signal for {sym}")
            time.sleep(1.0)
        except Exception as e:
            log.error(f"Unexpected error scanning {sym}: {_mask_secret(repr(e))}")

    if signals_found == 0:
        log.info("No valid setups. Market quiet or filters active.")
    else:
        log.info(f"Cycle complete. {signals_found} new signal(s) sent.")

    sm.log_summary()


def _acquire_run_lock() -> bool:
    """قفل يمنع تشغيل نسختين معاً محلياً (تضارب ملف الحالة / إشارات مكررة). يُتجاهل إن لم يتوفر fcntl."""
    try:
        import fcntl
    except ImportError:
        return True
    fh = None
    try:
        lock_path = Path(STATE_FILE).with_suffix('.lock')
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(str(lock_path), 'w')
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        globals()['_LOCK_FH'] = fh
        return True
    except OSError:
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
        return False
    except Exception:
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
        return True


if __name__ == "__main__":
    if not _acquire_run_lock():
        log.warning("Another instance is already running. Exiting.")
        sys.exit(0)
    main()
