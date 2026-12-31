# -*- coding: ascii -*-
"""
Regulated Market Trading Signal Dashboard - Limit-Only 3-TF Engine
Markets: EUR/USD, GBP/USD, XAUUSD, USOIL, DE30
Feeds  : TradingView (primary, near real-time) -> Twelve Data -> Yahoo (fallback)
Brain  : News Blackout + Adaptive Gate + Session Memory + Fault Learning
Risk   : ATR-Capped SL, strict 2 percent cap, recoverability gate
"""
from __future__ import annotations
import html
import inspect
import json
import math
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

try:
    from tvDatafeed import TvDatafeed, Interval
    TV_AVAILABLE = True
except Exception:
    TV_AVAILABLE = False
    Interval = None

# ---------------------------------------------------------------------------
# 1. CONSTANTS
# ---------------------------------------------------------------------------
MAX_RISK_PCT = 0.02
MIN_SIGNAL_SCORE = 70
WEIGHT_1H_MAX, WEIGHT_15M_MAX, WEIGHT_3M_MAX = 50, 30, 20
MIN_1H_ALIGN, MIN_15M_ALIGN, MIN_3M_ALIGN = 25, 15, 10
PENDING_LIMIT_EXPIRY_SEC = 4 * 3600
NEWS_WINDOW_MIN = 60
DISCLAIMER_TEXT = "For educational purposes on regulated markets only. No synthetic or OTC pairs."
JOURNAL_FILE = Path(__file__).with_name("trade_journal.json")
MEMORY_FILE = Path(__file__).with_name("adaptive_memory.json")

FORBIDDEN_KEYWORDS = (
    "OTC ", "SYNTHETIC ", "VOLATILITY ", "BOOM ", "CRASH ",
    "STEP INDEX ", "JUMP ", "R_10 ", "R_25 ", "R_50 ", "R_75 ",
    "R_100 ", "DERIV ", "BINARY ",
)

SESSION_WINDOWS = {
    "ASIAN": (0, 8),
    "LONDON": (7, 16),
    "NY": (12, 21),
    "LDN_NY_OVERLAP": (12, 16),
}


# ---------------------------------------------------------------------------
# 2. ASSET SPECS (clean keys, no trailing spaces)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AssetSpec:
    symbol: str
    category: str
    venue: str
    twelve_symbol: Optional[str]
    yahoo_ticker: str
    decimals: int
    point_label: str
    point_size: float
    default_point_value: float
    lot_label: str
    spread_pts: float
    min_sl_pts: float
    max_sl_pts: float
    sniper_buffer_pts: float
    mt5_basis_note: str


ASSET_SPECS: Dict[str, AssetSpec] = {
    "EUR/USD": AssetSpec(
        "EUR/USD", "Major Forex", "Regulated Interbank FX", "EUR/USD", "EURUSD=X",
        5, "pips", 0.0001, 10.0, "Standard Lots", 0.6, 12.0, 45.0, 1.5,
        "Twelve Data interbank FX matches MT5 tightly.",
    ),
    "GBP/USD": AssetSpec(
        "GBP/USD", "Major Forex", "Regulated Interbank FX", "GBP/USD", "GBPUSD=X",
        5, "pips", 0.0001, 10.0, "Standard Lots", 0.9, 14.0, 50.0, 2.0,
        "Twelve Data interbank FX matches MT5 tightly.",
    ),
    "XAUUSD": AssetSpec(
        "XAUUSD", "Commodities", "Spot Gold / CME Regulated", "XAU/USD", "GC=F",
        2, "pts ($1)", 1.0, 100.0, "Standard Lots (100 oz)", 0.25, 5.0, 26.0, 0.8,
        "TradingView and Twelve Data stream Spot Gold close to MT5.",
    ),
    "USOIL": AssetSpec(
        "USOIL", "Commodities", "Spot WTI / NYMEX Regulated", "WTI/USD", "CL=F",
        2, "ticks ($0.01)", 0.01, 10.0, "Standard Lots (1000 bbl)", 3.0, 28.0, 130.0, 3.0,
        "TradingView and Twelve Data stream Spot WTI close to MT5.",
    ),
    "DE30": AssetSpec(
        "DE30", "Indices", "Xetra / Frankfurt Regulated DAX", None, "^GDAXI",
        1, "index pts", 1.0, 25.0, "Contracts", 1.2, 22.0, 100.0, 2.5,
        "TradingView GER30 CFD tracks MT5 much closer than Yahoo cash index.",
    ),
}


def validate_regulated_market(symbol: str) -> Tuple[bool, str]:
    cleaned = symbol.strip().upper()
    if not cleaned:
        return False, "Enter a ticker symbol to validate."
    for bad in FORBIDDEN_KEYWORDS:
        if bad in cleaned:
            return False, "BLOCKED: matches restricted synthetic or OTC category."
    if cleaned not in ASSET_SPECS:
        return False, "BLOCKED: not in approved regulated whitelist."
    spec = ASSET_SPECS[cleaned]
    return True, "APPROVED: " + spec.symbol + " (" + spec.category + " - " + spec.venue + ")"


# ---------------------------------------------------------------------------
# 3. ADAPTIVE BRAIN - NEWS + LEARNING + SESSION MEMORY
# ---------------------------------------------------------------------------
_NEWS_CACHE = {"ts": 0.0, "result": (False, "News check not run yet")}


def load_brain_memory() -> Dict:
    try:
        if MEMORY_FILE.exists():
            return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"gates": {}, "sessions": {}, "faults": []}


def save_brain_memory(mem: Dict) -> None:
    try:
        MEMORY_FILE.write_text(json.dumps(mem, indent=2), encoding="utf-8")
    except Exception:
        pass


def get_brain_gate(asset: str) -> int:
    mem = load_brain_memory()
    return int(mem.get("gates", {}).get(asset, MIN_SIGNAL_SCORE))


def get_current_session() -> str:
    hour = datetime.now(timezone.utc).hour
    for name, window in SESSION_WINDOWS.items():
        if window[0] <= hour < window[1]:
            return name
    return "OFF_SESSION"


def check_news_blackout(api_key: str) -> Tuple[bool, str]:
    now_ts = time.time()
    if now_ts - _NEWS_CACHE["ts"] < 300:
        return _NEWS_CACHE["result"]
    if not api_key:
        result = (False, "News check off - no API key")
        _NEWS_CACHE["ts"] = now_ts
        _NEWS_CACHE["result"] = result
        return result
    try:
        url = (
            "https://api.twelvedata.com/economic_calendar"
            "?apikey=" + urllib.parse.quote(api_key)
            + "&country=US,EU,GB,JP&importance=high&limit=12"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        events = data.get("events", [])
        now = datetime.now(timezone.utc)
        for ev in events:
            try:
                evt_time = datetime.strptime(
                    ev.get("date", ""), "%Y-%m-%d %H:%M:%S"
                ).replace(tzinfo=timezone.utc)
            except Exception:
                continue
            delta_min = (evt_time - now).total_seconds() / 60.0
            if -NEWS_WINDOW_MIN <= delta_min <= NEWS_WINDOW_MIN:
                title = ev.get("title", "High Impact News")
                if delta_min >= 0:
                    msg = "NEWS BLACKOUT: " + title + " in " + str(int(delta_min)) + " min - new signals paused"
                else:
                    msg = "NEWS BLACKOUT: " + title + " was " + str(int(-delta_min)) + " min ago - new signals paused"
                result = (True, msg)
                _NEWS_CACHE["ts"] = now_ts
                _NEWS_CACHE["result"] = result
                return result
        result = (False, "News feed clear - no high impact events within 60 min")
    except Exception:
        result = (False, "News check failed - signals continue as normal")
    _NEWS_CACHE["ts"] = now_ts
    _NEWS_CACHE["result"] = result
    return result


def classify_fault(asset: str, snap, mem: Dict) -> str:
    if snap is None:
        return "UNKNOWN"
    adx = getattr(snap, "adx_1h", 20.0)
    atr = getattr(snap, "atr_15m", 0.0)
    hi = getattr(snap, "candle_high", None)
    lo = getattr(snap, "candle_low", None)
    if atr > 0 and hi is not None and lo is not None and (hi - lo) > atr * 3:
        return "NEWS_SPIKE"
    if adx < 18:
        return "CHOPPY_MARKET"
    sess = get_current_session()
    stats = mem.get("sessions", {}).get(asset, {}).get(sess, {})
    if stats.get("losses", 0) > stats.get("wins", 0) + 2:
        return "BAD_SESSION"
    return "STRUCTURAL_BREAKDOWN"


def brain_on_loss(asset: str, snap) -> str:
    mem = load_brain_memory()
    fault = classify_fault(asset, snap, mem)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    mem.setdefault("faults", []).append({"ts": stamp, "asset": asset, "fault": fault})
    mem["faults"] = mem["faults"][-50:]
    gate = int(mem.get("gates", {}).get(asset, MIN_SIGNAL_SCORE))
    recent = sum(1 for f in mem["faults"][-10:] if f.get("asset") == asset)
    mem.setdefault("gates", {})[asset] = min(90, gate + recent * 2)
    sess = get_current_session()
    mem.setdefault("sessions", {}).setdefault(asset, {}).setdefault(sess, {"wins": 0, "losses": 0})
    mem["sessions"][asset][sess]["losses"] += 1
    save_brain_memory(mem)
    return fault


def brain_on_win(asset: str) -> None:
    mem = load_brain_memory()
    gate = int(mem.get("gates", {}).get(asset, MIN_SIGNAL_SCORE))
    mem.setdefault("gates", {})[asset] = max(MIN_SIGNAL_SCORE, gate - 1)
    sess = get_current_session()
    mem.setdefault("sessions", {}).setdefault(asset, {}).setdefault(sess, {"wins": 0, "losses": 0})
    mem["sessions"][asset][sess]["wins"] += 1
    save_brain_memory(mem)


# ---------------------------------------------------------------------------
# 4. DATA MODELS
# ---------------------------------------------------------------------------
@dataclass
class TimeframeBreakdown:
    score_1h: int
    score_15m: int
    score_3m: int
    detail_1h: str
    detail_15m: str
    detail_3m: str
    limit_zone_desc: str = "3M Order Block / FVG Retest"
    subscores_1h: List[Tuple[str, int, int]] = field(default_factory=list)
    subscores_15m: List[Tuple[str, int, int]] = field(default_factory=list)
    subscores_3m: List[Tuple[str, int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.score_1h = max(0, min(WEIGHT_1H_MAX, int(self.score_1h)))
        self.score_15m = max(0, min(WEIGHT_15M_MAX, int(self.score_15m)))
        self.score_3m = max(0, min(WEIGHT_3M_MAX, int(self.score_3m)))

    @property
    def total_score(self) -> int:
        return self.score_1h + self.score_15m + self.score_3m

    @property
    def all_3_tfs_aligned(self) -> bool:
        return (
            self.score_1h >= MIN_1H_ALIGN
            and self.score_15m >= MIN_15M_ALIGN
            and self.score_3m >= MIN_3M_ALIGN
            and self.total_score >= MIN_SIGNAL_SCORE
        )

    @property
    def alignment_summary(self) -> str:
        missing = []
        if self.score_1h < MIN_1H_ALIGN:
            missing.append("1H (" + str(self.score_1h) + "/50 < 25)")
        if self.score_15m < MIN_15M_ALIGN:
            missing.append("15M (" + str(self.score_15m) + "/30 < 15)")
        if self.score_3m < MIN_3M_ALIGN:
            missing.append("3M (" + str(self.score_3m) + "/20 < 10)")
        if not missing and self.total_score < MIN_SIGNAL_SCORE:
            return "Total score " + str(self.total_score) + "/100 below 70 gate"
        if missing:
            return "Awaiting TF alignment: " + " | ".join(missing)
        return "ALL 3 TIMEFRAMES ALIGNED (>= 70)"


@dataclass
class MarketSnapshot:
    asset: str
    bias: str
    live_price: float
    limit_entry: float
    stop_loss: float
    tp1: float
    tp2: float
    adx_1h: float
    rsi_15m: float
    scoring: TimeframeBreakdown
    timestamp_utc: str
    feed_source: str = "LIVE"
    market_state: str = "REGULAR"
    candle_high: Optional[float] = None
    candle_low: Optional[float] = None
    atr_15m: float = 0.0

    def __post_init__(self) -> None:
        ok, msg = validate_regulated_market(self.asset)
        if not ok:
            raise ValueError(msg)

    @property
    def spec(self) -> AssetSpec:
        return ASSET_SPECS[self.asset]

    @property
    def order_type(self) -> str:
        return "BUY LIMIT" if self.bias == "BUY" else "SELL LIMIT"

    @property
    def sl_distance_price(self) -> float:
        return abs(self.limit_entry - self.stop_loss)

    @property
    def sl_distance_points(self) -> float:
        return round(self.sl_distance_price / self.spec.point_size, 2)

    @property
    def tp1_distance_price(self) -> float:
        return abs(self.tp1 - self.limit_entry)

    @property
    def tp2_distance_price(self) -> float:
        return abs(self.tp2 - self.limit_entry)

    @property
    def rr_tp1(self) -> float:
        return self.tp1_distance_price / self.sl_distance_price if self.sl_distance_price > 0 else 0.0

    @property
    def rr_tp2(self) -> float:
        return self.tp2_distance_price / self.sl_distance_price if self.sl_distance_price > 0 else 0.0

    def distance_to_limit_pts(self) -> float:
        return round(abs(self.live_price - self.limit_entry) / self.spec.point_size, 2)

    def limit_proximity_label(self) -> str:
        dist = self.distance_to_limit_pts()
        if dist <= self.spec.sniper_buffer_pts * 1.25:
            return "AT LIMIT ZONE (within " + str(dist) + " " + self.spec.point_label + ")"
        return "LIMIT PENDING (" + str(dist) + " " + self.spec.point_label + " away)"


@dataclass
class RiskCalculation:
    capital: float
    risk_pct: float
    max_dollar_risk: float
    sl_distance_points: float
    point_value: float
    exact_position_size: float
    safe_position_size: float
    actual_dollar_risk: float
    actual_risk_pct: float
    rr_tp1: float
    rr_tp2: float
    profit_tp1: float
    profit_tp2: float
    formula_expression: str
    is_valid: bool
    warning_note: str = ""


def calculate_position_size(
    capital: float,
    sl_distance_points: float,
    asset_point_value: float,
    risk_pct: float = MAX_RISK_PCT,
    tp1_distance_price: Optional[float] = None,
    tp2_distance_price: Optional[float] = None,
) -> RiskCalculation:
    capped_risk = min(max(float(risk_pct), 0.0005), MAX_RISK_PCT)
    safe_cap = max(0.0, float(capital))
    max_risk_usd = safe_cap * capped_risk
    denom = float(sl_distance_points) * float(asset_point_value)
    rr1 = (tp1_distance_price / sl_distance_points) if (tp1_distance_price and sl_distance_points > 0) else 0.0
    rr2 = (tp2_distance_price / sl_distance_points) if (tp2_distance_price and sl_distance_points > 0) else 0.0

    if safe_cap <= 0 or sl_distance_points <= 0 or asset_point_value <= 0:
        return RiskCalculation(
            safe_cap, capped_risk, max_risk_usd, max(0.0, sl_distance_points),
            max(0.0, asset_point_value), 0.0, 0.0, 0.0, 0.0, rr1, rr2,
            0.0, 0.0, "Enter positive values.", False,
            "All inputs must be greater than zero.",
        )

    exact = (safe_cap * capped_risk) / denom
    safe_size = math.floor(exact * 100.0) / 100.0
    actual_usd = safe_size * denom
    actual_pct = actual_usd / safe_cap if safe_cap > 0 else 0.0
    factor_lbl = "0.02" if abs(capped_risk - 0.02) < 1e-9 else str(round(capped_risk, 4))
    expr = (
        "Position Size = ($" + format(safe_cap, ",.2f") + " x " + factor_lbl
        + ") / (" + format(sl_distance_points, ".2f") + " x $" + format(asset_point_value, ",.2f")
        + ") = $" + format(max_risk_usd, ",.2f") + " / $" + format(denom, ",.2f")
        + " = " + format(exact, ".4f") + " -> " + format(safe_size, ".2f") + " lots"
    )
    warn = ""
    if safe_size == 0.0 and exact > 0.0:
        warn = "Lot size below 0.01. Adjust capital or tighten SL to stay under 2 percent."
    return RiskCalculation(
        safe_cap, capped_risk, max_risk_usd, sl_distance_points, asset_point_value,
        exact, safe_size, actual_usd, actual_pct, rr1, rr2,
        safe_size * sl_distance_points * rr1 * asset_point_value,
        safe_size * sl_distance_points * rr2 * asset_point_value,
        expr, True, warn,
    )


# ---------------------------------------------------------------------------
# 5. TRADE TRACKER + ANTI-SPAM + BRAIN LEARNING
# ---------------------------------------------------------------------------
@dataclass
class TradeRecord:
    trade_id: str
    asset: str
    bias: str
    order_type: str
    feed_source: str
    created_at_utc: str
    created_ts: float
    limit_entry: float
    stop_loss: float
    tp1: float
    tp2: float
    confidence_score: int
    score_1h: int
    score_15m: int
    score_3m: int
    capital_base: float
    safe_lot_size: float
    risk_usd: float
    rr_tp1: float
    rr_tp2: float
    limit_filled: bool = False
    filled_at_utc: str = ""
    tp1_hit: bool = False
    tp1_hit_at_utc: str = ""
    tp2_hit: bool = False
    tp2_hit_at_utc: str = ""
    sl_hit: bool = False
    sl_hit_at_utc: str = ""
    status: str = "PENDING LIMIT"
    closed_at_utc: str = ""
    closed_ts: float = 0.0

    @property
    def is_open(self) -> bool:
        return self.status in ("PENDING LIMIT", "ACTIVE")


def _now_utc_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def load_trade_journal() -> Dict[str, object]:
    if "trade_journal" in st.session_state and isinstance(st.session_state["trade_journal"], dict):
        return st.session_state["trade_journal"]
    default_state: Dict[str, object] = {"trades": [], "scan_count": 0}
    try:
        if JOURNAL_FILE.exists():
            raw = json.loads(JOURNAL_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("trades"), list):
                st.session_state["trade_journal"] = raw
                return raw
    except Exception:
        pass
    st.session_state["trade_journal"] = default_state
    return default_state


def save_trade_journal(journal: Dict[str, object]) -> None:
    st.session_state["trade_journal"] = journal
    try:
        JOURNAL_FILE.write_text(json.dumps(journal, indent=2), encoding="utf-8")
    except Exception:
        pass


def create_trade_from_snapshot(snap: MarketSnapshot, capital: float, risk_dec: float) -> Optional[TradeRecord]:
    r = calculate_position_size(
        capital, snap.sl_distance_points, snap.spec.default_point_value,
        risk_dec, snap.tp1_distance_price, snap.tp2_distance_price,
    )
    # RECOVERABILITY GATE
    if r.safe_position_size <= 0.0:
        return None
    now_ts = time.time()
    now_str = _now_utc_str()
    at_zone = snap.distance_to_limit_pts() <= snap.spec.sniper_buffer_pts * 1.25
    return TradeRecord(
        trade_id=snap.asset.replace("/", "") + "-" + str(int(now_ts)),
        asset=snap.asset, bias=snap.bias, order_type=snap.order_type,
        feed_source=snap.feed_source, created_at_utc=now_str, created_ts=now_ts,
        limit_entry=snap.limit_entry, stop_loss=snap.stop_loss,
        tp1=snap.tp1, tp2=snap.tp2,
        confidence_score=snap.scoring.total_score,
        score_1h=snap.scoring.score_1h, score_15m=snap.scoring.score_15m,
        score_3m=snap.scoring.score_3m,
        capital_base=capital, safe_lot_size=r.safe_position_size,
        risk_usd=r.actual_dollar_risk, rr_tp1=snap.rr_tp1, rr_tp2=snap.rr_tp2,
        limit_filled=at_zone, filled_at_utc=now_str if at_zone else "",
        status="ACTIVE" if at_zone else "PENDING LIMIT",
    )


def evaluate_trade_against_market(trade: TradeRecord, snap: MarketSnapshot) -> bool:
    if not trade.is_open:
        return False
    changed = False
    now_str = _now_utc_str()
    now_ts = time.time()
    live = snap.live_price
    hi = max(live, snap.candle_high) if snap.candle_high is not None else live
    lo = min(live, snap.candle_low) if snap.candle_low is not None else live
    is_buy = trade.bias == "BUY"

    if trade.status == "PENDING LIMIT":
        if (now_ts - trade.created_ts) > PENDING_LIMIT_EXPIRY_SEC:
            trade.status = "EXPIRED"
            trade.closed_at_utc = now_str
            trade.closed_ts = now_ts
            return True
        if is_buy:
            if lo <= trade.stop_loss and trade.limit_entry > lo:
                trade.status = "EXPIRED"
                trade.closed_at_utc = now_str
                trade.closed_ts = now_ts
                return True
            if lo <= trade.limit_entry <= hi or live <= trade.limit_entry:
                trade.limit_filled = True
                trade.filled_at_utc = now_str
                trade.status = "ACTIVE"
                changed = True
        else:
            if hi >= trade.stop_loss and trade.limit_entry < hi:
                trade.status = "EXPIRED"
                trade.closed_at_utc = now_str
                trade.closed_ts = now_ts
                return True
            if lo <= trade.limit_entry <= hi or live >= trade.limit_entry:
                trade.limit_filled = True
                trade.filled_at_utc = now_str
                trade.status = "ACTIVE"
                changed = True

    if trade.status == "ACTIVE":
        if is_buy:
            if hi >= trade.tp1 and not trade.tp1_hit:
                trade.tp1_hit = True
                trade.tp1_hit_at_utc = now_str
                changed = True
            if hi >= trade.tp2 and not trade.tp2_hit:
                trade.tp2_hit = True
                trade.tp2_hit_at_utc = now_str
                trade.status = "CLOSED TP2"
                trade.closed_at_utc = now_str
                trade.closed_ts = now_ts
                changed = True
            if lo <= trade.stop_loss and trade.status == "ACTIVE":
                trade.sl_hit = True
                trade.sl_hit_at_utc = now_str
                trade.status = "CLOSED SL"
                trade.closed_at_utc = now_str
                trade.closed_ts = now_ts
                changed = True
        else:
            if lo <= trade.tp1 and not trade.tp1_hit:
                trade.tp1_hit = True
                trade.tp1_hit_at_utc = now_str
                changed = True
            if lo <= trade.tp2 and not trade.tp2_hit:
                trade.tp2_hit = True
                trade.tp2_hit_at_utc = now_str
                trade.status = "CLOSED TP2"
                trade.closed_at_utc = now_str
                trade.closed_ts = now_ts
                changed = True
            if hi >= trade.stop_loss and trade.status == "ACTIVE":
                trade.sl_hit = True
                trade.sl_hit_at_utc = now_str
                trade.status = "CLOSED SL"
                trade.closed_at_utc = now_str
                trade.closed_ts = now_ts
                changed = True
    return changed


def sync_and_learn(journal: Dict[str, object], snaps_map: Dict[str, MarketSnapshot]) -> int:
    updates = 0
    for t_dict in journal.get("trades", []):
        asset = t_dict.get("asset", "")
        if asset not in snaps_map:
            continue
        trade = TradeRecord(**t_dict)
        prev_status = trade.status
        if evaluate_trade_against_market(trade, snaps_map[asset]):
            t_dict.update(asdict(trade))
            updates += 1
            if prev_status != trade.status:
                if trade.status == "CLOSED TP2":
                    brain_on_win(asset)
                elif trade.status == "CLOSED SL":
                    brain_on_loss(asset, snaps_map.get(asset))
    return updates


def check_pair_signal_eligibility(
    asset: str, journal: Dict[str, object], cooldown_minutes: int
) -> Tuple[bool, str, Optional[dict]]:
    trades = journal.get("trades", [])
    pair_trades = [t for t in trades if t.get("asset") == asset]
    for t in reversed(pair_trades):
        if t.get("status") in ("PENDING LIMIT", "ACTIVE"):
            lbl = "Active Trade" if t.get("status") == "ACTIVE" else "Limit Pending"
            return False, "LOCKED (" + lbl + ")", t
    if cooldown_minutes > 0:
        now_ts = time.time()
        for t in reversed(pair_trades):
            c_ts = float(t.get("closed_ts") or 0.0)
            if c_ts > 0:
                elapsed_min = (now_ts - c_ts) / 60.0
                if elapsed_min < cooldown_minutes:
                    rem = max(1, int(math.ceil(cooldown_minutes - elapsed_min)))
                    return False, "COOLDOWN (" + str(rem) + "m left)", t
    return True, "READY", None


def auto_register_new_limit_trades(
    journal: Dict[str, object], active_dataset: List[MarketSnapshot],
    capital: float, risk_dec: float, cooldown_minutes: int,
) -> List[TradeRecord]:
    snaps_map = {s.asset: s for s in active_dataset}
    sync_and_learn(journal, snaps_map)
    newly_created: List[TradeRecord] = []
    open_count = sum(1 for t in journal.get("trades", []) if t.get("status") in ("PENDING LIMIT", "ACTIVE"))
    max_pairs = 3
    candidates = sorted(
        [s for s in active_dataset if s.scoring.all_3_tfs_aligned],
        key=lambda x: x.scoring.total_score, reverse=True,
    )
    for snap in candidates:
        if open_count >= max_pairs:
            break
        # ADAPTIVE BRAIN GATE
        if snap.scoring.total_score < get_brain_gate(snap.asset):
            continue
        eligible, _, _ = check_pair_signal_eligibility(snap.asset, journal, cooldown_minutes)
        if not eligible:
            continue
        trade = create_trade_from_snapshot(snap, capital, risk_dec)
        if trade is None:
            continue
        journal.setdefault("trades", []).append(asdict(trade))
        newly_created.append(trade)
        open_count += 1
    save_trade_journal(journal)
    return newly_created


# ---------------------------------------------------------------------------
# 6. TRADINGVIEW FETCHER (PRIMARY NEAR-REAL-TIME FEED)
# ---------------------------------------------------------------------------
TV_SYMBOLS = {
    "EUR/USD": ("EURUSD", "FX"),
    "GBP/USD": ("GBPUSD", "FX"),
    "XAUUSD": ("XAUUSD", "OANDA"),
    "USOIL": ("USOIL", "FOREXCOM"),
    "DE30": ("GER30", "CAPITALCOM"),
}


def _get_tv_creds() -> Tuple[str, str]:
    try:
        u = st.secrets.get("TV_USERNAME", "")
        p = st.secrets.get("TV_PASSWORD", "")
        return str(u).strip(), str(p).strip()
    except Exception:
        return "", ""


def _fetch_tradingview_ohlcv(asset: str, interval_minutes: int, n_bars: int) -> pd.DataFrame:
    if not TV_AVAILABLE:
        raise ValueError("tvDatafeed library not installed")
    tv_user, tv_pass = _get_tv_creds()
    if not tv_user:
        raise ValueError("No TradingView credentials in secrets")
    symbol, exchange = TV_SYMBOLS.get(asset, (None, None))
    if symbol is None:
        raise ValueError("No TradingView mapping for " + asset)
    interval_map = {
        1: Interval.in_1_minute,
        3: Interval.in_3_minute,
        5: Interval.in_5_minute,
        15: Interval.in_15_minute,
        60: Interval.in_1_hour,
    }
    interval = interval_map.get(interval_minutes)
    if interval is None:
        raise ValueError("Unsupported interval")
    tv = TvDatafeed(tv_user, tv_pass)
    df = tv.get_hist(symbol=symbol, exchange=exchange, interval=interval, n_bars=n_bars)
    if df is None or df.empty:
        raise ValueError("TradingView returned no data")
    df = df.reset_index()
    df = df.rename(columns={
        "datetime": "ts", "open": "open", "high": "high",
        "low": "low", "close": "close",
    })
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df[["ts", "open", "high", "low", "close"]].dropna()
    return df.set_index("ts").sort_index()


# ---------------------------------------------------------------------------
# 7. TWELVE DATA + YAHOO FETCHERS (BACKUPS)
# ---------------------------------------------------------------------------
def _fmt(val: float, decimals: int) -> str:
    return format(val, ",." + str(decimals) + "f")


def _get_secret_api_key() -> str:
    try:
        val = st.secrets.get("TWELVE_DATA_API_KEY", "")
        return str(val).strip() if val else ""
    except Exception:
        return ""


def _fetch_twelvedata_ohlcv(symbol: str, interval: str, outputsize: int, api_key: str) -> pd.DataFrame:
    url = (
        "https://api.twelvedata.com/time_series?symbol=" + urllib.parse.quote(symbol)
        + "&interval=" + interval + "&outputsize=" + str(outputsize)
        + "&timezone=UTC&apikey=" + urllib.parse.quote(api_key)
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if payload.get("status") == "error" or "values" not in payload:
        raise ValueError(payload.get("message", "Twelve Data returned no candles."))
    vals = payload["values"]
    df = pd.DataFrame({
        "ts": pd.to_datetime([v["datetime"] for v in vals], utc=True),
        "open": [float(v["open"]) for v in vals],
        "high": [float(v["high"]) for v in vals],
        "low": [float(v["low"]) for v in vals],
        "close": [float(v["close"]) for v in vals],
    }).dropna()
    return df.set_index("ts").sort_index()


def _fetch_yahoo_ohlcv(ticker: str, interval: str, rng: str) -> Tuple[pd.DataFrame, dict]:
    ranges_to_try = [rng] if rng != "1d" else ["1d", "2d", "5d"]
    last_err: Optional[Exception] = None
    for cur_rng in ranges_to_try:
        try:
            url = (
                "https://query1.finance.yahoo.com/v8/finance/chart/"
                + urllib.parse.quote(ticker) + "?interval=" + interval + "&range=" + cur_rng
            )
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            result = payload["chart"]["result"][0]
            timestamps = result.get("timestamp", [])
            quote = result["indicators"]["quote"][0]
            if not timestamps or "open" not in quote or "close" not in quote:
                raise ValueError("Empty candle payload")
            df = pd.DataFrame({
                "ts": pd.to_datetime(timestamps, unit="s", utc=True),
                "open": quote["open"], "high": quote["high"],
                "low": quote["low"], "close": quote["close"],
            }).dropna()
            if len(df) >= 5:
                return df.set_index("ts").sort_index(), result.get("meta", {})
        except Exception as exc:
            last_err = exc
    raise RuntimeError(str(last_err) if last_err else "No Yahoo bars for " + ticker)


# ---------------------------------------------------------------------------
# 8. INDICATORS
# ---------------------------------------------------------------------------
def _calc_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))


def _calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def _calc_adx(df: pd.DataFrame, period: int = 14) -> float:
    if len(df) < period + 5:
        return 20.0
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = _calc_atr(df, period).replace(0.0, 1e-12)
    plus_di = 100.0 * (plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr)
    minus_di = 100.0 * (minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, 1e-12)
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    val = float(adx.iloc[-1])
    return val if math.isfinite(val) else 20.0


# ---------------------------------------------------------------------------
# 9. LIMIT LEVELS WITH ATR-CAPPED SL (TIGHTENED)
# ---------------------------------------------------------------------------
def _compute_limit_trade_levels(
    spec: AssetSpec, bias: str, price: float, df_3m: pd.DataFrame, atr_15m: float
) -> Tuple[float, float, float, float, str]:
    is_buy = bias == "BUY"
    ema20_3m = float(_calc_ema(df_3m["close"], 20).iloc[-1])
    recent_12 = df_3m.tail(12)
    swing_low = float(recent_12["low"].min())
    swing_high = float(recent_12["high"].max())
    swing_range = max(swing_high - swing_low, atr_15m * 0.9)

    fvg_mid: Optional[float] = None
    zone_desc = "3M 50% Impulse Retracement"
    bars = df_3m.tail(12).reset_index(drop=True)
    for i in range(len(bars) - 3, 1, -1):
        b_prev = bars.iloc[i - 1]
        b_next = bars.iloc[i + 1]
        if is_buy and float(b_prev["high"]) < float(b_next["low"]):
            fvg_mid = (float(b_prev["high"]) + float(b_next["low"])) / 2.0
            zone_desc = "3M Bullish FVG Midpoint"
            break
        if (not is_buy) and float(b_prev["low"]) > float(b_next["high"]):
            fvg_mid = (float(b_prev["low"]) + float(b_next["high"])) / 2.0
            zone_desc = "3M Bearish FVG Midpoint"
            break

    pullback_offset = min(swing_range * 0.35, atr_15m * 0.60)
    if fvg_mid is not None:
        limit_entry = fvg_mid
    else:
        limit_entry = (price - pullback_offset) if is_buy else (price + pullback_offset)
        if is_buy and limit_entry < ema20_3m < price:
            limit_entry = (limit_entry + ema20_3m) / 2.0
            zone_desc = "3M EMA20 & OB Retest"
        elif (not is_buy) and limit_entry > ema20_3m > price:
            limit_entry = (limit_entry + ema20_3m) / 2.0
            zone_desc = "3M EMA20 & OB Retest"

    if is_buy:
        limit_entry = min(limit_entry, price)
    else:
        limit_entry = max(limit_entry, price)
    limit_entry = round(limit_entry, spec.decimals)

    # ATR-CAPPED SL (1.5x ATR ceiling prevents gambling-wide losses)
    struct_sl_dist = (limit_entry - swing_low) if is_buy else (swing_high - limit_entry)
    atr_sl_cap = atr_15m * 1.5
    min_sl = spec.min_sl_pts * spec.point_size
    max_sl = (spec.max_sl_pts * 0.85) * spec.point_size
    sl_dist = max(min_sl, min(max_sl, min(struct_sl_dist, atr_sl_cap) + spec.spread_pts * spec.point_size))

    if is_buy:
        sl = round(limit_entry - sl_dist, spec.decimals)
        tp1 = round(limit_entry + sl_dist * 2.0, spec.decimals)
        tp2 = round(limit_entry + sl_dist * 3.5, spec.decimals)
    else:
        sl = round(limit_entry + sl_dist, spec.decimals)
        tp1 = round(limit_entry - sl_dist * 2.0, spec.decimals)
        tp2 = round(limit_entry - sl_dist * 3.5, spec.decimals)

    return limit_entry, sl, tp1, tp2, zone_desc


# ---------------------------------------------------------------------------
# 10. SCORING ENGINE
# ---------------------------------------------------------------------------
def _score_live_asset(
    asset: str, df_1h: pd.DataFrame, df_15m: pd.DataFrame, df_3m: pd.DataFrame,
    meta: dict, feed_source: str
) -> MarketSnapshot:
    spec = ASSET_SPECS[asset]
    price = float(meta.get("regularMarketPrice") or df_3m["close"].iloc[-1])

    ema20_s = _calc_ema(df_1h["close"], 20)
    ema20 = float(ema20_s.iloc[-1])
    ema50 = float(_calc_ema(df_1h["close"], 50).iloc[-1])
    ema200 = float(_calc_ema(df_1h["close"], 200).iloc[-1]) if len(df_1h) >= 200 else float(_calc_ema(df_1h["close"], min(len(df_1h), 120)).iloc[-1])
    adx_1h = round(_calc_adx(df_1h, 14), 1)
    slope_bull = ema20 > float(ema20_s.iloc[-6])
    bias = "BUY" if (ema20 >= ema50 and price >= ema50) or (price > ema200 and slope_bull) else "SELL"
    is_buy = bias == "BUY"

    if is_buy:
        ema_pts = 20 if (price > ema20 > ema50 and ema50 >= ema200 * 0.998) else (15 if price > ema50 else (8 if price > ema200 else 0))
    else:
        ema_pts = 20 if (price < ema20 < ema50 and ema50 <= ema200 * 1.002) else (15 if price < ema50 else (8 if price < ema200 else 0))

    recent_1h = df_1h.tail(24)
    prior_1h = df_1h.iloc[-48:-24] if len(df_1h) >= 48 else recent_1h
    hh_hl = (recent_1h["high"].max() > prior_1h["high"].max()) and (recent_1h["low"].min() > prior_1h["low"].min())
    lh_ll = (recent_1h["high"].max() < prior_1h["high"].max()) and (recent_1h["low"].min() < prior_1h["low"].min())

    if is_buy:
        struct_pts = 15 if hh_hl else (10 if recent_1h["close"].iloc[-1] > prior_1h["close"].mean() else 4)
    else:
        struct_pts = 15 if lh_ll else (10 if recent_1h["close"].iloc[-1] < prior_1h["close"].mean() else 4)

    adx_pts = 15 if adx_1h >= 25 else (11 if adx_1h >= 18 else 6)
    if (is_buy and not slope_bull) or ((not is_buy) and slope_bull):
        adx_pts = max(0, adx_pts - 5)

    score_1h = ema_pts + struct_pts + adx_pts
    trend_word = "bullish uptrend" if is_buy else "bearish downtrend"
    detail_1h = "a " + trend_word + " with ADX at " + str(adx_1h)

    rsi_15m = round(float(_calc_rsi(df_15m["close"], 14).iloc[-1]), 1)
    ema20_15m = float(_calc_ema(df_15m["close"], 20).iloc[-1])
    atr_15m = float(_calc_atr(df_15m, 14).iloc[-1])
    zone_high = float(df_15m["high"].tail(24).max())
    zone_low = float(df_15m["low"].tail(24).min())

    if is_buy:
        dist_support_atr = (price - zone_low) / max(atr_15m, 1e-9)
        zone_pts = 15 if dist_support_atr <= 1.8 else (11 if abs(price - ema20_15m) <= 0.8 * atr_15m else 6)
        rsi_pts = 15 if (35 <= rsi_15m <= 58) else (10 if (58 < rsi_15m <= 66) else 4)
        zone_label = "15M Demand Support" if dist_support_atr <= 1.8 else "15M EMA20 Pullback"
    else:
        dist_resist_atr = (zone_high - price) / max(atr_15m, 1e-9)
        zone_pts = 15 if dist_resist_atr <= 1.8 else (11 if abs(price - ema20_15m) <= 0.8 * atr_15m else 6)
        rsi_pts = 15 if (42 <= rsi_15m <= 65) else (10 if (34 <= rsi_15m < 42) else 4)
        zone_label = "15M Supply Resistance" if dist_resist_atr <= 1.8 else "15M EMA20 Retest"

    score_15m = zone_pts + rsi_pts
    detail_15m = zone_label + " with RSI at " + str(rsi_15m)

    c1, c2, c3 = df_3m.iloc[-1], df_3m.iloc[-2], df_3m.iloc[-3]
    b1 = abs(float(c1["close"] - c1["open"]))
    r1 = max(float(c1["high"] - c1["low"]), 1e-9)
    lower_wick = min(float(c1["open"]), float(c1["close"])) - float(c1["low"])
    upper_wick = float(c1["high"]) - max(float(c1["open"]), float(c1["close"]))

    engulf_buy = (c2["close"] < c2["open"]) and (c1["close"] > c1["open"]) and (c1["close"] >= c2["open"])
    engulf_sell = (c2["close"] > c2["open"]) and (c1["close"] < c1["open"]) and (c1["close"] <= c2["open"])
    pin_buy = (lower_wick >= 1.8 * b1) and (c1["close"] >= c1["low"] + 0.6 * r1)
    pin_sell = (upper_wick >= 1.8 * b1) and (c1["close"] <= c1["high"] - 0.6 * r1)
    micro_break_buy = float(c1["close"]) > max(float(c2["high"]), float(c3["high"]))
    micro_break_sell = float(c1["close"]) < min(float(c2["low"]), float(c3["low"]))

    if is_buy:
        if engulf_buy:
            trig_pts, trig_lbl = 12, "Bullish Engulfing"
        elif pin_buy:
            trig_pts, trig_lbl = 10, "Bullish Pin Bar"
        elif micro_break_buy:
            trig_pts, trig_lbl = 9, "3M Breakout"
        elif c1["close"] > c1["open"]:
            trig_pts, trig_lbl = 6, "Bullish Momentum"
        else:
            trig_pts, trig_lbl = 2, "No 3M Trigger"
    else:
        if engulf_sell:
            trig_pts, trig_lbl = 12, "Bearish Engulfing"
        elif pin_sell:
            trig_pts, trig_lbl = 10, "Bearish Pin Bar"
        elif micro_break_sell:
            trig_pts, trig_lbl = 9, "3M Breakdown"
        elif c1["close"] < c1["open"]:
            trig_pts, trig_lbl = 6, "Bearish Momentum"
        else:
            trig_pts, trig_lbl = 2, "No 3M Trigger"

    mkt_state = str(meta.get("marketState", "REGULAR")).upper()
    liq_pts = 8 if mkt_state == "REGULAR" else (5 if asset != "DE30" else 3)
    score_3m = trig_pts + liq_pts
    detail_3m = trig_lbl

    limit_entry, sl, tp1, tp2, zone_desc = _compute_limit_trade_levels(spec, bias, price, df_3m, atr_15m)

    breakdown = TimeframeBreakdown(
        score_1h=score_1h, score_15m=score_15m, score_3m=score_3m,
        detail_1h=detail_1h, detail_15m=detail_15m, detail_3m=detail_3m,
        limit_zone_desc=zone_desc,
        subscores_1h=[("EMA Alignment", ema_pts, 20), ("Structure", struct_pts, 15), ("ADX", adx_pts, 15)],
        subscores_15m=[(zone_label, zone_pts, 15), ("RSI", rsi_pts, 15)],
        subscores_3m=[(trig_lbl, trig_pts, 12), ("Liquidity", liq_pts, 8)],
    )

    last_bar = df_3m.iloc[-1]
    now_utc = _now_utc_str()
    return MarketSnapshot(
        asset=asset, bias=bias, live_price=round(price, spec.decimals),
        limit_entry=limit_entry, stop_loss=sl, tp1=tp1, tp2=tp2,
        adx_1h=adx_1h, rsi_15m=rsi_15m, scoring=breakdown,
        timestamp_utc=now_utc, feed_source=feed_source, market_state=mkt_state,
        candle_high=float(last_bar["high"]), candle_low=float(last_bar["low"]),
        atr_15m=atr_15m,
    )


# ---------------------------------------------------------------------------
# 11. THREE-RUNNER FEED PIPELINE: TRADINGVIEW -> TWELVE DATA -> YAHOO
# ---------------------------------------------------------------------------
@st.cache_data(ttl=60, show_spinner=False)
def fetch_all_regulated_markets(api_key: str) -> Tuple[List[MarketSnapshot], List[str], str]:
    snapshots: List[MarketSnapshot] = []
    notes: List[str] = []
    primary_count = 0
    for asset, spec in ASSET_SPECS.items():
        loaded = False

        # RUNNER 1: TradingView (near real-time)
        try:
            df_1h = _fetch_tradingview_ohlcv(asset, 60, 220)
            df_15m = _fetch_tradingview_ohlcv(asset, 15, 96)
            df_3m = _fetch_tradingview_ohlcv(asset, 3, 180)
            if len(df_1h) >= 25 and len(df_15m) >= 20 and len(df_3m) >= 5:
                snapshots.append(_score_live_asset(asset, df_1h, df_15m, df_3m, {}, "TRADINGVIEW LIVE"))
                primary_count += 1
                loaded = True
            else:
                raise ValueError("Not enough TradingView bars")
        except Exception as exc:
            notes.append(asset + " TradingView fallback (" + str(exc) + ")")

        # RUNNER 2: Twelve Data
        if not loaded and api_key and spec.twelve_symbol:
            try:
                df_1h = _fetch_twelvedata_ohlcv(spec.twelve_symbol, "1h", 220, api_key)
                df_15m = _fetch_twelvedata_ohlcv(spec.twelve_symbol, "15min", 96, api_key)
                df_1m = _fetch_twelvedata_ohlcv(spec.twelve_symbol, "1min", 180, api_key)
                df_3m = df_1m.resample("3min").agg(
                    {"open": "first", "high": "max", "low": "min", "close": "last"}
                ).dropna()
                if len(df_1h) >= 25 and len(df_15m) >= 20 and len(df_3m) >= 5:
                    snapshots.append(_score_live_asset(asset, df_1h, df_15m, df_3m, {}, "TWELVE DATA LIVE"))
                    primary_count += 1
                    loaded = True
                else:
                    raise ValueError("Not enough Twelve Data bars")
            except Exception as exc:
                notes.append(asset + " Twelve Data fallback (" + str(exc) + ")")

        # RUNNER 3: Yahoo Finance (last resort)
        if not loaded:
            try:
                df_1h, meta = _fetch_yahoo_ohlcv(spec.yahoo_ticker, "1h", "1mo")
                df_15m, _ = _fetch_yahoo_ohlcv(spec.yahoo_ticker, "15m", "5d")
                df_5m, _ = _fetch_yahoo_ohlcv(spec.yahoo_ticker, "5m", "2d")
                df_3m = df_5m.resample("3min").agg(
                    {"open": "first", "high": "max", "low": "min", "close": "last"}
                ).dropna()
                if len(df_1h) < 25 or len(df_15m) < 20 or len(df_3m) < 5:
                    raise ValueError("Not enough Yahoo bars")
                snapshots.append(_score_live_asset(asset, df_1h, df_15m, df_3m, meta, "YAHOO LIVE"))
            except Exception as exc:
                notes.append(asset + " unavailable (" + str(exc) + ")")

    if primary_count >= 3:
        summary = "TRADINGVIEW + TWELVE DATA NEAR-REAL-TIME"
    elif primary_count > 0:
        summary = "HYBRID LIVE (" + str(primary_count) + " FAST FEEDS + YAHOO)"
    elif snapshots:
        summary = "YAHOO FEED (ADD TV OR TWELVE DATA KEY FOR SPEED)"
    else:
        summary = "OFFLINE DEMO FALLBACK"
    return snapshots, notes, summary


# ---------------------------------------------------------------------------
# 12. MOCK DATA
# ---------------------------------------------------------------------------
def get_mock_market_data(scan_tick: int = 0) -> List[MarketSnapshot]:
    now = _now_utc_str()
    step = scan_tick % 4
    xau_path = [(3612.65, 3614.20, 3611.10), (3609.20, 3611.80, 3608.90), (3626.40, 3626.80, 3621.10), (3644.80, 3645.20, 3638.00)]
    eur_path = [(1.06690, 1.06715, 1.06665), (1.06615, 1.06640, 1.06605), (1.06945, 1.06960, 1.06880), (1.07310, 1.07330, 1.07190)]
    de_path = [(26454.0, 26458.0, 26450.0), (26466.8, 26468.0, 26463.0), (26493.0, 26494.5, 26486.0), (26488.0, 26492.0, 26482.0)]
    xau_live, xau_hi, xau_lo = xau_path[step]
    eur_live, eur_hi, eur_lo = eur_path[step]
    de_live, de_hi, de_lo = de_path[step]
    oil_live = round(80.75 - scan_tick * 0.25, 2)
    gbp_live = 1.27720

    return [
        MarketSnapshot("XAUUSD", "BUY", xau_live, 3609.45, 3605.85, 3616.65, 3625.65, 28.4, 44.2,
            TimeframeBreakdown(50, 20, 15, "strong uptrend", "demand support", "bullish engulfing", "3M Bullish FVG",
                [("EMA", 20, 20), ("Structure", 15, 15), ("ADX", 15, 15)],
                [("Demand", 12, 15), ("RSI", 8, 15)],
                [("Engulfing", 10, 12), ("Liquidity", 5, 8)]),
            now, "DEMO MOCK", "REGULAR", candle_high=xau_hi, candle_low=xau_lo, atr_15m=15.0),
        MarketSnapshot("EUR/USD", "BUY", eur_live, 1.06625, 1.06545, 1.06785, 1.06985, 23.1, 46.8,
            TimeframeBreakdown(42, 22, 14, "uptrend above EMA50", "EMA20 support", "bullish pin bar", "3M EMA20 Retest",
                [("EMA", 20, 20), ("Structure", 12, 15), ("ADX", 10, 15)],
                [("EMA20 Zone", 13, 15), ("RSI", 9, 15)],
                [("Pin Bar", 9, 12), ("Liquidity", 5, 8)]),
            now, "DEMO MOCK", "REGULAR", candle_high=eur_hi, candle_low=eur_lo, atr_15m=0.0008),
        MarketSnapshot("DE30", "SELL", de_live, 26465.5, 26483.5, 26429.5, 26402.5, 24.6, 61.5,
            TimeframeBreakdown(40, 20, 14, "downtrend below EMA50", "supply resistance", "bearish engulfing", "3M Bearish FVG",
                [("EMA", 20, 20), ("Structure", 12, 15), ("ADX", 8, 15)],
                [("Supply", 12, 15), ("RSI", 8, 15)],
                [("Engulfing", 10, 12), ("Liquidity", 4, 8)]),
            now, "DEMO MOCK", "REGULAR", candle_high=de_hi, candle_low=de_lo, atr_15m=18.0),
        MarketSnapshot("USOIL", "SELL", oil_live, 81.02, 81.28, 80.50, 79.98, 22.8, 58.2,
            TimeframeBreakdown(36, 20, 15, "bearish below EMA50", "supply zone", "bearish breakdown", "3M Bearish FVG",
                [("EMA", 16, 20), ("Structure", 12, 15), ("ADX", 8, 15)],
                [("Supply", 11, 15), ("RSI", 9, 15)],
                [("Engulfing", 10, 12), ("Liquidity", 5, 8)]),
            now, "DEMO MOCK", "REGULAR", candle_high=oil_live + 0.08, candle_low=oil_live - 0.08, atr_15m=0.45),
        MarketSnapshot("GBP/USD", "BUY", gbp_live, 1.27640, 1.27500, 1.27920, 1.28200, 16.2, 50.4,
            TimeframeBreakdown(22, 16, 10, "choppy range", "mid-range", "no trigger", "No Alignment",
                [("EMA", 6, 20), ("Structure", 8, 15), ("ADX", 8, 15)],
                [("No Zone", 8, 15), ("RSI", 8, 15)],
                [("Indecisive", 6, 12), ("Liquidity", 4, 8)]),
            now, "DEMO MOCK", "REGULAR", candle_high=gbp_live + 0.00025, candle_low=gbp_live - 0.00025, atr_15m=0.0006),
    ]


# ---------------------------------------------------------------------------
# 13. AUDIO RATIONALE
# ---------------------------------------------------------------------------
def build_audio_rationale(snapshot: MarketSnapshot, risk: RiskCalculation) -> str:
    sc = snapshot.scoring
    if sc.all_3_tfs_aligned:
        return (
            "Here is your limit trade briefing for " + snapshot.asset + " (" + snapshot.order_type + "). "
            "1-hour: " + sc.detail_1h + " (" + str(sc.score_1h) + " points). "
            "15-minute: " + sc.detail_15m + " (" + str(sc.score_15m) + " points). "
            "3-minute: " + sc.detail_3m + " (" + str(sc.score_3m) + " points). "
            "Total: " + str(sc.total_score) + ". "
            "Limit entry at " + _fmt(snapshot.limit_entry, snapshot.spec.decimals) + ". "
            "Stop loss at " + _fmt(snapshot.stop_loss, snapshot.spec.decimals) + ". "
            "TP1 at " + _fmt(snapshot.tp1, snapshot.spec.decimals) + ". "
            "TP2 at " + _fmt(snapshot.tp2, snapshot.spec.decimals) + ". "
            "Risk is " + format(risk.actual_risk_pct * 100, ".2f") + " percent of capital, strictly within the 2 percent limit."
        )
    return (
        "Standing aside on " + snapshot.asset + " right now. "
        "Score: " + str(sc.total_score) + " (" + sc.alignment_summary + "). "
        "No limit order until all three timeframes align at 70 points or higher."
    )


# ---------------------------------------------------------------------------
# 14. RED-ONLY CSS
# ---------------------------------------------------------------------------
def _stretch_kwargs(func) -> dict:
    return {"width": "stretch"} if "width" in inspect.signature(func).parameters else {"use_container_width": True}


def inject_red_terminal_css() -> None:
    st.markdown("""<style>
:root { --bg:#0B0D10;--card:#13161C;--red:#DC2626;--red-hi:#EF4444;--text:#F8FAFC;--muted:#94A3B8; }
.stApp{background-color:var(--bg)!important;color:var(--text)!important;}
.block-container{max-width:780px!important;padding:1.1rem .9rem 3.5rem!important;}
#MainMenu,footer{visibility:hidden;}
header[data-testid="stHeader"]{background:rgba(11,13,16,0.88)!important;}
button[kind="primary"],button[data-testid="baseButton-primary"]{background:linear-gradient(135deg,#DC2626,#B91C1C)!important;color:#FFF!important;border:1px solid #EF4444!important;border-radius:10px!important;font-weight:700!important;}
button[kind="primary"]:hover{background:linear-gradient(135deg,#EF4444,#DC2626)!important;border-color:#FCA5A5!important;}
button[kind="secondary"],button[data-testid="baseButton-secondary"]{background:#161A22!important;color:#F8FAFC!important;border:1px solid rgba(220,38,38,.55)!important;border-radius:10px!important;font-weight:600!important;}
button[kind="secondary"]:hover{border-color:#EF4444!important;background:rgba(220,38,38,.16)!important;}
button[data-baseweb="tab"]{color:#94A3B8!important;font-weight:600!important;}
button[data-baseweb="tab"][aria-selected="true"]{color:#EF4444!important;}
div[data-baseweb="tab-highlight"]{background-color:#DC2626!important;height:3px!important;}
div[data-baseweb="input"]>div,div[data-baseweb="select"]>div,div[data-baseweb="textarea"]>div,div[data-testid="stExpander"]{background-color:#13161C!important;border-color:#2B313E!important;color:#F8FAFC!important;border-radius:10px!important;}
.disclaimer-banner{background:linear-gradient(90deg,rgba(185,28,28,.25),rgba(19,22,28,.96));border:1px solid #DC2626;border-left:5px solid #EF4444;border-radius:12px;padding:.85rem 1rem;margin-bottom:.95rem;}
.disclaimer-icon{background:#DC2626;color:#FFF;font-size:.72rem;font-weight:800;padding:.25rem .5rem;border-radius:6px;margin-right:.5rem;}
.disclaimer-text{color:#FEE2E2;font-size:.9rem;font-weight:600;}
.hero-header{background:linear-gradient(160deg,#151922,#0E1015);border:1px solid #262C37;border-top:3px solid #DC2626;border-radius:14px;padding:1.05rem 1.1rem;margin-bottom:.9rem;}
.hero-eyebrow{color:#EF4444;font-size:.72rem;font-weight:800;letter-spacing:.11em;text-transform:uppercase;}
.hero-title{color:#F8FAFC;font-size:1.44rem;font-weight:800;margin:.15rem 0 0;}
.hero-sub{color:#94A3B8;font-size:.84rem;margin-top:.3rem;}
.sniper-banner{background:rgba(220,38,38,.12);border:1px solid #EF4444;border-left:5px solid #EF4444;border-radius:11px;padding:.68rem .9rem;margin:.5rem 0 .85rem;font-size:.82rem;color:#FEE2E2;}
.kpi-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:.58rem;margin-bottom:.95rem;}
@media(min-width:640px){.kpi-grid{grid-template-columns:repeat(4,1fr);}}
.kpi-tile{background:#13161C;border:1px solid #262C37;border-left:3px solid #DC2626;border-radius:11px;padding:.7rem .8rem;}
.kpi-label{color:#94A3B8;font-size:.69rem;font-weight:700;text-transform:uppercase;}
.kpi-value{color:#F8FAFC;font-size:1.12rem;font-weight:800;margin-top:.16rem;}
.kpi-sub{color:#FCA5A5;font-size:.72rem;margin-top:.1rem;}
.signal-card{background:linear-gradient(165deg,#161A23,#11141B);border:1px solid rgba(220,38,38,.55);border-left:5px solid #DC2626;border-radius:14px;padding:.96rem 1rem;margin-bottom:.6rem;}
.signal-card-selected{border:1.5px solid #EF4444;border-left:6px solid #EF4444;}
.card-top{display:flex;justify-content:space-between;flex-wrap:wrap;gap:.5rem;margin-bottom:.7rem;}
.asset-title{color:#FFF;font-size:1.24rem;font-weight:800;}
.asset-meta{color:#94A3B8;font-size:.73rem;margin-top:.12rem;}
.badges{display:flex;gap:.36rem;flex-wrap:wrap;}
.badge-buy{background:#DC2626;color:#FFF;border:1px solid #EF4444;font-size:.75rem;font-weight:800;padding:.24rem .62rem;border-radius:999px;}
.badge-sell{background:#231215;color:#FCA5A5;border:1.5px solid #EF4444;font-size:.75rem;font-weight:800;padding:.24rem .62rem;border-radius:999px;}
.score-pill{background:rgba(220,38,38,.16);color:#FECACA;border:1px solid rgba(239,68,68,.5);font-size:.74rem;font-weight:800;padding:.24rem .6rem;border-radius:999px;}
.sniper-status-bar{background:rgba(220,38,38,.12);border:1px dashed rgba(239,68,68,.6);border-radius:9px;padding:.46rem .68rem;margin-bottom:.7rem;font-size:.75rem;color:#FECACA;display:flex;justify-content:space-between;flex-wrap:wrap;gap:.35rem;}
.price-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:.5rem;margin-bottom:.78rem;}
.price-cell{background:#0E1117;border:1px solid #252B36;border-radius:10px;padding:.58rem .7rem;}
.price-cell-sl{border-color:rgba(220,38,38,.55);background:rgba(220,38,38,.08);}
.price-label{color:#94A3B8;font-size:.68rem;font-weight:700;text-transform:uppercase;}
.price-val{color:#F8FAFC;font-family:ui-monospace,Menlo,monospace;font-size:1.04rem;font-weight:800;margin-top:.14rem;}
.price-note{color:#FCA5A5;font-size:.71rem;margin-top:.12rem;}
.price-muted{color:#94A3B8;font-size:.71rem;margin-top:.12rem;}
.conf-head{display:flex;justify-content:space-between;font-size:.73rem;color:#CBD5E1;margin-bottom:.26rem;}
.conf-track{width:100%;height:8px;background:#232833;border-radius:999px;overflow:hidden;}
.conf-fill{height:100%;background:linear-gradient(90deg,#991B1B,#DC2626,#EF4444);}
.chips{display:flex;gap:.36rem;flex-wrap:wrap;margin-top:.6rem;}
.chip{background:#1B202A;border:1px solid #2C3342;color:#E2E8F0;font-size:.71rem;font-weight:600;padding:.2rem .5rem;border-radius:7px;}
.chip span{color:#F87171;font-weight:800;}
.trade-card{background:#13161C;border:1px solid #282F3C;border-left:4px solid #DC2626;border-radius:12px;padding:.85rem .95rem;margin-bottom:.65rem;}
.trade-card-closed{border-left-color:#6B7280;opacity:.92;}
.tick-row{display:flex;gap:.4rem;flex-wrap:wrap;margin:.55rem 0;}
.tick-box{font-size:.73rem;font-weight:800;padding:.24rem .58rem;border-radius:7px;border:1px solid #2E3545;background:#181C24;color:#94A3B8;}
.tick-hit-red{background:#DC2626;border-color:#EF4444;color:#FFF;}
.tick-hit-sl{background:#2D1215;border-color:#EF4444;color:#FCA5A5;}
.formula-card{background:#12151C;border:1px solid rgba(220,38,38,.45);border-left:4px solid #DC2626;border-radius:11px;padding:.82rem .95rem;margin-bottom:.85rem;}
.formula-title{color:#EF4444;font-size:.72rem;font-weight:800;text-transform:uppercase;margin-bottom:.28rem;}
.formula-code{color:#F8FAFC;font-family:ui-monospace,Menlo,monospace;font-size:.89rem;font-weight:700;word-break:break-word;}
.formula-sub{color:#94A3B8;font-size:.78rem;margin-top:.3rem;}
.alert-red{background:rgba(220,38,38,.11);border:1px solid rgba(239,68,68,.48);border-left:4px solid #EF4444;border-radius:10px;padding:.74rem .9rem;color:#FEE2E2;font-size:.84rem;margin:.6rem 0;}
.alert-neutral{background:#141820;border:1px solid #2A303D;border-left:4px solid #991B1B;border-radius:10px;padding:.74rem .9rem;color:#CBD5E1;font-size:.83rem;margin:.6rem 0;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 15. UI RENDERING
# ---------------------------------------------------------------------------
def render_signal_card(snap, risk, is_selected, tracked_trade, lock_reason):
    spec, sc = snap.spec, snap.scoring
    sel_cls = " signal-card-selected" if is_selected else ""
    badge_cls = "badge-buy" if snap.bias == "BUY" else "badge-sell"
    arrow = "BUY LIMIT" if snap.bias == "BUY" else "SELL LIMIT"
    signal_time = snap.timestamp_utc
    sl_note = "<= 2% Risk ($" + format(risk.actual_dollar_risk, ",.2f") + ")"

    if tracked_trade:
        tp1_t = "[TP1 HIT]" if tracked_trade.get("tp1_hit") else "[TP1 WAIT]"
        tp2_t = "[TP2 HIT]" if tracked_trade.get("tp2_hit") else "[TP2 WAIT]"
        status_banner = (
            '<div class="sniper-status-bar"><span>LOCKED: <strong>' + html.escape(lock_reason)
            + '</strong></span><span>' + tp1_t + " | " + tp2_t + '</span></div>'
        )
    else:
        status_banner = (
            '<div class="sniper-status-bar"><span><strong>3-TF Limit:</strong> '
            + html.escape(snap.limit_proximity_label()) + '</span><span>R:R <strong>1:'
            + format(snap.rr_tp1, ".1f") + " / 1:" + format(snap.rr_tp2, ".1f") + '</strong></span></div>'
        )

    st.markdown(
        '<div class="signal-card' + sel_cls + '">'
        '<div class="card-top"><div><div class="asset-title">' + html.escape(snap.asset) + '</div>'
        '<div class="asset-meta">' + html.escape(spec.category) + " | " + html.escape(snap.feed_source)
        + " | Generated: " + html.escape(signal_time) + '</div></div>'
        '<div class="badges"><span class="' + badge_cls + '">' + arrow + '</span>'
        '<span class="score-pill">SCORE ' + str(sc.total_score) + ' / 100</span></div></div>'
        + status_banner
        + '<div class="price-grid">'
        '<div class="price-cell"><div class="price-label">' + snap.order_type + ' Entry</div>'
        '<div class="price-val">' + _fmt(snap.limit_entry, spec.decimals) + '</div>'
        '<div class="price-muted">Live: ' + _fmt(snap.live_price, spec.decimals) + " | " + html.escape(sc.limit_zone_desc) + '</div></div>'
        '<div class="price-cell price-cell-sl"><div class="price-label">Stop Loss</div>'
        '<div class="price-val">' + _fmt(snap.stop_loss, spec.decimals) + '</div>'
        '<div class="price-note">' + html.escape(sl_note) + " | " + str(snap.sl_distance_points) + " " + spec.point_label + '</div></div>'
        '<div class="price-cell"><div class="price-label">Take Profit 1 (TP1)</div>'
        '<div class="price-val">' + _fmt(snap.tp1, spec.decimals) + '</div>'
        '<div class="price-muted">' + format(snap.rr_tp1, ".1f") + 'R</div></div>'
        '<div class="price-cell"><div class="price-label">Take Profit 2 (TP2)</div>'
        '<div class="price-val">' + _fmt(snap.tp2, spec.decimals) + '</div>'
        '<div class="price-muted">' + format(snap.rr_tp2, ".1f") + 'R</div></div>'
        '</div>'
        '<div class="conf-head"><span>3-Timeframe Score</span>'
        '<strong>' + str(sc.total_score) + '% (Gate >= ' + str(get_brain_gate(snap.asset)) + ')</strong></div>'
        '<div class="conf-track"><div class="conf-fill" style="width:' + str(sc.total_score) + '%;"></div></div>'
        '<div class="chips">'
        '<div class="chip">1H: <span>' + str(sc.score_1h) + "/50</span></div>"
        '<div class="chip">15M: <span>' + str(sc.score_15m) + "/30</span></div>"
        '<div class="chip">3M: <span>' + str(sc.score_3m) + "/20</span></div>"
        '<div class="chip">Size: <span>' + format(risk.safe_position_size, ".2f") + " " + html.escape(spec.lot_label) + '</span></div>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def render_trade_record_card(t_dict, idx):
    spec = ASSET_SPECS[t_dict["asset"]]
    status = t_dict.get("status", "ACTIVE")
    closed_cls = " trade-card-closed" if status not in ("PENDING LIMIT", "ACTIVE") else ""
    bias_cls = "badge-buy" if t_dict["bias"] == "BUY" else "badge-sell"
    fill_cls = "tick-box tick-hit-red" if t_dict.get("limit_filled") else "tick-box"
    fill_txt = "[FILLED]" if t_dict.get("limit_filled") else "[PENDING]"
    tp1_cls = "tick-box tick-hit-red" if t_dict.get("tp1_hit") else "tick-box"
    tp1_txt = "[TP1 HIT]" if t_dict.get("tp1_hit") else "[TP1]"
    tp2_cls = "tick-box tick-hit-red" if t_dict.get("tp2_hit") else "tick-box"
    tp2_txt = "[TP2 HIT]" if t_dict.get("tp2_hit") else "[TP2]"
    sl_cls = "tick-box tick-hit-sl" if t_dict.get("sl_hit") else "tick-box"
    sl_txt = "[SL HIT]" if t_dict.get("sl_hit") else "[SL SAFE]"
    created_time = t_dict.get("created_at_utc", "")

    st.markdown(
        '<div class="trade-card' + closed_cls + '">'
        '<div class="card-top"><div><div class="asset-title" style="font-size:1.08rem;">' + html.escape(t_dict["asset"])
        + " #" + str(idx) + '</div>'
        '<div class="asset-meta">' + html.escape(t_dict.get("feed_source", ""))
        + " | Generated: " + html.escape(created_time)
        + " | Score " + str(t_dict.get("confidence_score", 0)) + "/100</div></div>"
        '<div class="badges"><span class="' + bias_cls + '">' + html.escape(t_dict.get("order_type", "")) + '</span>'
        '<span class="score-pill">' + html.escape(status) + '</span></div></div>'
        '<div class="tick-row">'
        '<span class="' + fill_cls + '">' + fill_txt + '</span>'
        '<span class="' + tp1_cls + '">' + tp1_txt + '</span>'
        '<span class="' + tp2_cls + '">' + tp2_txt + '</span>'
        '<span class="' + sl_cls + '">' + sl_txt + '</span></div>'
        '<div class="chips">'
        '<div class="chip">Limit: <span>' + _fmt(float(t_dict["limit_entry"]), spec.decimals) + '</span></div>'
        '<div class="chip">SL: <span>' + _fmt(float(t_dict["stop_loss"]), spec.decimals) + '</span></div>'
        '<div class="chip">TP1: <span>' + _fmt(float(t_dict["tp1"]), spec.decimals) + '</span></div>'
        '<div class="chip">TP2: <span>' + _fmt(float(t_dict["tp2"]), spec.decimals) + '</span></div>'
        '<div class="chip">Size: <span>' + format(float(t_dict["safe_lot_size"]), ".2f")
        + " ($" + format(float(t_dict["risk_usd"]), ",.2f") + " risk)</span></div>"
        '</div></div>',
        unsafe_allow_html=True,
    )


def render_audio_player(script_text):
    safe_json = json.dumps(script_text)
    player_html = (
        '<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">'
        '<button id="pBtn" style="background:linear-gradient(135deg,#DC2626,#B91C1C);color:#fff;border:1px solid #EF4444;border-radius:9px;padding:8px 14px;font-size:13px;font-weight:700;cursor:pointer;">Play Briefing</button>'
        '<button id="sBtn" style="background:#161A22;color:#FCA5A5;border:1px solid rgba(239,68,68,0.5);border-radius:9px;padding:8px 12px;font-size:13px;font-weight:600;cursor:pointer;">Stop</button>'
        '<span id="vStat" style="color:#94A3B8;font-size:12px;">Tap play for voice</span></div>'
        '<script>(function(){var txt=' + safe_json + ';var st=document.getElementById("vStat");'
        'if(!("speechSynthesis" in window)){st.textContent="Voice unavailable";return;}'
        'document.getElementById("pBtn").onclick=function(){window.speechSynthesis.cancel();'
        'var u=new SpeechSynthesisUtterance(txt);u.rate=0.98;'
        'u.onstart=function(){st.textContent="Playing...";};'
        'u.onend=function(){st.textContent="Done.";};'
        'window.speechSynthesis.speak(u);};'
        'document.getElementById("sBtn").onclick=function(){window.speechSynthesis.cancel();st.textContent="Stopped.";};})();</script>'
    )
    components.html(player_html, height=54)


def build_scanner_dataframe(snapshots, capital, risk_pct, journal, cooldown_min):
    rows = []
    for s in snapshots:
        r = calculate_position_size(capital, s.sl_distance_points, s.spec.default_point_value, risk_pct, s.tp1_distance_price, s.tp2_distance_price)
        eligible, lock_msg, _ = check_pair_signal_eligibility(s.asset, journal, cooldown_min)
        if not s.scoring.all_3_tfs_aligned:
            gate = "WAIT (3-TF)"
        elif not eligible:
            gate = "TRACKING" if "LOCKED" in lock_msg else "COOLDOWN"
        else:
            gate = "LIMIT ACTIVE"
        rows.append({
            "Asset": s.asset,
            "Feed": s.feed_source,
            "Order": s.order_type,
            "Live": _fmt(s.live_price, s.spec.decimals),
            "Limit": _fmt(s.limit_entry, s.spec.decimals),
            "1H": s.scoring.score_1h,
            "15M": s.scoring.score_15m,
            "3M": s.scoring.score_3m,
            "Score": s.scoring.total_score,
            "Brain Gate": get_brain_gate(s.asset),
            "Status": gate,
            "Safe Size": format(r.safe_position_size, ".2f"),
            "Generated": s.timestamp_utc,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 16. MAIN APP
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Adaptive Signal Desk", page_icon="*", layout="centered", initial_sidebar_state="collapsed")
    inject_red_terminal_css()
    journal = load_trade_journal()
    secret_key = _get_secret_api_key()
    session_key = str(st.session_state.get("td_api_key_input", "")).strip()
    active_api_key = secret_key or session_key
    live_snaps, live_notes, feed_banner = fetch_all_regulated_markets(active_api_key)
    using_live = len(live_snaps) > 0

    if "data_mode" not in st.session_state:
        st.session_state["data_mode"] = "Live Regulated Feed" if using_live else "Demo Mock Mode"

    if st.session_state["data_mode"] == "Live Regulated Feed" and using_live:
        active_dataset = live_snaps
    else:
        active_dataset = get_mock_market_data(st.session_state.get("scan_tick", 0))

    snaps_map = {s.asset: s for s in active_dataset}

    defaults = {
        "cooldown_minutes": 15, "scan_tick": 0, "account_capital": 10000.0,
        "risk_pct": 2.0, "category_filter": "All Regulated",
        "selected_asset": active_dataset[0].asset if active_dataset else "EUR/USD",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    cooldown_min = int(st.session_state["cooldown_minutes"])
    capital = float(st.session_state["account_capital"])
    risk_dec = min(float(st.session_state["risk_pct"]) / 100.0, MAX_RISK_PCT)

    # NEWS BLACKOUT + ADAPTIVE BRAIN GATE
    news_blackout, news_msg = check_news_blackout(active_api_key)
    if news_blackout:
        newly_logged = []
        sync_and_learn(journal, snaps_map)
        save_trade_journal(journal)
    else:
        newly_logged = auto_register_new_limit_trades(journal, active_dataset, capital, risk_dec, cooldown_min)

    # Disclaimer
    st.markdown(
        '<div class="disclaimer-banner"><span class="disclaimer-icon">NOTICE</span>'
        '<span class="disclaimer-text">' + html.escape(DISCLAIMER_TEXT) + '</span></div>',
        unsafe_allow_html=True,
    )

    # News status banner
    if news_blackout:
        st.markdown('<div class="alert-red"><strong>' + html.escape(news_msg) + '</strong></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert-neutral">' + html.escape(news_msg) + '</div>', unsafe_allow_html=True)

    # Hero
    mode_eyebrow = feed_banner if st.session_state["data_mode"] == "Live Regulated Feed" else "DEMO MOCK MODE"
    st.markdown(
        '<div class="hero-header"><div class="hero-eyebrow">' + html.escape(mode_eyebrow) + '</div>'
        '<h1 class="hero-title">Adaptive Signal Desk</h1>'
        '<div class="hero-sub">3-TF Limits | TradingView + News Brain | ATR-Capped SL | <= 2% Risk</div></div>',
        unsafe_allow_html=True,
    )

    # Action bar
    c1, c2 = st.columns([1, 1])
    with c1:
        btn_txt = "Step Mock Price" if st.session_state["data_mode"] == "Demo Mock Mode" else "Scan Limits"
        if st.button(btn_txt, type="primary", key="btn_scan", **_stretch_kwargs(st.button)):
            if st.session_state["data_mode"] == "Live Regulated Feed":
                fetch_all_regulated_markets.clear()
            st.session_state["scan_tick"] += 1
            st.rerun()
    with c2:
        cats = ["All Regulated", "Major Forex", "Commodities", "Indices"]
        st.session_state["category_filter"] = st.selectbox(
            "Filter", cats, index=cats.index(st.session_state["category_filter"]),
            label_visibility="collapsed", key="sel_cat",
        )

    # Settings
    with st.expander("Settings (Capital, Risk, API Keys)", expanded=False):
        k1, k2 = st.columns(2)
        with k1:
            st.session_state["account_capital"] = st.number_input(
                "Account Capital ($)", min_value=100.0, max_value=10000000.0,
                value=float(st.session_state["account_capital"]), step=500.0, key="in_cap",
            )
        with k2:
            st.session_state["risk_pct"] = st.slider(
                "Risk % (max 2.00)", min_value=0.25, max_value=2.00,
                value=float(st.session_state["risk_pct"]), step=0.25, key="sl_risk",
            )
        m1, m2 = st.columns(2)
        with m1:
            modes = ["Live Regulated Feed", "Demo Mock Mode"]
            sel_mode = st.selectbox("Data Mode", modes, index=modes.index(st.session_state["data_mode"]), key="sel_mode")
            if sel_mode != st.session_state["data_mode"]:
                st.session_state["data_mode"] = sel_mode
                st.rerun()
        with m2:
            st.session_state["cooldown_minutes"] = st.selectbox("Cooldown (min)", [5, 15, 30, 60], index=1, key="sel_cd")
        st.markdown("---")
        if not secret_key:
            st.text_input("Twelve Data API Key (free)", type="password", key="td_api_key_input")
        st.caption("TradingView login goes in Streamlit Secrets as TV_USERNAME and TV_PASSWORD.")

    if live_notes and st.session_state["data_mode"] == "Live Regulated Feed":
        with st.expander("Feed Status Notes (" + str(len(live_notes)) + ")", expanded=False):
            for n in live_notes:
                st.write("- " + n)

    # Metrics
    cat = st.session_state["category_filter"]
    filtered = [s for s in active_dataset if cat == "All Regulated" or s.spec.category == cat]
    qualified_snaps = sorted(
        [s for s in filtered if s.scoring.all_3_tfs_aligned and s.scoring.total_score >= get_brain_gate(s.asset)],
        key=lambda x: x.scoring.total_score, reverse=True,
    )
    blocked_snaps = [s for s in filtered if not s.scoring.all_3_tfs_aligned or s.scoring.total_score < get_brain_gate(s.asset)]
    trades_list = journal.get("trades", [])
    open_trades = [t for t in trades_list if t.get("status") in ("PENDING LIMIT", "ACTIVE")]
    tp1_hits = sum(1 for t in trades_list if t.get("tp1_hit"))
    tp2_hits = sum(1 for t in trades_list if t.get("tp2_hit"))
    sl_hits = sum(1 for t in trades_list if t.get("sl_hit"))

    st.markdown(
        '<div class="kpi-grid">'
        '<div class="kpi-tile"><div class="kpi-label">Setups</div><div class="kpi-value">'
        + str(len(qualified_snaps)) + "/" + str(len(filtered)) + '</div><div class="kpi-sub">Open: ' + str(len(open_trades)) + " / 3</div></div>"
        '<div class="kpi-tile"><div class="kpi-label">Results</div><div class="kpi-value">TP1:' + str(tp1_hits) + " TP2:" + str(tp2_hits)
        + '</div><div class="kpi-sub">SL: ' + str(sl_hits) + " | Total: " + str(len(trades_list)) + '</div></div>'
        '<div class="kpi-tile"><div class="kpi-label">Risk Cap</div><div class="kpi-value">'
        + format(risk_dec * 100, ".2f") + '%</div><div class="kpi-sub">Max $' + format(capital * risk_dec, ",.2f") + ' / trade</div></div>'
        '<div class="kpi-tile"><div class="kpi-label">News</div><div class="kpi-value">'
        + ("BLOCKED" if news_blackout else "CLEAR") + '</div><div class="kpi-sub">Adaptive Brain Active</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    tab_sig, tab_trk, tab_brain, tab_mat = st.tabs(["Signals", "Tracker", "Brain", "Matrix"])

    # SIGNALS TAB
    with tab_sig:
        st.caption("Last Scan: " + (active_dataset[0].timestamp_utc if active_dataset else "n/a") + " | Limit trades ONLY")
        if newly_logged:
            names = ", ".join(t.asset + " (" + t.order_type + ")" for t in newly_logged)
            st.markdown('<div class="alert-red"><strong>New Limit Trade(s) Logged:</strong> ' + html.escape(names) + '</div>', unsafe_allow_html=True)
        if not qualified_snaps:
            reason = "News blackout active" if news_blackout else "No setups meeting the adaptive gate"
            st.markdown('<div class="alert-neutral"><strong>' + reason + '.</strong> Check the Brain tab for per-asset gates.</div>', unsafe_allow_html=True)
        for snap in qualified_snaps:
            r = calculate_position_size(capital, snap.sl_distance_points, snap.spec.default_point_value, risk_dec, snap.tp1_distance_price, snap.tp2_distance_price)
            _, lock_msg, tracked = check_pair_signal_eligibility(snap.asset, journal, cooldown_min)
            render_signal_card(snap, r, snap.asset == st.session_state.get("selected_asset"), tracked, lock_msg)

        if qualified_snaps:
            sel = qualified_snaps[0]
            sel_r = calculate_position_size(capital, sel.sl_distance_points, sel.spec.default_point_value, risk_dec, sel.tp1_distance_price, sel.tp2_distance_price)
            rat = build_audio_rationale(sel, sel_r)
            st.markdown("---")
            st.subheader("Rationale - " + sel.asset)
            st.text_area("Audio-Style Script", value=rat, height=175)
            render_audio_player(rat)

        if blocked_snaps:
            st.markdown("---")
            st.markdown("##### Filtered Out (Below Gate or Misaligned)")
            for b in blocked_snaps:
                st.markdown(
                    '<div class="alert-neutral"><strong>' + html.escape(b.asset) + '</strong> (' + html.escape(b.feed_source)
                    + ') | Score <strong>' + str(b.scoring.total_score) + '/100</strong> (Gate: ' + str(get_brain_gate(b.asset))
                    + ') - <em>' + html.escape(b.scoring.alignment_summary) + '</em></div>',
                    unsafe_allow_html=True,
                )

    # TRACKER TAB
    with tab_trk:
        st.subheader("Trade Tracker & Anti-Spam Journal")
        if not trades_list:
            st.markdown('<div class="alert-neutral"><strong>No trades logged yet.</strong></div>', unsafe_allow_html=True)
        else:
            st.markdown("##### Open & Pending")
            for i, t in enumerate(reversed(trades_list)):
                if t.get("status") in ("PENDING LIMIT", "ACTIVE"):
                    render_trade_record_card(t, len(trades_list) - i)
            st.markdown("##### Resolved History")
            for i, t in enumerate(reversed(trades_list)):
                if t.get("status") not in ("PENDING LIMIT", "ACTIVE"):
                    render_trade_record_card(t, len(trades_list) - i)
        col_a, col_b = st.columns(2)
        with col_a:
            if open_trades:
                open_ids = [t["asset"] + " (" + t["status"] + ")" for t in open_trades]
                pick = st.selectbox("Close Trade", range(len(open_trades)), format_func=lambda x: open_ids[x], key="sel_close")
                if st.button("Close Selected", key="btn_close", **_stretch_kwargs(st.button)):
                    open_trades[pick]["status"] = "CLOSED MANUAL"
                    open_trades[pick]["closed_at_utc"] = _now_utc_str()
                    open_trades[pick]["closed_ts"] = time.time()
                    save_trade_journal(journal)
                    st.rerun()
        with col_b:
            if st.button("Reset Journal", key="btn_reset", **_stretch_kwargs(st.button)):
                save_trade_journal({"trades": [], "scan_count": 0})
                st.rerun()

    # BRAIN TAB
    with tab_brain:
        st.subheader("Adaptive Brain Status")
        mem = load_brain_memory()
        st.markdown("##### Per-Asset Gates (base 70, rises after losses, eases after wins)")
        for asset in ASSET_SPECS:
            gate = get_brain_gate(asset)
            st.write(asset + " - current gate: " + str(gate) + "/100")
        st.markdown("---")
        st.markdown("##### Session Performance")
        sessions = mem.get("sessions", {})
        if sessions:
            for asset, sess_data in sessions.items():
                for sess_name, stats in sess_data.items():
                    st.write(asset + " in " + sess_name + ": " + str(stats.get("wins", 0)) + " wins, " + str(stats.get("losses", 0)) + " losses")
        else:
            st.write("No session data yet. Complete trades to build memory.")
        st.markdown("---")
        st.markdown("##### Recent Faults")
        faults = mem.get("faults", [])
        if faults:
            for f in reversed(faults[-10:]):
                st.write(f.get("asset", "") + " - " + f.get("fault", "") + " at " + f.get("ts", ""))
        else:
            st.write("No faults recorded yet.")

    # MATRIX TAB
    with tab_mat:
        st.subheader("3-TF Scanner Matrix")
        matrix_df = build_scanner_dataframe(active_dataset, capital, risk_dec, journal, cooldown_min)
        st.dataframe(matrix_df, hide_index=True, **_stretch_kwargs(st.dataframe))
        st.markdown("---")
        st.subheader("Regulated Market Guardrail")
        test_sym = st.text_input("Test ticker", value="XAUUSD", key="guardrail_input")
        ok, verdict = validate_regulated_market(test_sym)
        if ok:
            st.markdown('<div class="formula-card"><div class="formula-code">' + html.escape(verdict) + '</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="alert-red"><strong>Rejected:</strong> ' + html.escape(verdict) + '</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
