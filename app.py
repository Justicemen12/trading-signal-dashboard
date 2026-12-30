"""
Regulated Market Trading Signal Dashboard - Limit-Only 3-TF Engine + Trade Tracker
Markets : Major Forex (EUR/USD, GBP/USD), Commodities (XAUUSD, USOIL), Indices (DE30)
Feeds   : Free Twelve Data API (Real Spot FX, Spot XAU/USD, Spot WTI/USD)
        + Yahoo Finance live regulated fallback (incl. Xetra DE30 ^GDAXI)
        + Interactive Demo Mock mode
Scoring : 1H Macro Trend (50) + 15M Momentum/Zone (30) + 3M Entry Trigger (20) = 100
Rules   : - Signals ONLY when ALL 3 timeframes align AND Total Score >= 70
        - Generates LIMIT TRADES ONLY (BUY LIMIT / SELL LIMIT at 3M FVG/OB)
        - Tracks every generated trade per pair (Limit Fill -> TP1 / TP2 / SL)
        - Strict Anti-Spam Lock per pair while a trade is open + post-close cooldown
Risk    : Hard-capped Stop Loss <= 2.00% of Total Account Capital
        - ATR-Capped SL to prevent unrecoverable gambling-like losses
        - Auto-rejects trades where safe lot size rounds to 0.00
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

# -----------------------------------------------------------------------------
# 1. CORE CONSTANTS & REGULATED MARKET WHITELIST (NO SYNTHETIC / NO OTC)
# -----------------------------------------------------------------------------
MAX_RISK_PCT = 0.02
MIN_SIGNAL_SCORE = 70
WEIGHT_1H_MAX, WEIGHT_15M_MAX, WEIGHT_3M_MAX = 50, 30, 20
MIN_1H_ALIGN, MIN_15M_ALIGN, MIN_3M_ALIGN = 25, 15, 10
PENDING_LIMIT_EXPIRY_SEC = 4 * 3600
DISCLAIMER_TEXT = "For educational purposes on regulated markets only. No synthetic/OTC pairs."
JOURNAL_FILE = Path(__file__).with_name("trade_journal.json")

FORBIDDEN_KEYWORDS = (
    "OTC ", "SYNTHETIC ", "VOLATILITY ", "BOOM ", "CRASH ",
    "STEP INDEX ", "JUMP ", "R_10 ", "R_25 ", "R_50 ", "R_75 ", "R_100 ", "DERIV ", "BINARY ",
)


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
        "Twelve Data real-time interbank FX matches MT5 tightly (typically within 0.5-2 pips).",
    ),
    "GBP/USD": AssetSpec(
        "GBP/USD", "Major Forex", "Regulated Interbank FX", "GBP/USD", "GBPUSD=X",
        5, "pips", 0.0001, 10.0, "Standard Lots", 0.9, 14.0, 50.0, 2.0,
        "Twelve Data real-time interbank FX matches MT5 tightly (typically within 0.5-3 pips).",
    ),
    "XAUUSD": AssetSpec(
        "XAUUSD", "Commodities", "Spot Gold / CME Regulated", "XAU/USD", "GC=F",
        2, "pts ($1)", 1.0, 100.0, "Standard Lots (100 oz)", 0.25, 5.0, 26.0, 0.8,
        "With Twelve Data API, XAUUSD streams real Spot Gold (XAU/USD) matching MT5 closely; fallback uses COMEX Gold Futures (GC=F).",
    ),
    "USOIL": AssetSpec(
        "USOIL", "Commodities", "Spot WTI / NYMEX Regulated", "WTI/USD", "CL=F",
        2, "ticks ($0.01)", 0.01, 10.0, "Standard Lots (1,000 bbl)", 3.0, 28.0, 130.0, 3.0,
        "With Twelve Data API, USOIL streams real Spot WTI Crude (WTI/USD); fallback uses NYMEX WTI Futures (CL=F).",
    ),
    "DE30": AssetSpec(
        "DE30", "Indices", "Xetra / Frankfurt Regulated DAX", None, "^GDAXI",
        1, "index pts", 1.0, 25.0, "Contracts", 1.2, 22.0, 100.0, 2.5,
        "Streams regulated Xetra Cash DAX (^GDAXI) - cash session pauses overnight while some MT5 CFDs quote futures-adjusted prices.",
    ),
}


def validate_regulated_market(symbol: str) -> Tuple[bool, str]:
    """Approves ONLY real, regulated markets; blocks all synthetic/OTC symbols."""
    cleaned = symbol.strip().upper()
    if not cleaned:
        return False, "Enter a ticker symbol to validate."
    for bad in FORBIDDEN_KEYWORDS:
        if bad in cleaned:
            return False, f"BLOCKED: '{cleaned}' matches restricted synthetic/OTC category ('{bad}')."
    if cleaned not in ASSET_SPECS:
        return False, f"BLOCKED: '{cleaned}' is not in the approved regulated whitelist ({', '.join(ASSET_SPECS)})."
    spec = ASSET_SPECS[cleaned]
    return True, f"APPROVED: {spec.symbol} ({spec.category} - {spec.venue})."


# -----------------------------------------------------------------------------
# 2. DATA MODELS: 3-TF SCORING, LIMIT TRADES & PERSISTENT TRADE TRACKER
# -----------------------------------------------------------------------------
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
        """Mandatory 3-timeframe confluence check before ANY limit trade is generated."""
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
            missing.append(f"1H ({self.score_1h}/{WEIGHT_1H_MAX} < {MIN_1H_ALIGN})")
        if self.score_15m < MIN_15M_ALIGN:
            missing.append(f"15M ({self.score_15m}/{WEIGHT_15M_MAX} < {MIN_15M_ALIGN})")
        if self.score_3m < MIN_3M_ALIGN:
            missing.append(f"3M ({self.score_3m}/{WEIGHT_3M_MAX} < {MIN_3M_ALIGN})")
        if not missing and self.total_score < MIN_SIGNAL_SCORE:
            return f"Total score {self.total_score}/100 below 70 gate"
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
            return f"AT LIMIT ZONE (within {dist:g} {self.spec.point_label})"
        return f"LIMIT PENDING ({dist:g} {self.spec.point_label} from live price)"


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
    """
    Strict Position Size Formula:
    Position Size = (Capital * 0.02) / (SL Distance * Asset Point Value)
    Hard-caps risk at 2.00% and floors lot size to 0.01 so actual risk NEVER exceeds 2%.
    """
    capped_risk = min(max(float(risk_pct), 0.0005), MAX_RISK_PCT)
    safe_cap = max(0.0, float(capital))
    max_risk_usd = safe_cap * capped_risk
    denom = float(sl_distance_points) * float(asset_point_value)
    rr1 = (tp1_distance_price / sl_distance_points) if (tp1_distance_price and sl_distance_points > 0) else 0.0
    rr2 = (tp2_distance_price / sl_distance_points) if (tp2_distance_price and sl_distance_points > 0) else 0.0

    if safe_cap <= 0 or sl_distance_points <= 0 or asset_point_value <= 0:
        return RiskCalculation(
            safe_cap, capped_risk, max_risk_usd, max(0.0, sl_distance_points), max(0.0, asset_point_value),
            0.0, 0.0, 0.0, 0.0, rr1, rr2, 0.0, 0.0,
            "Enter positive Capital, SL Distance, and Point Value.", False,
            "All inputs (Capital, SL Distance, Asset Point Value) must be greater than zero.",
        )

    exact = (safe_cap * capped_risk) / denom
    safe_size = math.floor(exact * 100.0) / 100.0
    actual_usd = safe_size * denom
    actual_pct = actual_usd / safe_cap if safe_cap > 0 else 0.0

    factor_lbl = "0.02" if abs(capped_risk - 0.02) < 1e-9 else f"{capped_risk:.4f}"
    expr = (
        f"Position Size = (${safe_cap:,.2f} x {factor_lbl}) / ({sl_distance_points:.2f} x ${asset_point_value:,.2f}) "
        f"= ${max_risk_usd:,.2f} / ${denom:,.2f} = {exact:.4f} -> {safe_size:.2f} lots (floored for <= 2% cap)"
    )
    warn = (
        "Exact lot size is below 0.01 at this contract point value. To stay strictly <= 2% risk, "
        "do not round up - adjust capital, tighten SL, or match your broker's micro-contract point value."
        if (safe_size == 0.0 and exact > 0.0) else ""
    )
    return RiskCalculation(
        safe_cap, capped_risk, max_risk_usd, sl_distance_points, asset_point_value,
        exact, safe_size, actual_usd, actual_pct, rr1, rr2,
        safe_size * sl_distance_points * rr1 * asset_point_value,
        safe_size * sl_distance_points * rr2 * asset_point_value,
        expr, True, warn,
    )


# -----------------------------------------------------------------------------
# 3. PERSISTENT PER-PAIR TRADE TRACKER & ANTI-SPAM ENGINE
# -----------------------------------------------------------------------------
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
    """Loads persistent trade journal from local JSON file with safe fallback."""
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
    """Persists trade journal to session_state and local JSON file."""
    st.session_state["trade_journal"] = journal
    try:
        JOURNAL_FILE.write_text(json.dumps(journal, indent=2), encoding="utf-8")
    except Exception:
        pass


def create_trade_from_snapshot(snap: MarketSnapshot, capital: float, risk_dec: float) -> Optional[TradeRecord]:
    """Creates a tracked Limit Trade record from a verified 3-TF aligned snapshot."""
    r = calculate_position_size(
        capital, snap.sl_distance_points, snap.spec.default_point_value,
        risk_dec, snap.tp1_distance_price, snap.tp2_distance_price,
    )
    # RECOVERABILITY GATE: Reject if position size is below minimum viable lot
    if r.safe_position_size <= 0.0:
        return None

    now_ts = time.time()
    now_str = _now_utc_str()
    at_zone = snap.distance_to_limit_pts() <= snap.spec.sniper_buffer_pts * 1.25

    return TradeRecord(
        trade_id=f"{snap.asset.replace('/', '')}-{int(now_ts)}",
        asset=snap.asset,
        bias=snap.bias,
        order_type=snap.order_type,
        feed_source=snap.feed_source,
        created_at_utc=now_str,
        created_ts=now_ts,
        limit_entry=snap.limit_entry,
        stop_loss=snap.stop_loss,
        tp1=snap.tp1,
        tp2=snap.tp2,
        confidence_score=snap.scoring.total_score,
        score_1h=snap.scoring.score_1h,
        score_15m=snap.scoring.score_15m,
        score_3m=snap.scoring.score_3m,
        capital_base=capital,
        safe_lot_size=r.safe_position_size,
        risk_usd=r.actual_dollar_risk,
        rr_tp1=snap.rr_tp1,
        rr_tp2=snap.rr_tp2,
        limit_filled=at_zone,
        filled_at_utc=now_str if at_zone else "",
        status="ACTIVE" if at_zone else "PENDING LIMIT",
    )


def evaluate_trade_against_market(trade: TradeRecord, snap: MarketSnapshot) -> bool:
    """
    Monitors an open trade against fresh live candle extremes (or live price tick)
    and ticks Limit Fill, TP1, TP2, SL, or Expiry automatically.
    Returns True if any state changed.
    """
    if not trade.is_open:
        return False
    changed = False
    now_str = _now_utc_str()
    now_ts = time.time()
    live = snap.live_price
    hi = max(live, snap.candle_high) if snap.candle_high is not None else live
    lo = min(live, snap.candle_low) if snap.candle_low is not None else live
    is_buy = trade.bias == "BUY"

    # Stage 1: Pending Limit Fill Check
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

    # Stage 2: Active Trade TP1 / TP2 / SL Check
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


def sync_journal_with_markets(
    journal: Dict[str, object], snaps_map: Dict[str, MarketSnapshot]
) -> int:
    """Evaluates all open trades in the journal against latest market snapshots."""
    updates = 0
    for t_dict in journal.get("trades", []):
        asset = t_dict.get("asset", "")
        if asset not in snaps_map:
            continue
        trade = TradeRecord(**t_dict)
        if evaluate_trade_against_market(trade, snaps_map[asset]):
            t_dict.update(asdict(trade))
            updates += 1
    return updates


def check_pair_signal_eligibility(
    asset: str, journal: Dict[str, object], cooldown_minutes: int
) -> Tuple[bool, str, Optional[dict]]:
    """
    Anti-spam per-pair lock:
    1) Blocks duplicate signals if pair has ANY open trade (PENDING LIMIT or ACTIVE).
    2) Enforces post-close cooldown after TP2 / SL / Expiry to prevent rapid re-spamming.
    """
    trades = journal.get( sl_distance_points) if (tp1_distance_price and sl_distance_points > 0) else 0.0
    rr2 = (tp2_distance_price / sl_distance_points) if (tp2_distance_price and sl_distance_points > 0) else 0.0

    if safe_cap <= 0 or sl_distance_points <= 0 or asset_point_value <= 0:
        return RiskCalculation(
            safe_cap, capped_risk, max_risk_usd, max(0.0, sl_distance_points), max(0.0, asset_point_value),
            0.0, 0.0, 0.0, 0.0, rr1, rr2, 0.0, 0.0,
            "Enter positive Capital, SL Distance, and Point Value.", False,
            "All inputs (Capital, SL Distance, Asset Point Value) must be greater than zero.",
        )

    exact = (safe_cap * capped_risk) / denom
    safe_size = math.floor(exact * 100.0) / 100.0
    actual_usd = safe_size * denom
    actual_pct = actual_usd / safe_cap if safe_cap > 0 else 0.0

    factor_lbl = "0.02" if abs(capped_risk - 0.02) < 1e-9 else f"{capped_risk:.4f}"
    expr = (
        f"Position Size = (${safe_cap:,.2f} x {factor_lbl}) / ({sl_distance_points:.2f} x ${asset_point_value:,.2f}) "
        f"= ${max_risk_usd:,.2f} / ${denom:,.2f} = {exact:.4f} -> {safe_size:.2f} lots (floored for <= 2% cap)"
    )
    warn = (
        "Exact lot size is below 0.01 at this contract point value. To stay strictly <= 2% risk, "
        "do not round up - adjust capital, tighten SL, or match your broker's micro-contract point value."
        if (safe_size == 0.0 and exact > 0.0) else ""
    )
    return RiskCalculation(
        safe_cap, capped_risk, max_risk_usd, sl_distance_points, asset_point_value,
        exact, safe_size, actual_usd, actual_pct, rr1, rr2,
        safe_size * sl_distance_points * rr1 * asset_point_value,
        safe_size * sl_distance_points * rr2 * asset_point_value,
        expr, True, warn,
    )


# -----------------------------------------------------------------------------
# 3. PERSISTENT PER-PAIR TRADE TRACKER & ANTI-SPAM ENGINE
# -----------------------------------------------------------------------------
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
    """Loads persistent trade journal from local JSON file with safe fallback."""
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
    """Persists trade journal to session_state and local JSON file."""
    st.session_state["trade_journal"] = journal
    try:
        JOURNAL_FILE.write_text(json.dumps(journal, indent=2), encoding="utf-8")
    except Exception:
        pass


def create_trade_from_snapshot(snap: MarketSnapshot, capital: float, risk_dec: float) -> Optional[TradeRecord]:
    """Creates a tracked Limit Trade record from a verified 3-TF aligned snapshot."""
    r = calculate_position_size(
        capital, snap.sl_distance_points, snap.spec.default_point_value,
        risk_dec, snap.tp1_distance_price, snap.tp2_distance_price,
    )
    # RECOVERABILITY GATE: Reject if position size is below minimum viable lot
    if r.safe_position_size <= 0.0:
        return None

    now_ts = time.time()
    now_str = _now_utc_str()
    at_zone = snap.distance_to_limit_pts() <= snap.spec.sniper_buffer_pts * 1.25

    return TradeRecord(
        trade_id=f"{snap.asset.replace('/', '')}-{int(now_ts)}",
        asset=snap.asset,
        bias=snap.bias,
        order_type=snap.order_type,
        feed_source=snap.feed_source,
        created_at_utc=now_str,
        created_ts=now_ts,
        limit_entry=snap.limit_entry,
        stop_loss=snap.stop_loss,
        tp1=snap.tp1,
        tp2=snap.tp2,
        confidence_score=snap.scoring.total_score,
        score_1h=snap.scoring.score_1h,
        score_15m=snap.scoring.score_15m,
        score_3m=snap.scoring.score_3m,
        capital_base=capital,
        safe_lot_size=r.safe_position_size,
        risk_usd=r.actual_dollar_risk,
        rr_tp1=snap.rr_tp1,
        rr_tp2=snap.rr_tp2,
        limit_filled=at_zone,
        filled_at_utc=now_str if at_zone else "",
        status="ACTIVE" if at_zone else "PENDING LIMIT",
    )


def evaluate_trade_against_market(trade: TradeRecord, snap: MarketSnapshot) -> bool:
    """
    Monitors an open trade against fresh live candle extremes (or live price tick)
    and ticks Limit Fill, TP1, TP2, SL, or Expiry automatically.
    Returns True if any state changed.
    """
    if not trade.is_open:
        return False
    changed = False
    now_str = _now_utc_str()
    now_ts = time.time()
    live = snap.live_price
    hi = max(live, snap.candle_high) if snap.candle_high is not None else live
    lo = min(live, snap.candle_low) if snap.candle_low is not None else live
    is_buy = trade.bias == "BUY"

    # Stage 1: Pending Limit Fill Check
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

    # Stage 2: Active Trade TP1 / TP2 / SL Check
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


def sync_journal_with_markets(
    journal: Dict[str, object], snaps_map: Dict[str, MarketSnapshot]
) -> int:
    """Evaluates all open trades in the journal against latest market snapshots."""
    updates = 0
    for t_dict in journal.get("trades", []):
        asset = t_dict.get("asset", "")
        if asset not in snaps_map:
            continue
        trade = TradeRecord(**t_dict)
        if evaluate_trade_against_market(trade, snaps_map[asset]):
            t_dict.update(asdict(trade))
            updates += 1
    return updates


def check_pair_signal_eligibility(
    asset: str, journal: Dict[str, object], cooldown_minutes: int
) -> Tuple[bool, str, Optional[dict]]:
    """
    Anti-spam per-pair lock:
    1) Blocks duplicate signals if pair has ANY open trade (PENDING LIMIT or ACTIVE).
    2) Enforces post-close cooldown after TP2 / SL / Expiry to prevent rapid re-spamming.
    """
    trades = journal.get( sl_distance_points) if (tp1_distance_price and sl_distance_points > 0) else 0.0
    rr2 = (tp2_distance_price / sl_distance_points) if (tp2_distance_price and sl_distance_points > 0) else 0.0

    if safe_cap <= 0 or sl_distance_points <= 0 or asset_point_value <= 0:
        return RiskCalculation(
            safe_cap, capped_risk, max_risk_usd, max(0.0, sl_distance_points), max(0.0, asset_point_value),
            0.0, 0.0, 0.0, 0.0, rr1, rr2, 0.0, 0.0,
            "Enter positive Capital, SL Distance, and Point Value.", False,
            "All inputs (Capital, SL Distance, Asset Point Value) must be greater than zero.",
        )

    exact = (safe_cap * capped_risk) / denom
    safe_size = math.floor(exact * 100.0) / 100.0
    actual_usd = safe_size * denom
    actual_pct = actual_usd / safe_cap if safe_cap > 0 else 0.0

    factor_lbl = "0.02" if abs(capped_risk - 0.02) < 1e-9 else f"{capped_risk:.4f}"
    expr = (
        f"Position Size = (${safe_cap:,.2f} x {factor_lbl}) / ({sl_distance_points:.2f} x ${asset_point_value:,.2f}) "
        f"= ${max_risk_usd:,.2f} / ${denom:,.2f} = {exact:.4f} -> {safe_size:.2f} lots (floored for <= 2% cap)"
    )
    warn = (
        "Exact lot size is below 0.01 at this contract point value. To stay strictly <= 2% risk, "
        "do not round up - adjust capital, tighten SL, or match your broker's micro-contract point value."
        if (safe_size == 0.0 and exact > 0.0) else ""
    )
    return RiskCalculation(
        safe_cap, capped_risk, max_risk_usd, sl_distance_points, asset_point_value,
        exact, safe_size, actual_usd, actual_pct, rr1, rr2,
        safe_size * sl_distance_points * rr1 * asset_point_value,
        safe_size * sl_distance_points * rr2 * asset_point_value,
        expr, True, warn,
    )


# -----------------------------------------------------------------------------
# 3. PERSISTENT PER-PAIR TRADE TRACKER & ANTI-SPAM ENGINE
# -----------------------------------------------------------------------------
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
    """Loads persistent trade journal from local JSON file with safe fallback."""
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
    """Persists trade journal to session_state and local JSON file."""
    st.session_state["trade_journal"] = journal
    try:
        JOURNAL_FILE.write_text(json.dumps(journal, indent=2), encoding="utf-8")
    except Exception:
        pass


def create_trade_from_snapshot(snap: MarketSnapshot, capital: float, risk_dec: float) -> Optional[TradeRecord]:
    """Creates a tracked Limit Trade record from a verified 3-TF aligned snapshot."""
    r = calculate_position_size(
        capital, snap.sl_distance_points, snap.spec.default_point_value,
        risk_dec, snap.tp1_distance_price, snap.tp2_distance_price,
    )
    # RECOVERABILITY GATE: Reject if position size is below minimum viable lot
    if r.safe_position_size <= 0.0:
        return None

    now_ts = time.time()
    now_str = _now_utc_str()
    at_zone = snap.distance_to_limit_pts() <= snap.spec.sniper_buffer_pts * 1.25

    return TradeRecord(
        trade_id=f"{snap.asset.replace('/', '')}-{int(now_ts)}",
        asset=snap.asset,
        bias=snap.bias,
        order_type=snap.order_type,
        feed_source=snap.feed_source,
        created_at_utc=now_str,
        created_ts=now_ts,
        limit_entry=snap.limit_entry,
        stop_loss=snap.stop_loss,
        tp1=snap.tp1,
        tp2=snap.tp2,
        confidence_score=snap.scoring.total_score,
        score_1h=snap.scoring.score_1h,
        score_15m=snap.scoring.score_15m,
        score_3m=snap.scoring.score_3m,
        capital_base=capital,
        safe_lot_size=r.safe_position_size,
        risk_usd=r.actual_dollar_risk,
        rr_tp1=snap.rr_tp1,
        rr_tp2=snap.rr_tp2,
        limit_filled=at_zone,
        filled_at_utc=now_str if at_zone else "",
        status="ACTIVE" if at_zone else "PENDING LIMIT",
    )


def evaluate_trade_against_market(trade: TradeRecord, snap: MarketSnapshot) -> bool:
    """
    Monitors an open trade against fresh live candle extremes (or live price tick)
    and ticks Limit Fill, TP1, TP2, SL, or Expiry automatically.
    Returns True if any state changed.
    """
    if not trade.is_open:
        return False
    changed = False
    now_str = _now_utc_str()
    now_ts = time.time()
    live = snap.live_price
    hi = max(live, snap.candle_high) if snap.candle_high is not None else live
    lo = min(live, snap.candle_low) if snap.candle_low is not None else live
    is_buy = trade.bias == "BUY"

    # Stage 1: Pending Limit Fill Check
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

    # Stage 2: Active Trade TP1 / TP2 / SL Check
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


def sync_journal_with_markets(
    journal: Dict[str, object], snaps_map: Dict[str, MarketSnapshot]
) -> int:
    """Evaluates all open trades in the journal against latest market snapshots."""
    updates = 0
    for t_dict in journal.get("trades", []):
        asset = t_dict.get("asset", "")
        if asset not in snaps_map:
            continue
        trade = TradeRecord(**t_dict)
        if evaluate_trade_against_market(trade, snaps_map[asset]):
            t_dict.update(asdict(trade))
            updates += 1
    return updates


def check_pair_signal_eligibility(
    asset: str, journal: Dict[str, object], cooldown_minutes: int
) -> Tuple[bool, str, Optional[dict]]:
    """
    Anti-spam per-pair lock:
    1) Blocks duplicate signals if pair has ANY open trade (PENDING LIMIT or ACTIVE).
    2) Enforces post-close cooldown after TP2 / SL / Expiry to prevent rapid re-spamming.
    """
    trades = journal.get(p1_distance_price / sl_distance_points) if (tp1_distance_price and sl_distance_points > 0) else 0.0
    rr2 = (tp2_distance_price / sl_distance_points) if (tp2_distance_price and sl_distance_points > 0) else 0.0

    if safe_cap <= 0 or sl_distance_points <= 0 or asset_point_value <= 0:
        return RiskCalculation(
            safe_cap, capped_risk, max_risk_usd, max(0.0, sl_distance_points), max(0.0, asset_point_value),
            0.0, 0.0, 0.0, 0.0, rr1, rr2, 0.0, 0.0,
            "Enter positive Capital, SL Distance, and Point Value.", False,
            "All inputs (Capital, SL Distance, Asset Point Value) must be greater than zero.",
        )

    exact = (safe_cap * capped_risk) / denom
    safe_size = math.floor(exact * 100.0) / 100.0
    actual_usd = safe_size * denom
    actual_pct = actual_usd / safe_cap if safe_cap > 0 else 0.0

    factor_lbl = "0.02" if abs(capped_risk - 0.02) < 1e-9 else f"{capped_risk:.4f}"
    expr = (
        f"Position Size = (${safe_cap:,.2f} × {factor_lbl}) / ({sl_distance_points:.2f} × ${asset_point_value:,.2f}) "
        f"= ${max_risk_usd:,.2f} / ${denom:,.2f} = {exact:.4f} → {safe_size:.2f} lots (floored for ≤ 2% cap)"
    )
    warn = (
        "Exact lot size is below 0.01 at this contract point value. To stay strictly ≤ 2% risk, "
        "do not round up — adjust capital, tighten SL, or match your broker's micro-contract point value."
        if (safe_size == 0.0 and exact > 0.0) else ""
    )
    return RiskCalculation(
        safe_cap, capped_risk, max_risk_usd, sl_distance_points, asset_point_value,
        exact, safe_size, actual_usd, actual_pct, rr1, rr2,
        safe_size * sl_distance_points * rr1 * asset_point_value,
        safe_size * sl_distance_points * rr2 * asset_point_value,
        expr, True, warn,
    )


# -----------------------------------------------------------------------------
# 3. PERSISTENT PER-PAIR TRADE TRACKER & ANTI-SPAM ENGINE
# -----------------------------------------------------------------------------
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
    """Loads persistent trade journal from local JSON file with safe fallback."""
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
    """Persists trade journal to session_state and local JSON file."""
    st.session_state["trade_journal"] = journal
    try:
        JOURNAL_FILE.write_text(json.dumps(journal, indent=2), encoding="utf-8")
    except Exception:
        pass


def create_trade_from_snapshot(snap: MarketSnapshot, capital: float, risk_dec: float) -> Optional[TradeRecord]:
    """Creates a tracked Limit Trade record from a verified 3-TF aligned snapshot."""
    r = calculate_position_size(
        capital, snap.sl_distance_points, snap.spec.default_point_value,
        risk_dec, snap.tp1_distance_price, snap.tp2_distance_price,
    )
    # RECOVERABILITY GATE: Reject if position size is below minimum viable lot
    if r.safe_position_size <= 0.0:
        return None

    now_ts = time.time()
    now_str = _now_utc_str()
    at_zone = snap.distance_to_limit_pts() <= snap.spec.sniper_buffer_pts * 1.25

    return TradeRecord(
        trade_id=f"{snap.asset.replace('/', '')}-{int(now_ts)}",
        asset=snap.asset,
        bias=snap.bias,
        order_type=snap.order_type,
        feed_source=snap.feed_source,
        created_at_utc=now_str,
        created_ts=now_ts,
        limit_entry=snap.limit_entry,
        stop_loss=snap.stop_loss,
        tp1=snap.tp1,
        tp2=snap.tp2,
        confidence_score=snap.scoring.total_score,
        score_1h=snap.scoring.score_1h,
        score_15m=snap.scoring.score_15m,
        score_3m=snap.scoring.score_3m,
        capital_base=capital,
        safe_lot_size=r.safe_position_size,
        risk_usd=r.actual_dollar_risk,
        rr_tp1=snap.rr_tp1,
        rr_tp2=snap.rr_tp2,
        limit_filled=at_zone,
        filled_at_utc=now_str if at_zone else "",
        status="ACTIVE" if at_zone else "PENDING LIMIT",
    )


def evaluate_trade_against_market(trade: TradeRecord, snap: MarketSnapshot) -> bool:
    """
    Monitors an open trade against fresh live candle extremes (or live price tick)
    and ticks Limit Fill, TP1 ✓, TP2 ✓, SL ✕, or Expiry automatically.
    Returns True if any state changed.
    """
    if not trade.is_open:
        return False
    changed = False
    now_str = _now_utc_str()
    now_ts = time.time()
    live = snap.live_price
    hi = max(live, snap.candle_high) if snap.candle_high is not None else live
    lo = min(live, snap.candle_low) if snap.candle_low is not None else live
    is_buy = trade.bias == "BUY"

    # Stage 1: Pending Limit Fill Check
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

    # Stage 2: Active Trade TP1 ✓ / TP2 ✓ / SL ✕ Check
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


def sync_journal_with_markets(
    journal: Dict[str, object], snaps_map: Dict[str, MarketSnapshot]
) -> int:
    """Evaluates all open trades in the journal against latest market snapshots."""
    updates = 0
    for t_dict in journal.get("trades", []):
        asset = t_dict.get("asset", "")
        if asset not in snaps_map:
            continue
        trade = TradeRecord(**t_dict)
        if evaluate_trade_against_market(trade, snaps_map[asset]):
            t_dict.update(asdict(trade))
            updates += 1
    return updates


def check_pair_signal_eligibility(
    asset: str, journal: Dict[str, object], cooldown_minutes: int
) -> Tuple[bool, str, Optional[dict]]:
    """
    Anti-spam per-pair lock:
    1) Blocks duplicate signals if pair has ANY open trade (PENDING LIMIT or ACTIVE).
    2) Enforces post-close cooldown after TP2 / SL / Expiry to prevent rapid re-spamming.
    "onservative post-release
    return 3         # Normal


# -----------------------------------------------------------------------------
# 3. ADAPTIVE BRAIN: NEWS, FAULT LEARNING & SESSION PATTERNS
# -----------------------------------------------------------------------------
def _get_current_session(fomc_phase: str = FOMCPhase.NORMAL) -> str:
    if fomc_phase != FOMCPhase.NORMAL:
        return "FOMC_SESSION"
    hour = datetime.now(timezone.utc).hour
    for name, (start, end) in SESSION_WINDOWS.items():
        if start <= hour < end:
            return name
    return "OFF_SESSION"


def load_adaptive_memory() -> Dict:
    try:
        if ADAPTIVE_MEMORY_FILE.exists():
            return json.loads(ADAPTIVE_MEMORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {
        "asset_thresholds": {},
        "session_stats": {},
        "fault_history": [],
        "last_news_check_ts": 0,
    }


def save_adaptive_memory(mem: Dict) -> None:
    try:
        ADAPTIVE_MEMORY_FILE.write_text(json.dumps(mem, indent=2), encoding="utf-8")
    except Exception:
        pass


def get_adaptive_threshold(asset: str, mem: Dict, fomc_phase: str = FOMCPhase.NORMAL) -> int:
    base = mem.get("asset_thresholds", {}).get(asset, BASE_MIN_SIGNAL_SCORE)
    adj = get_fomc_gate_adjustment(fomc_phase)
    return max(50, min(95, base + adj))


def classify_fault(trade: Dict, snap: Optional[MarketSnapshot], fomc_phase: str) -> str:
    if snap is None:
        return "UNKNOWN"
    atr = getattr(snap, 'atr_15m', 0)
    adx = snap.adx_1h
    session = _get_current_session(fomc_phase)

    if fomc_phase != FOMCPhase.NORMAL:
        return "FOMC_VOLATILITY"

    if atr > 0 and snap.candle_high and snap.candle_low:
        candle_range = snap.candle_high - snap.candle_low
        if candle_range > atr * 3:
            return "NEWS_SPIKE"
    if adx < 18:
        return "CHOPPY_MARKET"
    stats = mem.get("session_stats", {}).get(trade.get("asset", ""), {}).get(session, {})
    if stats.get("losses", 0) > stats.get("wins", 0) + 2:
        return "BAD_SESSION"
    return "STRUCTURAL_BREAKDOWN"


def update_brain_on_loss(trade: Dict, snap: Optional[MarketSnapshot], mem: Dict, fomc_phase: str) -> str:
    fault = classify_fault(trade, snap, fomc_phase)
    asset = trade.get("asset", "")
    mem.setdefault("fault_history", []).append({"ts": _now_utc_str(), "asset": asset, "fault": fault})
    mem["fault_history"] = mem["fault_history"][-50:]
    current_thresh = mem.get("asset_thresholds", {}).get(asset, BASE_MIN_SIGNAL_SCORE)
    recent_faults = sum(1 for f in mem["fault_history"][-10:] if f["asset"] == asset)
    new_thresh = min(90, current_thresh + (recent_faults * 2))
    mem.setdefault("asset_thresholds", {})[asset] = new_thresh
    session = _get_current_session(fomc_phase)
    mem.setdefault("session_stats", {}).setdefault(asset, {}).setdefault(session, {"wins": 0, "losses": 0})
    mem["session_stats"][asset][session]["losses"] += 1
    save_adaptive_memory(mem)
    fault_labels = {
        "FOMC_VOLATILITY": "FOMC-phase volatility caused stop-out (review phase timing)",
        "NEWS_SPIKE": "High-impact news spike caused excessive volatility",
        "CHOPPY_MARKET": "Low-trend environment (ADX < 18) produced false breakout",
        "BAD_SESSION": f"Historically weak session ({session}) for {asset}",
        "STRUCTURAL_BREAKDOWN": "Market structure invalidated the setup",
        "UNKNOWN": "Unable to classify fault — review manually",
    }
    return fault_labels.get(fault, fault)


def update_brain_on_win(trade: Dict, mem: Dict, fomc_phase: str) -> None:
    asset = trade.get("asset", "")
    session = _get_current_session(fomc_phase)
    current_thresh = mem.get("asset_thresholds", {}).get(asset, BASE_MIN_SIGNAL_SCORE)
    new_thresh = max(BASE_MIN_SIGNAL_SCORE, current_thresh - 1)
    mem.setdefault("asset_thresholds", {})[asset] = new_thresh
    mem.setdefault("session_stats", {}).setdefault(asset, {}).setdefault(session, {"wins": 0, "losses": 0})
    mem["session_stats"][asset][session]["wins"] += 1
    save_adaptive_memory(mem)


def check_news_blackout(api_key: str, fomc_phase: str) -> Tuple[bool, str]:
    """Generic news blackout — SKIPPED during FOMC phases (FOMC has its own handler)."""
    if fomc_phase != FOMCPhase.NORMAL:
        return False, "FOMC engine active — generic news blackout deferred"
    if not api_key:
        return False, "No API key — news check disabled"
    try:
        url = (
            f"https://api.twelvedata.com/economic_calendar?"
            f"apikey={urllib.parse.quote(api_key)}&country=US,EU,GB,JP,AU,CAD,CHF,NZ"
            f"&importance=high&limit=10"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "events" not in data:
            return False, "News feed empty"
        now = datetime.now(timezone.utc)
        for event in data["events"]:
            title = event.get("title", "").upper()
            if "FOMC" in title or "FEDERAL FUNDS RATE" in title:
                continue  # Handled by FOMC engine
            evt_time = _parse_fomc_datetime(event.get("date", ""))
            if evt_time is None:
                continue
            delta = (evt_time - now).total_seconds()
            if -NEWS_BLACKOUT_MINUTES * 60 < delta < NEWS_BLACKOUT_MINUTES * 60:
                mins_until = int(delta / 60)
                direction = "in" if mins_until >= 0 else "ago"
                return True, f"⚠️ HIGH IMPACT: {event.get('title', 'Event')} {abs(mins_until)}m {direction}"
        return False, "✅ No high-impact news in next 60 minutes"
    except Exception as exc:
        return False, f"News check failed ({exc})"


def get_session_bias(asset: str, mem: Dict, fomc_phase: str) -> Tuple[int, str]:
    session = _get_current_session(fomc_phase)
    stats = mem.get("session_stats", {}).get(asset, {}).get(session, {})
    wins = stats.get("wins", 0)
    losses = stats.get("losses", 0)
    total = wins + losses
    if total < 3:
        return 0, f"{session}: Insufficient history ({total} trades)"
    win_rate = wins / total
    if win_rate >= 0.6:
        bonus = min(5, int((win_rate - 0.5) * 20))
        return bonus, f"{session}: Strong ({win_rate:.0%} win rate → +{bonus} pts)"
    elif win_rate <= 0.35:
        penalty = min(8, int((0.5 - win_rate) * 20))
        return -penalty, f"{session}: Weak ({win_rate:.0%} win rate → −{penalty} pts)"
    return 0, f"{session}: Neutral ({win_rate:.0%} win rate)"


# -----------------------------------------------------------------------------
# 4. DATA MODELS
# -----------------------------------------------------------------------------
@dataclass
class TimeframeBreakdown:
    score_1h: int; score_15m: int; score_3m: int
    detail_1h: str; detail_15m: str; detail_3m: str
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
        )

    @property
    def alignment_summary(self) -> str:
        missing = []
        if self.score_1h < MIN_1H_ALIGN:
            missing.append(f"1H ({self.score_1h}/{WEIGHT_1H_MAX} < {MIN_1H_ALIGN})")
        if self.score_15m < MIN_15M_ALIGN:
            missing.append(f"15M ({self.score_15m}/{WEIGHT_15M_MAX} < {MIN_15M_ALIGN})")
        if self.score_3m < MIN_3M_ALIGN:
            missing.append(f"3M ({self.score_3m}/{WEIGHT_3M_MAX} < {MIN_3M_ALIGN})")
        if missing:
            return "Awaiting TF alignment: " + " · ".join(missing)
        return "ALL 3 TIMEFRAMES ALIGNED"


@dataclass
class MarketSnapshot:
    asset: str; bias: str; live_price: float; limit_entry: float
    stop_loss: float; tp1: float; tp2: float; adx_1h: float; rsi_15m: float
    scoring: TimeframeBreakdown; timestamp_utc: str; feed_source: str = "LIVE"
    market_state: str = "REGULAR"; candle_high: Optional[float] = None
    candle_low: Optional[float] = None; atr_15m: float = 0.0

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
            return f"AT LIMIT ZONE (within {dist:g} {self.spec.point_label})"
        return f"LIMIT PENDING ({dist:g} {self.spec.point_label} from live price)"


@dataclass
class RiskCalculation:
    capital: float; risk_pct: float; max_dollar_risk: float; sl_distance_points: float
    point_value: float; exact_position_size: float; safe_position_size: float
    actual_dollar_risk: float; actual_risk_pct: float; rr_tp1: float; rr_tp2: float
    profit_tp1: float; profit_tp2: float; formula_expression: str; is_valid: bool
    warning_note: str = ""


def calculate_position_size(
    capital: float, sl_distance_points: float, asset_point_value: float,
    risk_pct: float = MAX_RISK_PCT, tp1_distance_price: Optional[float] = None,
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
            safe_cap, capped_risk, max_risk_usd, max(0.0, sl_distance_points), max(0.0, asset_point_value),
            0.0, 0.0, 0.0, 0.0, rr1, rr2, 0.0, 0.0,
            "Enter positive Capital, SL Distance, and Point Value.", False,
            "All inputs must be greater than zero.",
        )
    exact = (safe_cap * capped_risk) / denom
    safe_size = math.floor(exact * 100.0) / 100.0
    actual_usd = safe_size * denom
    actual_pct = actual_usd / safe_cap if safe_cap > 0 else 0.0
    factor_lbl = "0.02" if abs(capped_risk - 0.02) < 1e-9 else f"{capped_risk:.4f}"
    expr = (
        f"Position Size = (${safe_cap:,.2f} × {factor_lbl}) / ({sl_distance_points:.2f} × ${asset_point_value:,.2f}) "
        f"= ${max_risk_usd:,.2f} / ${denom:,.2f} = {exact:.4f} → {safe_size:.2f} lots (floored for ≤ 2% cap)"
    )
    warn = (
        "Exact lot size below 0.01. Do not round up — adjust capital, tighten SL, or match broker micro-contract."
        if (safe_size == 0.0 and exact > 0.0) else ""
    )
    return RiskCalculation(
        safe_cap, capped_risk, max_risk_usd, sl_distance_points, asset_point_value,
        exact, safe_size, actual_usd, actual_pct, rr1, rr2,
        safe_size * sl_distance_points * rr1 * asset_point_value,
        safe_size * sl_distance_points * rr2 * asset_point_value,
        expr, True, warn,
    )


# -----------------------------------------------------------------------------
# 5. TRADE TRACKER & ANTI-SPAM ENGINE
# -----------------------------------------------------------------------------
@dataclass
class TradeRecord:
    trade_id: str; asset: str; bias: str; order_type: str; feed_source: str
    created_at_utc: str; created_ts: float; limit_entry: float; stop_loss: float
    tp1: float; tp2: float; confidence_score: int; score_1h: int; score_15m: int; score_3m: int
    capital_base: float; safe_lot_size: float; risk_usd: float; rr_tp1: float; rr_tp2: float
    limit_filled: bool = False; filled_at_utc: str = ""
    tp1_hit: bool = False; tp1_hit_at_utc: str = ""
    tp2_hit: bool = False; tp2_hit_at_utc: str = ""
    sl_hit: bool = False; sl_hit_at_utc: str = ""
    status: str = "PENDING LIMIT"
    closed_at_utc: str = ""; closed_ts: float = 0.0

    @property
    def is_open(self) -> bool:
        return self.status in ("PENDING LIMIT", "ACTIVE")

    def age_seconds(self) -> float:
        return time.time() - self.created_ts

    def is_stale(self) -> bool:
        if self.status == "PENDING_LIMIT":
            return self.age_seconds() > STALE_PENDING_SEC
        if self.status == "ACTIVE":
            return self.age_seconds() > STALE_ACTIVE_SEC
        return False

    def staleness_label(self) -> str:
        if not self.is_stale():
            return ""
        age_min = int(self.age_seconds() / 60)
        if self.status == "PENDING LIMIT":
            return f"⚠ STALE PENDING ({age_min}m unfilled — momentum may have shifted)"
        return f"⚠ STALE ACTIVE ({age_min}m without TP2 — re-evaluate structure)"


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
    if r.safe_position_size <= 0.0:
        return None
    now_ts = time.time()
    now_str = _now_utc_str()
    at_zone = snap.distance_to_limit_pts() <= snap.spec.sniper_buffer_pts * 1.25
    return TradeRecord(
        trade_id=f"{snap.asset.replace('/', '')}-{int(now_ts)}",
        asset=snap.asset, bias=snap.bias, order_type=snap.order_type,
        feed_source=snap.feed_source, created_at_utc=now_str, created_ts=now_ts,
        limit_entry=snap.limit_entry, stop_loss=snap.stop_loss,
        tp1=snap.tp1, tp2=snap.tp2,
        confidence_score=snap.scoring.total_score,
        score_1h=snap.scoring.score_1h, score_15m=snap.scoring.score_15m, score_3m=snap.scoring.score_3m,
        capital_base=capital, safe_lot_size=r.safe_position_size, risk_usd=r.actual_dollar_risk,
        rr_tp1=snap.rr_tp1, rr_tp2=snap.rr_tp2,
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
            trade.status = "EXPIRED"; trade.closed_at_utc = now_str; trade.closed_ts = now_ts; return True
        if is_buy:
            if lo <= trade.stop_loss and trade.limit_entry > lo:
                trade.status = "EXPIRED"; trade.closed_at_utc = now_str; trade.closed_ts = now_ts; return True
            if lo <= trade.limit_entry <= hi or live <= trade.limit_entry:
                trade.limit_filled = True; trade.filled_at_utc = now_str; trade.status = "ACTIVE"; changed = True
        else:
            if hi >= trade.stop_loss and trade.limit_entry < hi:
                trade.status = "EXPIRED"; trade.closed_at_utc = now_str; trade.closed_ts = now_ts; return True
            if lo <= trade.limit_entry <= hi or live >= trade.limit_entry:
                trade.limit_filled = True; trade.filled_at_utc = now_str; trade.status = "ACTIVE"; changed = True

    if trade.status == "ACTIVE":
        if is_buy:
            if hi >= trade.tp1 and not trade.tp1_hit:
                trade.tp1_hit = True; trade.tp1_hit_at_utc = now_str; changed = True
            if hi >= trade.tp2 and not trade.tp2_hit:
                trade.tp2_hit = True; trade.tp2_hit_at_utc = now_str
                trade.status = "CLOSED TP2"; trade.closed_at_utc = now_str; trade.closed_ts = now_ts; changed = True
            if lo <= trade.stop_loss and trade.status == "ACTIVE":
                trade.sl_hit = True; trade.sl_hit_at_utc = now_str
                trade.status = "CLOSED SL"; trade.closed_at_utc = now_str; trade.closed_ts = now_ts; changed = True
        else:
            if lo <= trade.tp1 and not trade.tp1_hit:
                trade.tp1_hit = True; trade.tp1_hit_at_utc = now_str; changed = True
            if lo <= trade.tp2 and not trade.tp2_hit:
                trade.tp2_hit = True; trade.tp2_hit_at_utc = now_str
                trade.status = "CLOSED TP2"; trade.closed_at_utc = now_str; trade.closed_ts = now_ts; changed = True
            if hi >= trade.stop_loss and trade.status == "ACTIVE":
                trade.sl_hit = True; trade.sl_hit_at_utc = now_str
                trade.status = "CLOSED SL"; trade.closed_at_utc = now_str; trade.closed_ts = now_ts; changed = True
    return changed


def sync_journal_with_markets(journal: Dict[str, object], snaps_map: Dict[str, MarketSnapshot], mem: Dict, fomc_phase: str) -> int:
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
                if trade.sl_hit:
                    update_brain_on_loss(t_dict, snaps_map.get(asset), mem, fomc_phase)
                elif trade.tp1_hit or trade.tp2_hit:
                    update_brain_on_win(t_dict, mem, fomc_phase)
    return updates


def check_pair_signal_eligibility(
    asset: str, journal: Dict[str, object], cooldown_minutes: int
) -> Tuple[bool, str, Optional[dict]]:
    trades = journal.get("trades", [])
    pair_trades = [t for t in trades if t.get("asset") == asset]
    for t in reversed(pair_trades):
        if t.get("status") in ("PENDING LIMIT", "ACTIVE"):
            st_lbl = "Active Trade Open" if t.get("status") == "ACTIVE" else "Limit Order Pending"
            return False, f"ANTI-SPAM LOCKED ({st_lbl})", t
    if cooldown_minutes > 0:
        now_ts = time.time()
        for t in reversed(pair_trades):
            c_ts = float(t.get("closed_ts") or 0.0)
            if c_ts > 0:
                elapsed_min = (now_ts - c_ts) / 60.0
                if elapsed_min < cooldown_minutes:
                    rem = max(1, int(math.ceil(cooldown_minutes - elapsed_min)))
                    return False, f"COOLDOWN ({rem}m left · {t.get('status')})", t
    return True, "READY FOR 3-TF LIMIT SCAN", None


def auto_register_new_limit_trades(
    journal: Dict[str, object], active_dataset: List[MarketSnapshot],
    capital: float, risk_dec: float, cooldown_minutes: int,
    mem: Dict, news_blackout: bool, fomc_phase: str,
) -> List[TradeRecord]:
    snaps_map = {s.asset: s for s in active_dataset}
    sync_journal_with_markets(journal, snaps_map, mem, fomc_phase)
    newly_created: List[TradeRecord] = []
    open_count = sum(1 for t in journal.get("trades", []) if t.get("status") in ("PENDING LIMIT", "ACTIVE"))
    max_concurrent = get_fomc_max_concurrent(fomc_phase)

    candidates = sorted(
        [s for s in active_dataset if s.scoring.all_3_tfs_aligned],
        key=lambda x: x.scoring.total_score, reverse=True,
    )
    for snap in candidates:
        if open_count >= max_concurrent:
            break
        if news_blackout:
            continue
        if fomc_phase == FOMCPhase.BLACKOUT:
            continue
        adaptive_gate = get_adaptive_threshold(snap.asset, mem, fomc_phase)
        if snap.scoring.total_score < adaptive_gate:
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


# -----------------------------------------------------------------------------
# 6. LIVE MARKET ENGINES
# -----------------------------------------------------------------------------
def _fmt(val: float, decimals: int) -> str:
    return f"{val:,.{decimals}f}"


def _get_secret_api_key() -> str:
    try:
        val = st.secrets.get("TWELVE_DATA_API_KEY", "")
        return str(val).strip() if val else ""
    except Exception:
        return ""


def _fetch_twelvedata_ohlcv(symbol: str, interval: str, outputsize: int, api_key: str) -> pd.DataFrame:
    url = (
        f"https://api.twelvedata.com/time_series?symbol={urllib.parse.quote(symbol)}"
        f"&interval={interval}&outputsize={outputsize}&timezone=UTC&apikey={urllib.parse.quote(api_key)}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if payload.get("status") == "error" or "values" not in payload:
        raise ValueError(payload.get("message", "Twelve Data API returned no candles."))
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
                f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}"
                f"?interval={interval}&range={cur_rng}"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            result = payload["chart"]["result"][0]
            timestamps = result.get("timestamp", [])
            quote = result["indicators"]["quote"][0]
            if not timestamps or "open" not in quote or "close" not in quote:
                raise ValueError(f"Empty {interval} candle payload for range={cur_rng}")
            df = pd.DataFrame({
                "ts": pd.to_datetime(timestamps, unit="s", utc=True),
                "open": quote["open"], "high": quote["high"],
                "low": quote["low"], "close": quote["close"],
            }).dropna()
            if len(df) >= 5:
                return df.set_index("ts").sort_index(), result.get("meta", {})
        except Exception as exc:
            last_err = exc
    raise RuntimeError(str(last_err) if last_err else f"No Yahoo bars for {ticker}")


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


def _compute_limit_trade_levels(
    spec: AssetSpec, bias: str, price: float, df_3m: pd.DataFrame, atr_15m: float,
    fomc_phase: str = FOMCPhase.NORMAL,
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
        b_prev, b_curr, b_next = bars.iloc[i - 1], bars.iloc[i], bars.iloc[i + 1]
        if is_buy and float(b_prev["high"]) < float(b_next["low"]):
            fvg_mid = (float(b_prev["high"]) + float(b_next["low"])) / 2.0
            zone_desc = "3M Bullish Fair Value Gap (FVG) Midpoint"
            break
        if (not is_buy) and float(b_prev["low"]) > float(b_next["high"]):
            fvg_mid = (float(b_prev["low"]) + float(b_next["high"])) / 2.0
            zone_desc = "3M Bearish Fair Value Gap (FVG) Midpoint"
            break

    # FOMC Pre-Sniper: widen pullback buffer to catch deeper liquidity grabs
    buffer_mult = 1.5 if fomc_phase == FOMCPhase.PRE_SNIPER else 1.0
    pullback_offset = min(swing_range * 0.35 * buffer_mult, atr_15m * 0.60 * buffer_mult)

    if fvg_mid is not None:
        limit_entry = fvg_mid
    else:
        limit_entry = (price - pullback_offset) if is_buy else (price + pullback_offset)
        if is_buy and limit_entry < ema20_3m < price:
            limit_entry = (limit_entry + ema20_3m) / 2.0
            zone_desc = "3M EMA20 & Order Block Retest"
        elif (not is_buy) and limit_entry > ema20_3m > price:
            limit_entry = (limit_entry + ema20_3m) / 2.0
            zone_desc = "3M EMA20 & Order Block Retest"

    if is_buy:
        limit_entry = min(limit_entry, price)
    else:
        limit_entry = max(limit_entry, price)
    limit_entry = round(limit_entry, spec.decimals)

    # FOMC-aware ATR SL multiplier
    atr_sl_mult = get_fomc_sl_multiplier(fomc_phase)
    struct_sl_dist = (limit_entry - swing_low) if is_buy else (swing_high - limit_entry)
    atr_sl_cap = atr_15m * atr_sl_mult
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

    if fomc_phase == FOMCPhase.PRE_SNIPER:
        zone_desc += " [FOMC PRE-SNIPER]"
    elif fomc_phase == FOMCPhase.POST_MOMENTUM:
        zone_desc += " [FOMC MOMENTUM]"

    return limit_entry, sl, tp1, tp2, zone_desc


def _score_live_asset(
    asset: str, df_1h: pd.DataFrame, df_15m: pd.DataFrame, df_3m: pd.DataFrame,
    meta: dict, feed_source: str, mem: Dict, fomc_phase: str,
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
    detail_1h = f"a {trend_word} with price at {_fmt(price, spec.decimals)} relative to the 1H 50 EMA ({_fmt(ema50, spec.decimals)}) and ADX at {adx_1h}"

    rsi_15m = round(float(_calc_rsi(df_15m["close"], 14).iloc[-1]), 1)
    ema20_15m = float(_calc_ema(df_15m["close"], 20).iloc[-1])
    atr_15m = float(_calc_atr(df_15m, 14).iloc[-1])
    zone_high = float(df_15m["high"].tail(24).max())
    zone_low = float(df_15m["low"].tail(24).min())
    zone_width = max(zone_high - zone_low, atr_15m * 2.0)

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
    detail_15m = f"price testing the {zone_label.lower()} zone (range width {zone_width / spec.point_size:.1f} {spec.point_label}) with 15-minute RSI at {rsi_15m}"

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
        if engulf_buy: trig_pts, trig_lbl = 12, "Bullish Engulfing Candle"
        elif pin_buy: trig_pts, trig_lbl = 10, "Bullish Pin Bar Rejection"
        elif micro_break_buy: trig_pts, trig_lbl = 9, "3M Micro-Structure Breakout"
        elif c1["close"] > c1["open"]: trig_pts, trig_lbl = 6, "3M Bullish Momentum Candle"
        else: trig_pts, trig_lbl = 2, "No Decisive 3M Entry Trigger Yet"
    else:
        if engulf_sell: trig_pts, trig_lbl = 12, "Bearish Engulfing Candle"
        elif pin_sell: trig_pts, trig_lbl = 10, "Bearish Pin Bar Rejection"
        elif micro_break_sell: trig_pts, trig_lbl = 9, "3M Micro-Structure Breakdown"
        elif c1["close"] < c1["open"]: trig_pts, trig_lbl = 6, "3M Bearish Momentum Candle"
        else: trig_pts, trig_lbl = 2, "No Decisive 3M Entry Trigger Yet"

    mkt_state = str(meta.get("marketState", "REGULAR")).upper()
    liq_pts = 8 if mkt_state == "REGULAR" else (5 if asset != "DE30" else 3)
    session_lbl = "Active Regulated Session" if mkt_state == "REGULAR" else f"Exchange Session: {mkt_state}"
    score_3m = trig_pts + liq_pts
    detail_3m = f"{trig_lbl.lower()} ({session_lbl.lower()})"

    session_adj, session_note = get_session_bias(asset, mem, fomc_phase)
    score_3m = max(0, min(WEIGHT_3M_MAX, score_3m + session_adj))

    limit_entry, sl, tp1, tp2, zone_desc = _compute_limit_trade_levels(spec, bias, price, df_3m, atr_15m, fomc_phase)

    breakdown = TimeframeBreakdown(
        score_1h=score_1h, score_15m=score_15m, score_3m=score_3m,
        detail_1h=detail_1h, detail_15m=detail_15m, detail_3m=detail_3m,
        limit_zone_desc=zone_desc,
        subscores_1h=[
            ("1H EMA 20 / 50 / 200 Alignment", ema_pts, 20),
            ("1H Swing Market Structure", struct_pts, 15),
            (f"1H Slope & ADX Strength ({adx_1h})", adx_pts, 15),
        ],
        subscores_15m=[
            (f"{zone_label} Proximity", zone_pts, 15),
            (f"15M RSI ({rsi_15m}) Momentum Balance", rsi_pts, 15),
        ],
        subscores_3m=[
            (f"3M Trigger: {trig_lbl}", trig_pts, 12),
            (f"Session Liquidity ({session_lbl})", liq_pts, 8),
            (session_note, session_adj, 0),
        ],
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


@st.cache_data(ttl=60, show_spinner=False)
def fetch_all_regulated_markets(api_key: str, mem: Dict, fomc_phase: str) -> Tuple[List[MarketSnapshot], List[str], str]:
    snapshots: List[MarketSnapshot] = []
    notes: List[str] = []
    td_count = 0
    for asset, spec in ASSET_SPECS.items():
        loaded = False
        if api_key and spec.twelve_symbol:
            try:
                df_1h = _fetch_twelvedata_ohlcv(spec.twelve_symbol, "1h", 220, api_key)
                df_15m = _fetch_twelvedata_ohlcv(spec.twelve_symbol, "15min", 96, api_key)
                df_1m = _fetch_twelvedata_ohlcv(spec.twelve_symbol, "1min", 180, api_key)
                df_3m = df_1m.resample("3min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
                if len(df_1h) >= 25 and len(df_15m) >= 20 and len(df_3m) >= 5:
                    snapshots.append(_score_live_asset(asset, df_1h, df_15m, df_3m, {}, "TWELVE DATA LIVE", mem, fomc_phase))
                    td_count += 1; loaded = True
                else:
                    raise ValueError("Insufficient Twelve Data candle history.")
            except Exception as exc:
                notes.append(f"{asset} Twelve Data fallback to Yahoo ({exc})")
        if not loaded:
            try:
                df_1h, meta = _fetch_yahoo_ohlcv(spec.yahoo_ticker, "1h", "1mo")
                df_15m, _ = _fetch_yahoo_ohlcv(spec.yahoo_ticker, "15m", "5d")
                df_5m, _ = _fetch_yahoo_ohlcv(spec.yahoo_ticker, "5m", "2d")
                df_3m = df_5m.resample("3min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
                if len(df_1h) < 25 or len(df_15m) < 20 or len(df_3m) < 5:
                    raise ValueError("Insufficient Yahoo candle history.")
                snapshots.append(_score_live_asset(asset, df_1h, df_15m, df_3m, meta, "YAHOO LIVE", mem, fomc_phase))
            except Exception as exc:
                notes.append(f"{asset} unavailable ({exc})")
    if td_count >= 3:
        summary = "TWELVE DATA REAL-TIME FX & SPOT + YAHOO XETRA DE30"
    elif td_count > 0:
        summary = f"HYBRID LIVE ({td_count} TWELVE DATA + YAHOO REGULATED)"
    elif snapshots:
        summary = "YAHOO LIVE REGULATED FEED (ADD FREE TWELVE DATA KEY FOR SPOT XAU/USD)"
    else:
        summary = "OFFLINE DEMO FALLBACK"
    return snapshots, notes, summary


# -----------------------------------------------------------------------------
# 7. DEMO MOCK DATA ENGINE
# -----------------------------------------------------------------------------
def _jitter(base: float, step: float, tick: int, phase: int) -> float:
    return base if tick == 0 else base + math.sin((tick + phase) * 1.15) * step


def get_mock_market_data(scan_tick: int = 0, mem: Optional[Dict] = None, fomc_phase: str = FOMCPhase.NORMAL) -> List[MarketSnapshot]:
    now = _now_utc_str()
    step = scan_tick % 4
    if mem is None:
        mem = load_adaptive_memory()
    xau_path = [(3612.65, 3614.20, 3611.10), (3609.20, 3611.80, 3608.90), (3626.40, 3626.80, 3621.10), (3644.80, 3645.20, 3638.00)]
    eur_path = [(1.06690, 1.06715, 1.06665), (1.06615, 1.06640, 1.06605), (1.06945, 1.06960, 1.06880), (1.07310, 1.07330, 1.07190)]
    de_path = [(26454.0, 26458.0, 26450.0), (26466.8, 26468.0, 26463.0), (26493.0, 26494.5, 26486.0), (26488.0, 26492.0, 26482.0)]
    xau_live, xau_hi, xau_lo = xau_path[step]
    eur_live, eur_hi, eur_lo = eur_path[step]
    de_live, de_hi, de_lo = de_path[step]
    oil_live = round(80.75 - scan_tick * 0.25, 2)
    gbp_live = round(1.27720 + _jitter(0.0, 0.0004, scan_tick, 5), 5)

    def _mock_snap(asset, bias, live, limit, sl, tp1, tp2, adx, rsi, desc_1h, desc_15m, desc_3m, zone, hi, lo, s1h, s15m, s3m):
        adj, snote = get_session_bias(asset, mem, fomc_phase)
        s3m_adj = max(0, min(WEIGHT_3M_MAX, s3m + adj))
        return MarketSnapshot(
            asset, bias, live, limit, sl, tp1, tp2, adx, rsi,
            TimeframeBreakdown(s1h, s15m, s3m_adj, desc_1h, desc_15m, desc_3m, zone,
                subscores_3m=[("3M Trigger", s3m, 12), ("Session Liquidity", 5, 8), (snote, adj, 0)]),
            now, "DEMO MOCK", "REGULAR", candle_high=hi, candle_low=lo, atr_15m=15.0,
        )

    return [
        _mock_snap("XAUUSD", "BUY", xau_live, 3609.45, 3605.85, 3616.65, 3625.65, 28.4, 44.2,
            "strong macro uptrend above 50/200 EMA", "pullback into demand support", "bullish engulfing candle",
            "3M Bullish FVG Midpoint", xau_hi, xau_lo, 50, 20, 15),
        _mock_snap("EUR/USD", "BUY", eur_live, 1.06625, 1.06545, 1.06785, 1.06985, 23.1, 46.8,
            "established uptrend above 1H 50 EMA", "retracement into EMA20 support", "bullish pin bar rejection",
            "3M EMA20 & OB Retest", eur_hi, eur_lo, 42, 22, 14),
        _mock_snap("DE30", "SELL", de_live, 26465.5, 26483.5, 26429.5, 26402.5, 24.6, 61.5,
            "macro downtrend below 1H 50/200 EMA", "rally into supply resistance", "bearish engulfing breakdown",
            "3M Bearish FVG Midpoint", de_hi, de_lo, 40, 20, 14),
        _mock_snap("USOIL", "SELL", oil_live, 81.02, 81.28, 80.50, 79.98, 22.8, 58.2,
            "bearish shift below 1H 50 EMA", "bounce into supply resistance", "bearish micro-breakdown",
            "3M Bearish FVG Midpoint", oil_live + 0.08, oil_live - 0.08, 36, 20, 15),
        _mock_snap("GBP/USD", "BUY", gbp_live, 1.27640, 1.27500, 1.27920, 1.28200, 16.2, 50.4,
            "choppy consolidation range", "mid-range without clean pullback", "mixed wicks no trigger",
            "No 3-TF Alignment", gbp_live + 0.00025, gbp_live - 0.00025, 22, 16, 10),
    ]


# -----------------------------------------------------------------------------
# 8. AUDIO-STYLE RATIONALE GENERATOR
# -----------------------------------------------------------------------------
def build_audio_rationale(snapshot: MarketSnapshot, risk: RiskCalculation, mem: Dict, fomc_phase: str) -> str:
    sc = snapshot.scoring
    adaptive_gate = get_adaptive_threshold(snapshot.asset, mem, fomc_phase)
    session_adj, session_note = get_session_bias(snapshot.asset, mem, fomc_phase)

    fomc_note = ""
    if fomc_phase == FOMCPhase.PRE_SNIPER:
        fomc_note = "⚠️ FOMC PRE-SNIPER MODE: Widened entry buffer, tighter SL, max 1 concurrent pair. "
    elif fomc_phase == FOMCPhase.POST_MOMENTUM:
        fomc_note = "📈 FOMC POST-MOMENTUM MODE: Lowered gate, 2× ATR stop loss with reduced size to maintain 2% risk. "

    if sc.all_3_tfs_aligned and sc.total_score >= adaptive_gate:
        sl_line = (
            f"Your stop loss at {_fmt(snapshot.stop_loss, snapshot.spec.decimals)} protects exactly "
            f"{risk.actual_risk_pct * 100:.2f}% of your ${risk.capital:,.2f} capital — risking "
            f"${risk.actual_dollar_risk:,.2f} on {risk.safe_position_size:.2f} lots, strictly within the 2% limit."
        )
        brain_note = f"Adaptive gate for {snapshot.asset} is currently {adaptive_gate}/100. " if adaptive_gate != BASE_MIN_SIGNAL_SCORE else ""
        session_audio = f"Session analysis shows {session_note}. " if session_adj != 0 else ""
        return (
            f"Here is your 3-timeframe Limit Trade briefing for {snapshot.asset} ({snapshot.order_type}). "
            f"{fomc_note}{brain_note}{session_audio}"
            f"After analyzing all 3 timeframes: the 1-hour chart shows {sc.detail_1h} ({sc.score_1h} points); "
            f"the 15-minute chart shows {sc.detail_15m} ({sc.score_15m} points); "
            f"and the 3-minute chart printed {sc.detail_3m} ({sc.score_3m} points). "
            f"Total score: {sc.total_score}. Instead of chasing live price at {_fmt(snapshot.live_price, snapshot.spec.decimals)}, "
            f"we set a {snapshot.order_type} order at {_fmt(snapshot.limit_entry, snapshot.spec.decimals)} "
            f"({sc.limit_zone_desc.lower()} — {snapshot.limit_proximity_label().lower()}). "
            f"Take profit targets are TP1 at {_fmt(snapshot.tp1, snapshot.spec.decimals)} ({snapshot.rr_tp1:.1f}R) "
            f"and TP2 at {_fmt(snapshot.tp2, snapshot.spec.decimals)} ({snapshot.rr_tp2:.1f}R). {sl_line}"
        )
    reason = f"Score {sc.total_score} below adaptive gate of {adaptive_gate}" if sc.all_3_tfs_aligned else sc.alignment_summary
    return (
        f"Here is why we are standing aside on {snapshot.asset} right now. "
        f"{fomc_note}"
        f"1-hour chart: {sc.detail_1h} ({sc.score_1h} points). "
        f"15-minute chart: {sc.detail_15m} ({sc.score_15m} points). "
        f"3-minute chart: {sc.detail_3m} ({sc.score_3m} points). "
        f"Total score: {sc.total_score} ({reason}). "
        f"No limit order is placed until all three timeframes align and meet the adaptive threshold."
    )


# -----------------------------------------------------------------------------
# 9. MOBILE-FIRST RED TERMINAL STYLING
# -----------------------------------------------------------------------------
def _stretch_kwargs(func) -> dict:
    return {"width": "stretch"} if "width" in inspect.signature(func).parameters else {"use_container_width": True}


def inject_red_terminal_css() -> None:
    st.markdown("""<style>
:root { --bg:#0B0D10;--card:#13161C;--red:#DC2626;--red-hi:#EF4444;--text:#F8FAFC;--muted:#94A3B8; }
.stApp{background-color:var(--bg)!important;color:var(--text)!important;}
.block-container{max-width:780px!important;padding:1.1rem .9rem 3.5rem!important;}
#MainMenu,footer{visibility:hidden;}
header[data-testid="stHeader"]{background:rgba(11,13,16,.88)!important;backdrop-filter:blur(8px);}
button[kind="primary"],button[data-testid="baseButton-primary"]{background:linear-gradient(135deg,#DC2626,#B91C1C)!important;color:#FFF!important;border:1px solid #EF4444!important;border-radius:10px!important;font-weight:700!important;box-shadow:0 4px 14px rgba(220,38,38,.28)!important;}
button[kind="primary"]:hover{background:linear-gradient(135deg,#EF4444,#DC2626)!important;border-color:#FCA5A5!important;}
button[kind="secondary"],button[data-testid="baseButton-secondary"]{background:#161A22!important;color:#F8FAFC!important;border:1px solid rgba(220,38,38,.55)!important;border-radius:10px!important;font-weight:600!important;}
button[kind="secondary"]:hover{border-color:#EF4444!important;background:rgba(220,38,38,.16)!important;}
.disclaimer-banner{background:linear-gradient(90deg,rgba(185,28,28,.25),rgba(19,22,28,.96));border:1px solid #DC2626;border-left:5px solid #EF4444;border-radius:12px;padding:.85rem 1rem;margin-bottom:.95rem;display:flex;align-items:center;gap:.65rem;}
.disclaimer-icon{background:#DC2626;color:#FFF;font-size:.72rem;font-weight:800;letter-spacing:.06em;padding:.25rem .5rem;border-radius:6px;white-space:nowrap;}
.disclaimer-text{color:#FEE2E2;font-size:.9rem;font-weight:600;line-height:1.35;}
.hero-header{background:linear-gradient(160deg,#151922,#0E1015);border:1px solid #262C37;border-top:3px solid #DC2626;border-radius:14px;padding:1.05rem 1.1rem;margin-bottom:.9rem;}
.hero-eyebrow{color:#EF4444;font-size:.72rem;font-weight:800;letter-spacing:.11em;text-transform:uppercase;}
.hero-title{color:#F8FAFC;font-size:1.44rem;font-weight:800;margin:.15rem 0 0;line-height:1.2;}
.hero-sub{color:#94A3B8;font-size:.84rem;margin-top:.3rem;}
.sniper-banner{background:linear-gradient(90deg,rgba(220,38,38,.20),rgba(17,20,27,.96));border:1px solid #EF4444;border-left:5px solid #EF4444;border-radius:11px;padding:.68rem .9rem;margin:.5rem 0 .85rem;font-size:.82rem;color:#FEE2E2;}
.news-blackout{background:#7F1D1D;border:1px solid #EF4444;color:#FFF;padding:10px;border-radius:8px;text-align:center;font-weight:bold;margin-bottom:15px;}
.fomc-banner{background:linear-gradient(90deg,#450a0a,#7f1d1d);border:2px solid #EF4444;color:#FFF;padding:12px;border-radius:10px;text-align:center;font-weight:bold;margin-bottom:15px;font-size:0.9rem;}
.kpi-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:.58rem;margin-bottom:.95rem;}
@media(min-width:640px){.kpi-grid{grid-template-columns:repeat(4,1fr);}}
.kpi-tile{background:#13161C;border:1px solid #262C37;border-left:3px solid #DC2626;border-radius:11px;padding:.7rem .8rem;}
.kpi-label{color:#94A3B8;font-size:.69rem;font-weight:700;text-transform:uppercase;letter-spacing:.06em;}
.kpi-value{color:#F8FAFC;font-size:1.12rem;font-weight:800;margin-top:.16rem;}
.kpi-sub{color:#FCA5A5;font-size:.72rem;margin-top:.1rem;}
.signal-card{background:linear-gradient(165deg,#161A23,#11141B);border:1px solid rgba(220,38,38,.55);border-left:5px solid #DC2626;border-radius:14px;padding:.96rem 1rem;margin-bottom:.6rem;box-shadow:0 8px 24px rgba(0,0,0,.36);}
.signal-card-selected{border:1.5px solid #EF4444;border-left:6px solid #EF4444;box-shadow:0 0 0 1px rgba(239,68,68,.25),0 10px 26px rgba(220,38,38,.18);}
.signal-card-stale{opacity:0.55;border-left-color:#6B7280;border-color:#3B4252;}
.stale-banner{background:#2D1215;border:1px solid #EF4444;border-radius:8px;padding:.45rem .7rem;margin-bottom:.5rem;font-size:.76rem;color:#FCA5A5;font-weight:700;}
.card-top{display:flex;justify-content:space-between;align-items:flex-start;gap:.5rem;flex-wrap:wrap;margin-bottom:.7rem;}
.asset-title{color:#FFF;font-size:1.24rem;font-weight:800;}
.asset-meta{color:#94A3B8;font-size:.73rem;margin-top:.12rem;}
.badges{display:flex;gap:.36rem;flex-wrap:wrap;}
.badge-buy{background:#DC2626;color:#FFF;border:1px solid #EF4444;font-size:.75rem;font-weight:800;letter-spacing:.06em;padding:.24rem .62rem;border-radius:999px;}
.badge-sell{background:#231215;color:#FCA5A5;border:1.5px solid #EF4444;font-size:.75rem;font-weight:800;letter-spacing:.06em;padding:.24rem .62rem;border-radius:999px;}
.badge-sniper{background:#7F1D1D;color:#FEE2E2;border:1px solid #F87171;font-size:.72rem;font-weight:800;letter-spacing:.05em;padding:.24rem .58rem;border-radius:999px;}
.score-pill{background:rgba(220,38,38,.16);color:#FECACA;border:1px solid rgba(239,68,68,.5);font-size:.74rem;font-weight:800;padding:.24rem .6rem;border-radius:999px;}
.sniper-status-bar{background:rgba(220,38,38,.12);border:1px dashed rgba(239,68,68,.6);border-radius:9px;padding:.46rem .68rem;margin-bottom:.7rem;font-size:.75rem;color:#FECACA;display:flex;justify-content:space-between;flex-wrap:wrap;gap:.35rem;}
.price-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:.5rem;margin-bottom:.78rem;}
.price-cell{background:#0E1117;border:1px solid #252B36;border-radius:10px;padding:.58rem .7rem;}
.price-cell-sl{border-color:rgba(220,38,38,.55);background:rgba(220,38,38,.08);}
.price-cell-sn{border-color:rgba(239,68,68,.65);background:rgba(127,29,29,.18);}
.price-label{color:#94A3B8;font-size:.68rem;font-weight:700;text-transform:uppercase;letter-spacing:.06em;}
.price-val{color:#F8FAFC;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:1.04rem;font-weight:800;margin-top:.14rem;}
.price-note{color:#FCA5A5;font-size:.71rem;font-weight:600;margin-top:.12rem;}
.price-muted{color:#94A3B8;font-size:.71rem;margin-top:.12rem;}
.conf-head{display:flex;justify-content:space-between;font-size:.73rem;color:#CBD5E1;margin-bottom:.26rem;}
.conf-track{width:100%;height:8px;background:#232833;border-radius:999px;overflow:hidden;}
.conf-fill{height:100%;background:linear-gradient(90deg,#991B1B,#DC2626,#EF4444);border-radius:999px;}
.chips{display:flex;gap:.36rem;flex-wrap:wrap;margin-top:.6rem;}
.chip{background:#1B202A;border:1px solid #2C3342;color:#E2E8F0;font-size:.71rem;font-weight:600;padding:.2rem .5rem;border-radius:7px;}
.chip span{color:#F87171;font-weight:800;}
.trade-card{background:#13161C;border:1px solid #282F3C;border-left:4px solid #DC2626;border-radius:12px;padding:.85rem .95rem;margin-bottom:.65rem;}
.trade-card-closed{border-left-color:#6B7280;opacity:.92;}
.tick-row{display:flex;gap:.4rem;flex-wrap:wrap;margin:.55rem 0;}
.tick-box{font-size:.73rem;font-weight:800;padding:.24rem .58rem;border-radius:7px;border:1px solid #2E3545;background:#181C24;color:#94A3B8;}
.tick-hit-red{background:#DC2626;border-color:#EF4444;color:#FFFFFF;}
.tick-hit-sl{background:#2D1215;border-color:#EF4444;color:#FCA5A5;}
.trade-times{color:#94A3B8;font-size:.72rem;line-height:1.45;margin-top:.3rem;}
.formula-card{background:#12151C;border:1px solid rgba(220,38,38,.45);border-left:4px solid #DC2626;border-radius:11px;padding:.82rem .95rem;margin-bottom:.85rem;}
.formula-title{color:#EF4444;font-size:.72rem;font-weight:800;letter-spacing:.08em;text-transform:uppercase;margin-bottom:.28rem;}
.formula-code{color:#F8FAFC;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.89rem;font-weight:700;word-break:break-word;}
.formula-sub{color:#94A3B8;font-size:.78rem;margin-top:.3rem;}
.alert-red{background:rgba(220,38,38,.11);border:1px solid rgba(239,68,68,.48);border-left:4px solid #EF4444;border-radius:10px;padding:.74rem .9rem;color:#FEE2E2;font-size:.84rem;line-height:1.45;margin:.6rem 0;}
.alert-neutral{background:#141820;border:1px solid #2A303D;border-left:4px solid #991B1B;border-radius:10px;padding:.74rem .9rem;color:#CBD5E1;font-size:.83rem;line-height:1.45;margin:.6rem 0;}
.brain-panel{background:#13161C;border:1px solid rgba(220,38,38,.35);border-radius:12px;padding:.85rem .95rem;margin-bottom:.85rem;}
.brain-title{color:#EF4444;font-size:.78rem;font-weight:800;letter-spacing:.08em;text-transform:uppercase;margin-bottom:.4rem;}
.table-wrap{width:100%;overflow-x:auto;border:1px solid #262C37;border-radius:12px;background:#13161C;margin-top:.45rem;}
.market-table{width:100%;border-collapse:collapse;font-size:.8rem;min-width:560px;}
.market-table th{background:#191D26;color:#FCA5A5;text-align:left;padding:.64rem .68rem;font-size:.69rem;text-transform:uppercase;letter-spacing:.06em;border-bottom:1px solid rgba(220,38,38,.4);}
.market-table td{padding:.62rem .68rem;border-bottom:1px solid #222732;color:#E2E8F0;}
.market-table tr:last-child td{border-bottom:none;}
.st-active{color:#FFF;background:#DC2626;padding:.17rem .48rem;border-radius:6px;font-weight:800;font-size:.7rem;}
.st-locked{color:#FECACA;background:#3B1216;border:1px solid #EF4444;padding:.17rem .48rem;border-radius:6px;font-weight:800;font-size:.7rem;}
.st-wait{color:#CBD5E1;background:#242934;border:1px solid #3B4252;padding:.17rem .48rem;border-radius:6px;font-weight:700;font-size:.7rem;}
</style>""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 10. UI RENDERING HELPERS
# -----------------------------------------------------------------------------
def render_signal_card(snap, risk, is_selected, tracked_trade, lock_reason, adaptive_gate):
    spec, sc = snap.spec, snap.scoring
    is_stale = tracked_trade.get("_stale", False) if tracked_trade else False
    stale_msg = tracked_trade.get("_stale_msg", "") if tracked_trade else ""
    sel_cls = " signal-card-selected" if is_selected else ""
    stale_cls = " signal-card-stale" if is_stale else ""
    badge_cls = "badge-buy" if snap.bias == "BUY" else "badge-sell"
    arrow = "▲ BUY LIMIT" if snap.bias == "BUY" else "▼ SELL LIMIT"
    grade = "A+ SNIPER" if sc.total_score >= 80 else "SNIPER LIMIT"
    mode_badge = f'<span class="badge-sniper">🎯 {grade}</span>'
    sl_note = f"≤ 2% Risk (${risk.actual_dollar_risk:,.2f} · {risk.actual_risk_pct * 100:.2f}%)"
    gate_note = f"Gate: {adaptive_gate}" if adaptive_gate != BASE_MIN_SIGNAL_SCORE else "Gate: 70"
    stale_banner = f'<div class="stale-banner">{html.escape(stale_msg)}</div>' if is_stale else ""

    if tracked_trade and not is_stale:
        tp1_tick = "✓ TP1 HIT" if tracked_trade.get("tp1_hit") else "⏳ TP1"
        tp2_tick = "✓ TP2 HIT" if tracked_trade.get("tp2_hit") else "⏳ TP2"
        status_banner = f'<div class="sniper-status-bar"><span>🔒 <strong>{html.escape(lock_reason)}</strong></span><span>{tp1_tick} · {tp2_tick}</span></div>'
    elif is_stale:
        status_banner = f'<div class="sniper-status-bar"><span>⚠ <strong>STALE SIGNAL</strong></span><span>{gate_note}</span></div>'
    else:
        status_banner = f'<div class="sniper-status-bar"><span><strong>🎯 3-TF Limit:</strong> {html.escape(snap.limit_proximity_label())}</span><span>R:R <strong>1:{snap.rr_tp1:.1f} / 1:{snap.rr_tp2:.1f}</strong> · {gate_note}</span></div>'

    st.markdown(
        f'<div class="signal-card{sel_cls}{stale_cls}">'
        f'{stale_banner}'
        f'<div class="card-top"><div><div class="asset-title">{html.escape(snap.asset)}</div>'
        f'<div class="asset-meta">{html.escape(spec.category)} · {html.escape(snap.feed_source)}</div></div>'
        f'<div class="badges">{mode_badge}<span class="{badge_cls}">{arrow}</span>'
        f'<span class="score-pill">SCORE {sc.total_score} / 100</span></div></div>'
        f'{status_banner}'
        f'<div class="price-grid">'
        f'<div class="price-cell price-cell-sn"><div class="price-label">{snap.order_type} Entry</div>'
        f'<div class="price-val">{_fmt(snap.limit_entry, spec.decimals)}</div>'
        f'<div class="price-muted">Live: {_fmt(snap.live_price, spec.decimals)} · {html.escape(sc.limit_zone_desc)}</div></div>'
        f'<div class="price-cell price-cell-sl"><div class="price-label">Stop Loss</div>'
        f'<div class="price-val">{_fmt(snap.stop_loss, spec.decimals)}</div>'
        f'<div class="price-note">{html.escape(sl_note)} · {snap.sl_distance_points:g} {spec.point_label}</div></div>'
        f'<div class="price-cell"><div class="price-label">Take Profit 1 (TP1)</div>'
        f'<div class="price-val">{_fmt(snap.tp1, spec.decimals)}</div>'
        f'<div class="price-muted">{snap.rr_tp1:.1f}R · +${risk.profit_tp1:,.2f}</div></div>'
        f'<div class="price-cell"><div class="price-label">Take Profit 2 (TP2)</div>'
        f'<div class="price-val">{_fmt(snap.tp2, spec.decimals)}</div>'
        f'<div class="price-muted">{snap.rr_tp2:.1f}R · +${risk.profit_tp2:,.2f}</div></div>'
        f'</div>'
        f'<div class="conf-head"><span>3-Timeframe Confluence Score</span>'
        f'<strong>{sc.total_score}% (1H+15M+3M Aligned · {gate_note})</strong></div>'
        f'<div class="conf-track"><div class="conf-fill" style="width:{sc.total_score}%;"></div></div>'
        f'<div class="chips">'
        f'<div class="chip">1H: <span>{sc.score_1h}/{WEIGHT_1H_MAX}</span></div>'
        f'<div class="chip">15M: <span>{sc.score_15m}/{WEIGHT_15M_MAX}</span></div>'
        f'<div class="chip">3M: <span>{sc.score_3m}/{WEIGHT_3M_MAX}</span></div>'
        f'<div class="chip">Safe Size: <span>{risk.safe_position_size:.2f} {html.escape(spec.lot_label)}</span></div>'
        f'</div></div>', unsafe_allow_html=True,
    )


def render_trade_record_card(t_dict, idx):
    spec = ASSET_SPECS[t_dict["asset"]]
    status = t_dict.get("status", "ACTIVE")
    closed_cls = " trade-card-closed" if status not in ("PENDING LIMIT", "ACTIVE") else ""
    bias_cls = "badge-buy" if t_dict["bias"] == "BUY" else "badge-sell"
    fill_cls = "tick-box tick-hit-red" if t_dict.get("limit_filled") else "tick-box"
    fill_txt = "✓ LIMIT FILLED" if t_dict.get("limit_filled") else "⏳ LIMIT PENDING"
    tp1_cls = "tick-box tick-hit-red" if t_dict.get("tp1_hit") else "tick-box"
    tp1_txt = "✓ TP1 HIT" if t_dict.get("tp1_hit") else "⏳ TP1"
    tp2_cls = "tick-box tick-hit-red" if t_dict.get("tp2_hit") else "tick-box"
    tp2_txt = "✓ TP2 HIT" if t_dict.get("tp2_hit") else "⏳ TP2"
    sl_cls = "tick-box tick-hit-sl" if t_dict.get("sl_hit") else "tick-box"
    sl_txt = "✕ SL HIT (≤ 2%)" if t_dict.get("sl_hit") else "🛡 SL PROTECTED"
    times = [f"Created: {t_dict.get('created_at_utc', '')}"]
    if t_dict.get("filled_at_utc"): times.append(f"Filled: {t_dict['filled_at_utc']}")
    if t_dict.get("tp1_hit_at_utc"): times.append(f"TP1 ✓: {t_dict['tp1_hit_at_utc']}")
    if t_dict.get("tp2_hit_at_utc"): times.append(f"TP2 ✓: {t_dict['tp2_hit_at_utc']}")
    if t_dict.get("sl_hit_at_utc"): times.append(f"SL ✕: {t_dict['sl_hit_at_utc']}")
    st.markdown(
        f'<div class="trade-card{closed_cls}">'
        f'<div class="card-top"><div><div class="asset-title" style="font-size:1.08rem;">{html.escape(t_dict["asset"])} '
        f'<span style="font-size:.78rem;color:#94A3B8;font-weight:600;">#{idx}</span></div>'
        f'<div class="asset-meta">{html.escape(t_dict.get("feed_source",""))} · Score {t_dict.get("confidence_score",0)}/100 '
        f'(1H:{t_dict.get("score_1h",0)} · 15M:{t_dict.get("score_15m",0)} · 3M:{t_dict.get("score_3m",0)})</div></div>'
        f'<div class="badges"><span class="{bias_cls}">{html.escape(t_dict.get("order_type",""))}</span>'
        f'<span class="score-pill">{html.escape(status)}</span></div></div>'
        f'<div class="tick-row"><span class="{fill_cls}">{fill_txt}</span><span class="{tp1_cls}">{tp1_txt}</span>'
        f'<span class="{tp2_cls}">{tp2_txt}</span><span class="{sl_cls}">{sl_txt}</span></div>'
        f'<div class="chips">'
        f'<div class="chip">Limit: <span>{_fmt(float(t_dict["limit_entry"]),spec.decimals)}</span></div>'
        f'<div class="chip">SL: <span>{_fmt(float(t_dict["stop_loss"]),spec.decimals)}</span></div>'
        f'<div class="chip">TP1: <span>{_fmt(float(t_dict["tp1"]),spec.decimals)}</span></div>'
        f'<div class="chip">TP2: <span>{_fmt(float(t_dict["tp2"]),spec.decimals)}</span></div>'
        f'<div class="chip">Size: <span>{float(t_dict["safe_lot_size"]):.2f} (${float(t_dict["risk_usd"]):,.2f} risk)</span></div>'
        f'</div><div class="trade-times">{" · ".join(html.escape(x) for x in times)}</div></div>',
        unsafe_allow_html=True,
    )


def render_audio_player(script_text):
    safe_json = json.dumps(script_text)
    player_html = f"""
<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
<button id="pBtn" style="background:linear-gradient(135deg,#DC2626,#B91C1C);color:#fff;border:1px solid #EF4444;border-radius:9px;padding:8px 14px;font-size:13px;font-weight:700;cursor:pointer;">▶ Listen to Briefing</button>
<button id="sBtn" style="background:#161A22;color:#FCA5A5;border:1px solid rgba(239,68,68,.5);border-radius:9px;padding:8px 12px;font-size:13px;font-weight:600;cursor:pointer;">■ Stop</button>
<span id="vStat" style="color:#94A3B8;font-size:12px;">Tap play for mobile voice playback</span>
</div>
<script>(function(){{const txt={safe_json},st=document.getElementById("vStat");if(!("speechSynthesis"in window)){{st.textContent="Voice unavailable";return;}}document.getElementById("pBtn").onclick=function(){{window.speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(txt);u.rate=.98;u.onstart=()=>st.textContent="Playing...";u.onend=()=>st.textContent="Complete.";window.speechSynthesis.speak(u);}};document.getElementById("sBtn").onclick=function(){{window.speechSynthesis.cancel();st.textContent="Stopped.";}};}})();</script>"""
    if hasattr(st, "iframe"):
        st.iframe(player_html, height=54)
    else:
        components.html(player_html, height=50)


def build_scanner_dataframe(snapshots, capital, risk_pct, journal, cooldown_min, mem, fomc_phase):
    rows = []
    for s in snapshots:
        r = calculate_position_size(capital, s.sl_distance_points, s.spec.default_point_value, risk_pct, s.tp1_distance_price, s.tp2_distance_price)
        eligible, lock_msg, _ = check_pair_signal_eligibility(s.asset, journal, cooldown_min)
        agate = get_adaptive_threshold(s.asset, mem, fomc_phase)
        if not s.scoring.all_3_tfs_aligned:
            gate = "WAIT (3-TF)"
        elif s.scoring.total_score < agate:
            gate = f"BELOW GATE ({agate})"
        elif not eligible:
            gate = "TRACKING" if "LOCKED" in lock_msg else "COOLDOWN"
        else:
            gate = "LIMIT ACTIVE"
        rows.append({
            "Asset": s.asset, "Feed": s.feed_source, "Order": s.order_type,
            "Live": _fmt(s.live_price, s.spec.decimals), "Limit": _fmt(s.limit_entry, s.spec.decimals),
            "1H": s.scoring.score_1h, "15M": s.scoring.score_15m, "3M": s.scoring.score_3m,
            "Score": s.scoring.total_score, "Gate": agate,
            "3-TF?": "YES" if s.scoring.all_3_tfs_aligned else "NO",
            "Tracker Gate": gate, "Safe Size": f"{r.safe_position_size:.2f}",
        })
    return pd.DataFrame(rows)


def render_market_table_html(df):
    ths = " ".join(f"<th>{html.escape(c)}</th>" for c in df.columns)
    trs = []
    for _, row in df.iterrows():
        tds = []
        for col in df.columns:
            val = str(row[col])
            if col == "Tracker Gate":
                cls = "st-active" if val == "LIMIT ACTIVE" else ("st-locked" if val in ("TRACKING", "COOLDOWN") else "st-wait")
                tds.append(f'<td><span class="{cls}">{html.escape(val)}</span></td>')
            elif col == "Score":
                sc = int(row[col]); gate = int(row.get("Gate", BASE_MIN_SIGNAL_SCORE))
                tds.append(f'<td style="font-weight:800;color:{"#F87171" if sc >= gate else "#94A3B8"};">{sc}</td>')
            elif col == "Asset":
                tds.append(f'<td style="font-weight:800;color:#FFF;">{html.escape(val)}</td>')
            else:
                tds.append(f"<td>{html.escape(val)}</td>")
        trs.append("<tr>" + "".join(tds) + "</tr>")
    return f'<div class="table-wrap"><table class="market-table"><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'


# -----------------------------------------------------------------------------
# 11. MAIN STREAMLIT APP
# -----------------------------------------------------------------------------
def init_session_state(initial_snap):
    defaults = {
        "data_mode": "Live Regulated Feed", "cooldown_minutes": 15, "scan_tick": 0,
        "account_capital": 10000.0, "risk_pct": 2.0, "category_filter": "All Regulated",
        "selected_asset": initial_snap.asset, "calc_asset": initial_snap.asset,
        "last_calc_asset": initial_snap.asset, "calc_sync_version": 0,
        "calc_entry": float(initial_snap.limit_entry), "calc_sl": float(initial_snap.stop_loss),
        "calc_tp1": float(initial_snap.tp1), "calc_tp2": float(initial_snap.tp2),
        "calc_point_value": float(initial_snap.spec.default_point_value), "pending_calc_sync": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_pending_calculator_sync(snaps_map):
    target = st.session_state.get("pending_calc_sync")
    if target and target in snaps_map:
        snap = snaps_map[target]
        st.session_state.update({
            "calc_asset": snap.asset, "last_calc_asset": snap.asset,
            "calc_entry": float(snap.limit_entry), "calc_sl": float(snap.stop_loss),
            "calc_tp1": float(snap.tp1), "calc_tp2": float(snap.tp2),
            "calc_point_value": float(snap.spec.default_point_value),
        })
        st.session_state["calc_sync_version"] += 1
        st.session_state["pending_calc_sync"] = None
    elif st.session_state["calc_asset"] != st.session_state["last_calc_asset"]:
        chosen = st.session_state["calc_asset"]
        if chosen in snaps_map:
            snap = snaps_map[chosen]
            st.session_state.update({
                "last_calc_asset": chosen, "calc_entry": float(snap.limit_entry),
                "calc_sl": float(snap.stop_loss), "calc_tp1": float(snap.tp1),
                "calc_tp2": float(snap.tp2), "calc_point_value": float(snap.spec.default_point_value),
            })
            st.session_state["calc_sync_version"] += 1


def main():
    st.set_page_config(page_title="Adaptive Signal Desk + FOMC", page_icon="🔴", layout="centered", initial_sidebar_state="collapsed")
    inject_red_terminal_css()

    journal = load_trade_journal()
    mem = load_adaptive_memory()
    secret_key = _get_secret_api_key()
    session_key = str(st.session_state.get("td_api_key_input", "")).strip()
    active_api_key = secret_key or session_key

    # FOMC Phase Detection
    fomc_phase, fomc_msg, fomc_event_time = get_fomc_phase(active_api_key)

    # Generic News Blackout (deferred during FOMC phases)
    news_blackout, news_msg = check_news_blackout(active_api_key, fomc_phase)

    live_snaps, live_notes, feed_banner = fetch_all_regulated_markets(active_api_key, mem, fomc_phase)
    using_live = len(live_snaps) > 0

    if "data_mode" not in st.session_state:
        st.session_state["data_mode"] = "Live Regulated Feed" if using_live else "Demo Mock Mode"

    if st.session_state["data_mode"] == "Live Regulated Feed" and using_live:
        active_dataset = live_snaps
    else:
        active_dataset = get_mock_market_data(st.session_state.get("scan_tick", 0), mem, fomc_phase)

    snaps_map = {s.asset: s for s in active_dataset}
    init_session_state(active_dataset[0])
    apply_pending_calculator_sync(snaps_map)

    cooldown_min = int(st.session_state["cooldown_minutes"])
    capital = float(st.session_state["account_capital"])
    risk_dec = min(float(st.session_state["risk_pct"]) / 100.0, MAX_RISK_PCT)
    newly_logged = auto_register_new_limit_trades(journal, active_dataset, capital, risk_dec, cooldown_min, mem, news_blackout, fomc_phase)

    # DISCLAIMER
    st.markdown(f'<div class="disclaimer-banner"><span class="disclaimer-icon">NOTICE</span><span class="disclaimer-text">{html.escape(DISCLAIMER_TEXT)}</span></div>', unsafe_allow_html=True)

    # FOMC BANNER (takes priority over generic news)
    if fomc_phase != FOMCPhase.NORMAL:
        st.markdown(f'<div class="fomc-banner">{html.escape(fomc_msg)}</div>', unsafe_allow_html=True)
    elif news_blackout:
        st.markdown(f'<div class="news-blackout">{html.escape(news_msg)} — NEW LIMIT ORDERS PAUSED</div>', unsafe_allow_html=True)

    # HERO
    mode_eyebrow = feed_banner if st.session_state["data_mode"] == "Live Regulated Feed" else "DEMO MOCK MODE"
    fomc_tag = f" · FOMC: {fomc_phase}" if fomc_phase != FOMCPhase.NORMAL else ""
    st.markdown(
        f'<div class="hero-header"><div class="hero-eyebrow">● {html.escape(mode_eyebrow)}{html.escape(fomc_tag)}</div>'
        f'<h1 class="hero-title">Adaptive Trading Signal Desk</h1>'
        f'<div class="hero-sub">3-TF Limit Engine + FOMC Advantage + News Blackout + Adaptive Brain + Session Memory + Stale Detection · ≤ 2% Risk</div></div>',
        unsafe_allow_html=True,
    )

    # ACTION BAR
    c_step, c_scan = st.columns([1, 1])
    with c_step:
        btn_txt = "⚡ Step Mock Price" if st.session_state["data_mode"] == "Demo Mock Mode" else "↻ Monitor & Scan Limits"
        if st.button(btn_txt, type="primary", key="btn_scan", **_stretch_kwargs(st.button)):
            if st.session_state["data_mode"] == "Live Regulated Feed":
                fetch_all_regulated_markets.clear()
            st.session_state["scan_tick"] += 1
            st.session_state["pending_calc_sync"] = st.session_state["selected_asset"]
            st.rerun()
    with c_scan:
        cats = ["All Regulated", "Major Forex", "Commodities", "Indices"]
        st.session_state["category_filter"] = st.selectbox("Filter", cats, index=cats.index(st.session_state["category_filter"]), label_visibility="collapsed", key="sel_cat")

    sniper_desc = '<strong>🎯 LIMIT-ONLY SNIPER ENGINE ACTIVE:</strong> TP2 wins auto-archive. Stale signals flagged ⚠.'
    if fomc_phase == FOMCPhase.PRE_SNIPER:
        sniper_desc = '<strong>🎯 FOMC PRE-SNIPER MODE:</strong> Widened entry buffers · Tighter SL · Max 1 concurrent pair · Blackout in 15m.'
    elif fomc_phase == FOMCPhase.BLACKOUT:
        sniper_desc = '<strong>🔴 FOMC BLACKOUT ACTIVE:</strong> All new signals paused until post-release momentum window opens.'
    elif fomc_phase == FOMCPhase.POST_MOMENTUM:
        sniper_desc = '<strong>📈 FOMC POST-MOMENTUM MODE:</strong> Lowered gate · 2× ATR SL · Reduced size for exact 2% risk · Capturing trend.'
    st.markdown(f'<div class="sniper-banner">{sniper_desc}</div>', unsafe_allow_html=True)

    # SETTINGS
    api_badge = "TWELVE DATA CONNECTED" if active_api_key else "ADD FREE TWELVE DATA API KEY"
    with st.expander(f"⚙️ Settings ({api_badge})", expanded=False):
        k1, k2 = st.columns(2)
        with k1:
            st.session_state["account_capital"] = st.number_input("Capital ($)", min_value=100.0, max_value=10_000_000.0, value=float(st.session_state["account_capital"]), step=500.0, format="%.2f", key="in_cap")
        with k2:
            st.session_state["risk_pct"] = st.slider("Risk % (≤ 2%)", min_value=0.25, max_value=2.00, value=float(st.session_state["risk_pct"]), step=0.25, format="%.2f%%", key="sl_risk")
        m1, m2 = st.columns(2)
        with m1:
            modes = ["Live Regulated Feed", "Demo Mock Mode"]
            selected_mode = st.selectbox("Data Mode", modes, index=modes.index(st.session_state["data_mode"]), key="sel_mode")
            if selected_mode != st.session_state["data_mode"]:
                st.session_state["data_mode"] = selected_mode
                st.session_state["pending_calc_sync"] = st.session_state["selected_asset"]
                st.rerun()
        with m2:
            cd_opts = [5, 15, 30, 60]
            cur_cd = int(st.session_state["cooldown_minutes"])
            st.session_state["cooldown_minutes"] = st.selectbox("Cooldown", cd_opts, index=cd_opts.index(cur_cd) if cur_cd in cd_opts else 1, format_func=lambda x: f"{x} min", key="sel_cd")
        if not secret_key:
            st.text_input("Twelve Data API Key", type="password", key="td_api_key_input", placeholder="Paste free key from twelvedata.com...")

    if live_notes and st.session_state["data_mode"] == "Live Regulated Feed":
        with st.expander(f"Feed Notes ({len(live_notes)})", expanded=False):
            for n in live_notes: st.write(f"- {n}")

    # COMPUTE SETS
    cat = st.session_state["category_filter"]
    filtered = [s for s in active_dataset if cat == "All Regulated" or s.spec.category == cat]
    trades_list = journal.get("trades", [])
    stale_map: Dict[str, Tuple[bool, str]] = {}
    for t in trades_list:
        if t.get("status") in ("PENDING LIMIT", "ACTIVE"):
            tr = TradeRecord(**t)
            if tr.is_stale():
                stale_map[tr.asset] = (True, tr.staleness_label())

    all_qualified = sorted(
        [s for s in filtered if s.scoring.all_3_tfs_aligned and s.scoring.total_score >= get_adaptive_threshold(s.asset, mem, fomc_phase)],
        key=lambda x: x.scoring.total_score, reverse=True,
    )
    fresh_snaps = [s for s in all_qualified if s.asset not in stale_map]
    stale_snaps = [s for s in all_qualified if s.asset in stale_map]
    blocked_snaps = [s for s in filtered if not s.scoring.all_3_tfs_aligned or s.scoring.total_score < get_adaptive_threshold(s.asset, mem, fomc_phase)]

    open_trades = [t for t in trades_list if t.get("status") in ("PENDING LIMIT", "ACTIVE")]
    tp1_hits = sum(1 for t in trades_list if t.get("tp1_hit"))
    tp2_hits = sum(1 for t in trades_list if t.get("tp2_hit"))
    sl_hits = sum(1 for t in trades_list if t.get("sl_hit"))

    display_snaps = fresh_snaps + stale_snaps
    if display_snaps and st.session_state["selected_asset"] not in {s.asset for s in display_snaps}:
        st.session_state["selected_asset"] = display_snaps[0].asset

    top_asset = fresh_snaps[0].asset if fresh_snaps else (stale_snaps[0].asset if stale_snaps else "None")
    top_sub = f"{fresh_snaps[0].order_type} · {fresh_snaps[0].scoring.total_score}/100" if fresh_snaps else "Waiting for fresh alignment"

    # KPI TILES
    max_conc = get_fomc_max_concurrent(fomc_phase)
    st.markdown(
        f'<div class="kpi-grid">'
        f'<div class="kpi-tile"><div class="kpi-label">Fresh Setups</div><div class="kpi-value">{len(fresh_snaps)}</div><div class="kpi-sub">Stale: {len(stale_snaps)} · Max Pairs: {max_conc}</div></div>'
        f'<div class="kpi-tile"><div class="kpi-label">Top Setup</div><div class="kpi-value">{html.escape(top_asset)}</div><div class="kpi-sub">{html.escape(top_sub)}</div></div>'
        f'<div class="kpi-tile"><div class="kpi-label">Results</div><div class="kpi-value">TP1:{tp1_hits} TP2:{tp2_hits}</div><div class="kpi-sub">SL:{sl_hits} · Total:{len(trades_list)}</div></div>'
        f'<div class="kpi-tile"><div class="kpi-label">Risk Cap</div><div class="kpi-value">{risk_dec*100:.2f}%</div><div class="kpi-sub">Max ${capital*risk_dec:,.2f}/trade</div></div>'
        f'</div>', unsafe_allow_html=True,
    )

    tab_sig, tab_trk, tab_brain, tab_calc, tab_mat = st.tabs(["🔴 Signals", "📋 Tracker", "🧠 Brain", "📐 Calc", "🛡️ Matrix"])

    # TAB 1: SIGNALS
    with tab_sig:
        st.caption(f"Scan: {active_dataset[0].timestamp_utc} · FOMC: {fomc_phase} · News: {'BLACKOUT' if news_blackout else 'Clear'}")
        if newly_logged:
            names = ", ".join(f"{t.asset} ({t.order_type})" for t in newly_logged)
            st.markdown(f'<div class="alert-red"><strong>New Limit Trade(s) Logged:</strong> {html.escape(names)}</div>', unsafe_allow_html=True)
        if not display_snaps:
            reason = "FOMC Blackout active" if fomc_phase == FOMCPhase.BLACKOUT else ("News blackout" if news_blackout else "No aligned setups meeting adaptive gate")
            st.markdown(f'<div class="alert-neutral"><strong>{reason}.</strong> Check Brain tab for thresholds.</div>', unsafe_allow_html=True)
        else:
            for snap in fresh_snaps:
                r = calculate_position_size(capital, snap.sl_distance_points, snap.spec.default_point_value, risk_dec, snap.tp1_distance_price, snap.tp2_distance_price)
                _, lock_msg, tracked = check_pair_signal_eligibility(snap.asset, journal, cooldown_min)
                agate = get_adaptive_threshold(snap.asset, mem, fomc_phase)
                is_sel = snap.asset == st.session_state["selected_asset"]
                render_signal_card(snap, r, is_sel, tracked, lock_msg, agate)
                lbl = f"✓ Selected: {snap.asset}" if is_sel else f"Inspect {snap.asset}"
                if st.button(lbl, key=f"sel_{snap.asset}", type="secondary" if is_sel else "primary", **_stretch_kwargs(st.button)):
                    st.session_state["selected_asset"] = snap.asset
                    st.session_state["pending_calc_sync"] = snap.asset
                    st.rerun()
            if stale_snaps:
                st.markdown("---")
                st.markdown("##### ⚠ Stale Signals")
                for snap in stale_snaps:
                    r = calculate_position_size(capital, snap.sl_distance_points, snap.spec.default_point_value, risk_dec, snap.tp1_distance_price, snap.tp2_distance_price)
                    _, lock_msg, tracked_raw = check_pair_signal_eligibility(snap.asset, journal, cooldown_min)
                    agate = get_adaptive_threshold(snap.asset, mem, fomc_phase)
                    is_sel = snap.asset == st.session_state["selected_asset"]
                    stale_info = stale_map.get(snap.asset, (False, ""))
                    tracked_with_stale = dict(tracked_raw) if tracked_raw else {}
                    tracked_with_stale["_stale"] = stale_info[0]
                    tracked_with_stale["_stale_msg"] = stale_info[1]
                    render_signal_card(snap, r, is_sel, tracked_with_stale if tracked_with_stale else None, lock_msg, agate)
                    lbl = f"✓ Selected: {snap.asset} (Stale)" if is_sel else f"Inspect {snap.asset} (Stale)"
                    if st.button(lbl, key=f"sel_stale_{snap.asset}", type="secondary" if is_sel else "primary", **_stretch_kwargs(st.button)):
                        st.session_state["selected_asset"] = snap.asset
                        st.session_state["pending_calc_sync"] = snap.asset
                        st.rerun()

        sel_snap = snaps_map.get(st.session_state["selected_asset"], display_snaps[0] if display_snaps else active_dataset[0])
        sel_risk = calculate_position_size(capital, sel_snap.sl_distance_points, sel_snap.spec.default_point_value, risk_dec, sel_snap.tp1_distance_price, sel_snap.tp2_distance_price)
        rationale = build_audio_rationale(sel_snap, sel_risk, mem, fomc_phase)
        st.markdown("---")
        st.subheader(f"🎯 Rationale — {sel_snap.asset}")
        st.text_area("Audio Script", value=rationale, height=175, key=f"rat_{sel_snap.asset}_{st.session_state['scan_tick']}")
        render_audio_player(rationale)

        if blocked_snaps:
            st.markdown("---")
            st.markdown("##### Filtered Out")
            for b in blocked_snaps[:5]:
                agate = get_adaptive_threshold(b.asset, mem, fomc_phase)
                st.markdown(f'<div class="alert-neutral"><strong>{html.escape(b.asset)}</strong> · Score {b.scoring.total_score}/100 (Gate: {agate}) — {html.escape(b.scoring.alignment_summary)}</div>', unsafe_allow_html=True)

    # TAB 2: TRACKER
    with tab_trk:
        st.subheader("Trade Tracker")
        st.markdown(f'<div class="kpi-grid"><div class="kpi-tile"><div class="kpi-label">Open</div><div class="kpi-value">{len(open_trades)}</div></div><div class="kpi-tile"><div class="kpi-label">TP1 ✓</div><div class="kpi-value">{tp1_hits}</div></div><div class="kpi-tile"><div class="kpi-label">TP2 ✓</div><div class="kpi-value">{tp2_hits}</div></div><div class="kpi-tile"><div class="kpi-label">SL ✕</div><div class="kpi-value">{sl_hits}</div></div></div>', unsafe_allow_html=True)
        if not trades_list:
            st.markdown('<div class="alert-neutral">No trades logged yet.</div>', unsafe_allow_html=True)
        else:
            st.markdown("##### Open Trades")
            for i, t in enumerate(reversed(trades_list)):
                if t.get("status") in ("PENDING LIMIT", "ACTIVE"):
                    render_trade_record_card(t, len(trades_list) - i)
            st.markdown("##### Resolved History")
            for i, t in enumerate(reversed(trades_list)):
                if t.get("status") not in ("PENDING LIMIT", "ACTIVE"):
                    render_trade_record_card(t, len(trades_list) - i)
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            if open_trades:
                pick = st.selectbox("Close Trade", range(len(open_trades)), format_func=lambda x: f"{open_trades[x]['asset']} ({open_trades[x]['status']})", key="sel_close")
                if st.button("Close Now", key="btn_close", **_stretch_kwargs(st.button)):
                    open_trades[pick]["status"] = "CLOSED MANUAL"; open_trades[pick]["closed_at_utc"] = _now_utc_str(); open_trades[pick]["closed_ts"] = time.time()
                    save_trade_journal(journal); st.rerun()
        with col_m2:
            if st.button("🗑 Reset Journal", key="btn_reset", **_stretch_kwargs(st.button)):
                save_trade_journal({"trades": [], "scan_count": 0}); st.rerun()

    # TAB 3: BRAIN
    with tab_brain:
        st.subheader("🧠 Adaptive Brain + FOMC Status")
        st.markdown(f'<div class="brain-panel"><div class="brain-title">Current FOMC Phase</div><div style="color:{"#FCA5A5" if fomc_phase != FOMCPhase.NORMAL else "#CBD5E1"};font-weight:700;font-size:1rem;">{html.escape(fomc_msg)}</div></div>', unsafe_allow_html=True)
        st.markdown('<div class="brain-panel"><div class="brain-title">Per-Asset Adaptive Thresholds</div>', unsafe_allow_html=True)
        for asset in ASSET_SPECS:
            thresh = get_adaptive_threshold(asset, mem, fomc_phase)
            faults = sum(1 for f in mem.get("fault_history", []) if f.get("asset") == asset)
            bar_color = "#EF4444" if thresh > BASE_MIN_SIGNAL_SCORE else "#DC2626"
            st.markdown(f'<div style="margin-bottom:8px;"><span style="color:#F8FAFC;font-weight:700;">{asset}</span>: <span style="color:{bar_color};font-weight:800;">{thresh}/100</span> · Faults: {faults}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('<div class="brain-panel"><div class="brain-title">Session Performance (incl. FOMC_SESSION)</div>', unsafe_allow_html=True)
        has_data = False
        for asset in ASSET_SPECS:
            sessions = mem.get("session_stats", {}).get(asset, {})
            if sessions:
                has_data = True
                for sess, stats in sessions.items():
                    w, l = stats.get("wins", 0), stats.get("losses", 0)
                    total = w + l
                    wr = (w / total * 100) if total > 0 else 0
                    color = "#F87171" if wr >= 50 else "#94A3B8"
                    is_fomc = "🏛️" if sess == "FOMC_SESSION" else ""
                    st.markdown(f'<div style="margin-bottom:4px;"><span style="color:#F8FAFC;font-weight:600;">{is_fomc} {asset} · {sess}</span>: <span style="color:{color};font-weight:800;">{w}W / {l}L ({wr:.0f}%)</span></div>', unsafe_allow_html=True)
        if not has_data:
            st.markdown('<div style="color:#94A3B8;">No session data yet.</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('<div class="brain-panel"><div class="brain-title">Recent Faults</div>', unsafe_allow_html=True)
        faults = mem.get("fault_history", [])
        if faults:
            for f in reversed(faults[-10:]):
                st.markdown(f'<div style="margin-bottom:4px;color:#CBD5E1;font-size:.82rem;"><span style="color:#FCA5A5;font-weight:700;">{f.get("asset","")}</span> · {f.get("fault","")} · {f.get("ts","")}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="color:#94A3B8;">No faults recorded.</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # TAB 4: CALCULATOR
    with tab_calc:
        st.subheader("Position Size Calculator")
        st.markdown('<div class="formula-card"><div class="formula-title">Strict 2% Risk</div><div class="formula-code">Size = (Capital × 0.02) / (SL Dist × Point Value)</div></div>', unsafe_allow_html=True)
        chosen = st.selectbox("Asset", list(ASSET_SPECS.keys()), key="calc_asset")
        apply_pending_calculator_sync(snaps_map)
        spec = ASSET_SPECS[chosen]
        sv = st.session_state["calc_sync_version"]
        r1, r2 = st.columns(2)
        with r1:
            c_cap = st.number_input("Capital ($)", min_value=100.0, max_value=10_000_000.0, value=float(st.session_state["account_capital"]), step=500.0, key="c_cap")
            c_ent = st.number_input("Limit Entry", value=float(st.session_state["calc_entry"]), format=f"%.{spec.decimals}f", step=spec.point_size*5.0, key=f"c_ent_{chosen}_{sv}")
            c_tp1 = st.number_input("TP1", value=float(st.session_state["calc_tp1"]), format=f"%.{spec.decimals}f", step=spec.point_size*5.0, key=f"c_tp1_{chosen}_{sv}")
        with r2:
            c_risk = st.slider("Risk % (≤ 2%)", min_value=0.25, max_value=2.00, value=float(st.session_state["risk_pct"]), step=0.25, format="%.2f%%", key="c_risk")
            c_sl = st.number_input("Stop Loss", value=float(st.session_state["calc_sl"]), format=f"%.{spec.decimals}f", step=spec.point_size*5.0, key=f"c_sl_{chosen}_{sv}")
            c_tp2 = st.number_input("TP2", value=float(st.session_state["calc_tp2"]), format=f"%.{spec.decimals}f", step=spec.point_size*5.0, key=f"c_tp2_{chosen}_{sv}")
        c_pv = st.number_input(f"Point Value", min_value=0.10, max_value=100_000.0, value=float(st.session_state["calc_point_value"]), step=5.0, format="%.2f", key=f"c_pv_{chosen}_{sv}")
        direction = "BUY" if c_tp1 >= c_ent else "SELL"
        sl_ok = (direction == "BUY" and c_sl < c_ent) or (direction == "SELL" and c_sl > c_ent)
        if not sl_ok:
            st.markdown(f'<div class="alert-red"><strong>Invalid SL Side for {direction}</strong></div>', unsafe_allow_html=True)
        else:
            sl_pts = round(abs(c_ent - c_sl) / spec.point_size, 2)
            res = calculate_position_size(c_cap, sl_pts, c_pv, c_risk / 100.0, abs(c_tp1 - c_ent), abs(c_tp2 - c_ent))
            st.markdown(f'<div class="kpi-grid"><div class="kpi-tile"><div class="kpi-label">Safe Size</div><div class="kpi-value">{res.safe_position_size:.2f}</div></div><div class="kpi-tile"><div class="kpi-label">Risk</div><div class="kpi-value">${res.actual_dollar_risk:,.2f}</div><div class="kpi-sub">{res.actual_risk_pct*100:.2f}%</div></div><div class="kpi-tile"><div class="kpi-label">SL Dist</div><div class="kpi-value">{res.sl_distance_points:.2f}</div></div><div class="kpi-tile"><div class="kpi-label">TP2 Profit</div><div class="kpi-value">${res.profit_tp2:,.2f}</div><div class="kpi-sub">{res.rr_tp2:.1f}R</div></div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="formula-card"><div class="formula-code">{html.escape(res.formula_expression)}</div></div>', unsafe_allow_html=True)
            if res.warning_note:
                st.markdown(f'<div class="alert-red">{html.escape(res.warning_note)}</div>', unsafe_allow_html=True)

    # TAB 5: MATRIX
    with tab_mat:
        st.subheader("3-TF Scanner Matrix")
        matrix_df = build_scanner_dataframe(active_dataset, capital, risk_dec, journal, cooldown_min, mem, fomc_phase)
        st.markdown(render_market_table_html(matrix_df), unsafe_allow_html=True)
        with st.expander("Raw DataFrame", expanded=False):
            st.dataframe(matrix_df, hide_index=True, **_stretch_kwargs(st.dataframe))
        st.markdown("---")
        st.subheader("Regulated Market Guardrail")
        test_sym = st.text_input("Test Ticker", value="XAUUSD", key="guardrail_input")
        ok, verdict = validate_regulated_market(test_sym)
        if ok:
            st.markdown(f'<div class="formula-card"><div class="formula-code">{html.escape(verdict)}</div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="alert-red"><strong>Rejected:</strong> {html.escape(verdict)}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
