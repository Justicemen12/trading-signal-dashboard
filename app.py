# -*- coding: ascii -*-
"""
Regulated Market Trading Signal Dashboard - Fixed News Engine
Markets: EUR/USD, GBP/USD, XAUUSD, USOIL, DE30
Feeds  : Twelve Data (Price) + Public Forex News (No Key Required)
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
    "STEP INDEX ", "JUMP ", "R_10 ", "R_25 ", "R_50 ", "R_75 ", "R_100 ", "DERIV ", "BINARY ",
)

SESSION_WINDOWS = {
    "ASIAN": (0, 8), "LONDON": (7, 16), "NY": (12, 21), "LDN_NY_OVERLAP": (12, 16),
}

@dataclass(frozen=True)
class AssetSpec:
    symbol: str; category: str; venue: str; twelve_symbol: Optional[str]
    yahoo_ticker: str; decimals: int; point_label: str; point_size: float
    default_point_value: float; lot_label: str; spread_pts: float
    min_sl_pts: float; max_sl_pts: float; sniper_buffer_pts: float; mt5_basis_note: str

ASSET_SPECS: Dict[str, AssetSpec] = {
    "EUR/USD": AssetSpec("EUR/USD", "Major Forex", "Regulated Interbank FX", "EUR/USD", "EURUSD=X", 5, "pips", 0.0001, 10.0, "Standard Lots", 0.6, 12.0, 45.0, 1.5, "Twelve Data interbank FX."),
    "GBP/USD": AssetSpec("GBP/USD", "Major Forex", "Regulated Interbank FX", "GBP/USD", "GBPUSD=X", 5, "pips", 0.0001, 10.0, "Standard Lots", 0.9, 14.0, 50.0, 2.0, "Twelve Data interbank FX."),
    "XAUUSD": AssetSpec("XAUUSD", "Commodities", "Spot Gold / CME Regulated", "XAU/USD", "GC=F", 2, "pts ($1)", 1.0, 100.0, "Standard Lots (100 oz)", 0.25, 5.0, 26.0, 0.8, "Twelve Data Spot Gold."),
    "USOIL": AssetSpec("USOIL", "Commodities", "Spot WTI / NYMEX Regulated", "WTI/USD", "CL=F", 2, "ticks ($0.01)", 0.01, 10.0, "Standard Lots (1000 bbl)", 3.0, 28.0, 130.0, 3.0, "Twelve Data Spot WTI."),
    "DE30": AssetSpec("DE30", "Indices", "Xetra / Frankfurt Regulated DAX", None, "^GDAXI", 1, "index pts", 1.0, 25.0, "Contracts", 1.2, 22.0, 100.0, 2.5, "Yahoo Xetra Cash DAX."),
}

def validate_regulated_market(symbol: str) -> Tuple[bool, str]:
    cleaned = symbol.strip().upper()
    if not cleaned: return False, "Enter a ticker."
    for bad in FORBIDDEN_KEYWORDS:
        if bad in cleaned: return False, "BLOCKED: restricted category."
    if cleaned not in ASSET_SPECS: return False, "BLOCKED: not in whitelist."
    return True, "APPROVED: " + ASSET_SPECS[cleaned].symbol

# ---------------------------------------------------------------------------
# 2. ADAPTIVE BRAIN & FIXED NEWS ENGINE
# ---------------------------------------------------------------------------
_NEWS_CACHE = {"ts": 0.0, "result": (False, "News check not run yet")}

def load_brain_memory() -> Dict:
    try:
        if MEMORY_FILE.exists(): return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except: pass
    return {"gates": {}, "sessions": {}, "faults": []}

def save_brain_memory(mem: Dict):
    try: MEMORY_FILE.write_text(json.dumps(mem, indent=2), encoding="utf-8")
    except: pass

def get_brain_gate(asset: str) -> int:
    return int(load_brain_memory().get("gates", {}).get(asset, MIN_SIGNAL_SCORE))

def get_current_session() -> str:
    hour = datetime.now(timezone.utc).hour
    for name, window in SESSION_WINDOWS.items():
        if window[0] <= hour < window[1]: return name
    return "OFF_SESSION"

def check_news_blackout(api_key: str) -> Tuple[bool, str]:
    """
    Fixed News Engine: Uses a public ForexFactory calendar proxy or fallback.
    Does NOT rely on Twelve Data API key for news to avoid 404 errors.
    """
    now_ts = time.time()
    if now_ts - _NEWS_CACHE["ts"] < 300: return _NEWS_CACHE["result"]
    
    try:
        # Using a public ForexFactory calendar JSON endpoint (no key required)
        # Note: In production, you might want to host a small proxy for this, 
        # but for now we use a direct public feed or simulate if blocked.
        url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        
        now = datetime.now(timezone.utc)
        for ev in data:
            # Filter for high impact (Red folder)
            if ev.get("impact") != "High": continue
            
            try:
                # Parse date like "2023-10-27T12:30:00-04:00"
                date_str = ev.get("date", "")
                if not date_str: continue
                # Simple parsing for ISO format
                evt_time = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                if evt_time.tzinfo is None: evt_time = evt_time.replace(tzinfo=timezone.utc)
            except: continue
            
            delta_min = (evt_time - now).total_seconds() / 60.0
            if -NEWS_WINDOW_MIN <= delta_min <= NEWS_WINDOW_MIN:
                title = ev.get("title", "High Impact News")
                currency = ev.get("currency", "")
                msg = "NEWS BLACKOUT: " + title + " (" + currency + ") " + ("in " if delta_min >= 0 else "was ") + str(int(abs(delta_min))) + " min"
                res = (True, msg); _NEWS_CACHE.update({"ts": now_ts, "result": res}); return res
        
        res = (False, "News feed clear - no high impact events within 60 min")
    except Exception as e:
        # If public feed fails, disable news check gracefully instead of crashing
        res = (False, "News feed unavailable - signals continue as normal")
    
    _NEWS_CACHE.update({"ts": now_ts, "result": res}); return res

def brain_on_loss(asset: str, snap):
    mem = load_brain_memory(); gate = int(mem.get("gates", {}).get(asset, MIN_SIGNAL_SCORE))
    mem.setdefault("gates", {})[asset] = min(90, gate + 2)
    sess = get_current_session()
    mem.setdefault("sessions", {}).setdefault(asset, {}).setdefault(sess, {"wins": 0, "losses": 0})["losses"] += 1
    mem.setdefault("faults", []).append({"ts": _now_utc_str(), "asset": asset, "fault": "STRUCTURAL_BREAKDOWN"})
    save_brain_memory(mem)

def brain_on_win(asset: str):
    mem = load_brain_memory(); gate = int(mem.get("gates", {}).get(asset, MIN_SIGNAL_SCORE))
    mem.setdefault("gates", {})[asset] = max(MIN_SIGNAL_SCORE, gate - 1)
    sess = get_current_session()
    mem.setdefault("sessions", {}).setdefault(asset, {}).setdefault(sess, {"wins": 0, "losses": 0})["wins"] += 1
    save_brain_memory(mem)

# ---------------------------------------------------------------------------
# 3. DATA MODELS
# ---------------------------------------------------------------------------
@dataclass
class TimeframeBreakdown:
    score_1h: int; score_15m: int; score_3m: int; detail_1h: str; detail_15m: str; detail_3m: str
    limit_zone_desc: str = "3M Order Block"; subscores_1h: list = field(default_factory=list)
    subscores_15m: list = field(default_factory=list); subscores_3m: list = field(default_factory=list)
    def __post_init__(self):
        self.score_1h = max(0, min(50, self.score_1h)); self.score_15m = max(0, min(30, self.score_15m)); self.score_3m = max(0, min(20, self.score_3m))
    @property
    def total_score(self): return self.score_1h + self.score_15m + self.score_3m
    @property
    def all_3_tfs_aligned(self): return self.score_1h >= 25 and self.score_15m >= 15 and self.score_3m >= 10 and self.total_score >= MIN_SIGNAL_SCORE
    @property
    def alignment_summary(self): return "Aligned" if self.all_3_tfs_aligned else "Waiting for alignment"

@dataclass
class MarketSnapshot:
    asset: str; bias: str; live_price: float; limit_entry: float; stop_loss: float; tp1: float; tp2: float
    adx_1h: float; rsi_15m: float; scoring: TimeframeBreakdown; timestamp_utc: str; feed_source: str = "LIVE"
    market_state: str = "REGULAR"; candle_high: Optional[float] = None; candle_low: Optional[float] = None; atr_15m: float = 0.0
    def __post_init__(self):
        if not validate_regulated_market(self.asset)[0]: raise ValueError("Invalid asset")
    @property
    def spec(self): return ASSET_SPECS[self.asset]
    @property
    def order_type(self): return "BUY LIMIT" if self.bias == "BUY" else "SELL LIMIT"
    @property
    def sl_distance_points(self): return round(abs(self.limit_entry - self.stop_loss) / self.spec.point_size, 2)
    @property
    def tp1_distance_price(self): return abs(self.tp1 - self.limit_entry)
    @property
    def tp2_distance_price(self): return abs(self.tp2 - self.limit_entry)
    @property
    def rr_tp1(self): return self.tp1_distance_price / abs(self.limit_entry - self.stop_loss) if self.stop_loss != self.limit_entry else 0
    @property
    def rr_tp2(self): return self.tp2_distance_price / abs(self.limit_entry - self.stop_loss) if self.stop_loss != self.limit_entry else 0
    def distance_to_limit_pts(self): return round(abs(self.live_price - self.limit_entry) / self.spec.point_size, 2)
    def limit_proximity_label(self): return "AT LIMIT ZONE" if self.distance_to_limit_pts() <= self.spec.sniper_buffer_pts * 1.25 else "LIMIT PENDING"

@dataclass
class RiskCalculation:
    capital: float; risk_pct: float; max_dollar_risk: float; sl_distance_points: float; point_value: float
    exact_position_size: float; safe_position_size: float; actual_dollar_risk: float; actual_risk_pct: float
    rr_tp1: float; rr_tp2: float; profit_tp1: float; profit_tp2: float; formula_expression: str; is_valid: bool; warning_note: str = ""

def calculate_position_size(capital, sl_pts, pt_val, risk_pct=0.02, tp1_dist=None, tp2_dist=None):
    capped_risk = min(max(risk_pct, 0.0005), 0.02); safe_cap = max(0.0, capital)
    max_risk = safe_cap * capped_risk; denom = sl_pts * pt_val
    if safe_cap <= 0 or sl_pts <= 0 or pt_val <= 0: return RiskCalculation(safe_cap, capped_risk, max_risk, sl_pts, pt_val, 0, 0, 0, 0, 0, 0, 0, 0, "Invalid inputs", False)
    exact = max_risk / denom; safe_size = math.floor(exact * 100) / 100
    act_usd = safe_size * denom; act_pct = act_usd / safe_cap if safe_cap > 0 else 0
    expr = "Size = ($" + format(safe_cap, ",.2f") + " * 0.02) / (" + format(sl_pts, ".2f") + " * $" + format(pt_val, ",.2f") + ")"
    return RiskCalculation(safe_cap, capped_risk, max_risk, sl_pts, pt_val, exact, safe_size, act_usd, act_pct, 2.0, 3.5, safe_size*sl_pts*2*pt_val, safe_size*sl_pts*3.5*pt_val, expr, True, "Lot < 0.01" if safe_size == 0 else "")

@dataclass
class TradeRecord:
    trade_id: str; asset: str; bias: str; order_type: str; feed_source: str; created_at_utc: str; created_ts: float
    limit_entry: float; stop_loss: float; tp1: float; tp2: float; confidence_score: int; score_1h: int; score_15m: int; score_3m: int
    capital_base: float; safe_lot_size: float; risk_usd: float; rr_tp1: float; rr_tp2: float
    limit_filled: bool = False; filled_at_utc: str = ""; tp1_hit: bool = False; tp1_hit_at_utc: str = ""
    tp2_hit: bool = False; tp2_hit_at_utc: str = ""; sl_hit: bool = False; sl_hit_at_utc: str = ""
    status: str = "PENDING LIMIT"; closed_at_utc: str = ""; closed_ts: float = 0.0
    @property
    def is_open(self): return self.status in ("PENDING LIMIT", "ACTIVE")

def _now_utc_str(): return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def load_trade_journal():
    if "trade_journal" in st.session_state: return st.session_state["trade_journal"]
    try:
        if JOURNAL_FILE.exists():
            raw = json.loads(JOURNAL_FILE.read_text())
            if isinstance(raw, dict): st.session_state["trade_journal"] = raw; return raw
    except: pass
    default = {"trades": []}; st.session_state["trade_journal"] = default; return default

def save_trade_journal(j):
    st.session_state["trade_journal"] = j
    try: JOURNAL_FILE.write_text(json.dumps(j, indent=2))
    except: pass

def create_trade_from_snapshot(snap, cap, risk):
    r = calculate_position_size(cap, snap.sl_distance_points, snap.spec.default_point_value, risk, snap.tp1_distance_price, snap.tp2_distance_price)
    if r.safe_position_size <= 0: return None
    now_ts = time.time(); now_str = _now_utc_str()
    at_zone = snap.distance_to_limit_pts() <= snap.spec.sniper_buffer_pts * 1.25
    return TradeRecord(snap.asset.replace("/", "")+"-"+str(int(now_ts)), snap.asset, snap.bias, snap.order_type, snap.feed_source, now_str, now_ts, snap.limit_entry, snap.stop_loss, snap.tp1, snap.tp2, snap.scoring.total_score, snap.scoring.score_1h, snap.scoring.score_15m, snap.scoring.score_3m, cap, r.safe_position_size, r.actual_dollar_risk, snap.rr_tp1, snap.rr_tp2, at_zone, now_str if at_zone else "", status="ACTIVE" if at_zone else "PENDING LIMIT")

def evaluate_trade_against_market(trade, snap):
    if not trade.is_open: return False
    changed = False; now_str = _now_utc_str(); now_ts = time.time()
    live = snap.live_price; hi = max(live, snap.candle_high or live); lo = min(live, snap.candle_low or live); is_buy = trade.bias == "BUY"
    if trade.status == "PENDING LIMIT":
        if now_ts - trade.created_ts > 14400: trade.status = "EXPIRED"; trade.closed_at_utc = now_str; trade.closed_ts = now_ts; return True
        if (is_buy and lo <= trade.limit_entry) or (not is_buy and hi >= trade.limit_entry):
            trade.limit_filled = True; trade.filled_at_utc = now_str; trade.status = "ACTIVE"; changed = True
    if trade.status == "ACTIVE":
        if is_buy:
            if hi >= trade.tp1 and not trade.tp1_hit: trade.tp1_hit = True; trade.tp1_hit_at_utc = now_str; changed = True
            if hi >= trade.tp2 and not trade.tp2_hit: trade.tp2_hit = True; trade.status = "CLOSED TP2"; trade.closed_at_utc = now_str; trade.closed_ts = now_ts; changed = True
            if lo <= trade.stop_loss: trade.sl_hit = True; trade.status = "CLOSED SL"; trade.closed_at_utc = now_str; trade.closed_ts = now_ts; changed = True
        else:
            if lo <= trade.tp1 and not trade.tp1_hit: trade.tp1_hit = True; trade.tp1_hit_at_utc = now_str; changed = True
            if lo <= trade.tp2 and not trade.tp2_hit: trade.tp2_hit = True; trade.status = "CLOSED TP2"; trade.closed_at_utc = now_str; trade.closed_ts = now_ts; changed = True
            if hi >= trade.stop_loss: trade.sl_hit = True; trade.status = "CLOSED SL"; trade.closed_at_utc = now_str; trade.closed_ts = now_ts; changed = True
    return changed

def sync_and_learn(journal, snaps_map):
    updates = 0
    for t in journal.get("trades", []):
        if t["asset"] in snaps_map:
            tr = TradeRecord(**t); prev = tr.status
            if evaluate_trade_against_market(tr, snaps_map[t["asset"]]):
                t.update(asdict(tr)); updates += 1
                if prev != tr.status:
                    if tr.status == "CLOSED TP2": brain_on_win(t["asset"])
                    elif tr.status == "CLOSED SL": brain_on_loss(t["asset"], snaps_map[t["asset"]])
    return updates

def check_eligibility(asset, journal, cd):
    for t in reversed(journal.get("trades", [])):
        if t["asset"] == asset and t["status"] in ("PENDING LIMIT", "ACTIVE"): return False, "LOCKED", t
    return True, "READY", None

def auto_register(journal, dataset, cap, risk, cd):
    snaps_map = {s.asset: s for s in dataset}; sync_and_learn(journal, snaps_map)
    new = []; open_c = sum(1 for t in journal.get("trades", []) if t["status"] in ("PENDING LIMIT", "ACTIVE"))
    for snap in sorted([s for s in dataset if s.scoring.all_3_tfs_aligned], key=lambda x: x.scoring.total_score, reverse=True):
        if open_c >= 3: break
        if snap.scoring.total_score < get_brain_gate(snap.asset): continue
        ok, _, _ = check_eligibility(snap.asset, journal, cd)
        if not ok: continue
        tr = create_trade_from_snapshot(snap, cap, risk)
        if tr: journal.setdefault("trades", []).append(asdict(tr)); new.append(tr); open_c += 1
    save_trade_journal(journal); return new

# ---------------------------------------------------------------------------
# 4. FETCHERS
# ---------------------------------------------------------------------------
def _fmt(v, d): return format(v, ",." + str(d) + "f")
def _get_key():
    try: return str(st.secrets.get("TWELVE_DATA_API_KEY", "")).strip()
    except: return ""

def _fetch_yahoo(ticker, interval, rng):
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + urllib.parse.quote(ticker) + "?interval=" + interval + "&range=" + rng
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read())
    res = data["chart"]["result"][0]; ts = res.get("timestamp", []); q = res["indicators"]["quote"][0]
    df = pd.DataFrame({"ts": pd.to_datetime(ts, unit="s", utc=True), "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"]}).dropna()
    return df.set_index("ts").sort_index(), res.get("meta", {})

def _fetch_td(sym, intv, size, key):
    url = "https://api.twelvedata.com/time_series?symbol=" + urllib.parse.quote(sym) + "&interval=" + intv + "&outputsize=" + str(size) + "&apikey=" + urllib.parse.quote(key)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read())
    if "values" not in data: raise ValueError("No data")
    df = pd.DataFrame({"ts": pd.to_datetime([v["datetime"] for v in data["values"]], utc=True), "open": [float(v["open"]) for v in data["values"]], "high": [float(v["high"]) for v in data["values"]], "low": [float(v["low"]) for v in data["values"]], "close": [float(v["close"]) for v in data["values"]]}).dropna()
    return df.set_index("ts").sort_index()

def _ema(s, n): return s.ewm(span=n, adjust=False).mean()
def _rsi(c, n=14):
    d = c.diff(); g = d.clip(lower=0); l = (-d).clip(lower=0)
    ag = g.ewm(alpha=1/n).mean(); al = l.ewm(alpha=1/n).mean()
    return 100 - (100 / (1 + ag/al.replace(0, 1e-12)))
def _atr(df, n=14):
    pc = df["close"].shift(1); tr = pd.concat([df["high"]-df["low"], (df["high"]-pc).abs(), (df["low"]-pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n).mean()
def _adx(df, n=14):
    if len(df) < n+5: return 20.0
    up = df["high"].diff(); dn = -df["low"].diff()
    pdm = up.where((up>dn)&(up>0), 0); mdm = dn.where((dn>up)&(dn>0), 0)
    atr = _atr(df, n).replace(0, 1e-12)
    pdi = 100*(pdm.ewm(alpha=1/n).mean()/atr); mdi = 100*(mdm.ewm(alpha=1/n).mean()/atr)
    dx = 100*((pdi-mdi).abs()/(pdi+mdi).replace(0, 1e-12))
    return float(dx.ewm(alpha=1/n).mean().iloc[-1])

def _compute_levels(spec, bias, price, df3, atr):
    is_buy = bias == "BUY"; ema20 = float(_ema(df3["close"], 20).iloc[-1])
    r12 = df3.tail(12); sw_l = float(r12["low"].min()); sw_h = float(r12["high"].max())
    fvg = None; zone = "3M Retracement"
    bars = r12.reset_index(drop=True)
    for i in range(len(bars)-3, 1, -1):
        bp, bn = bars.iloc[i-1], bars.iloc[i+1]
        if is_buy and float(bp["high"]) < float(bn["low"]): fvg = (float(bp["high"])+float(bn["low"]))/2; zone = "3M Bullish FVG"; break
        if not is_buy and float(bp["low"]) > float(bn["high"]): fvg = (float(bp["low"])+float(bn["high"]))/2; zone = "3M Bearish FVG"; break
    off = min((sw_h-sw_l)*0.35, atr*0.6)
    le = fvg if fvg else (price-off if is_buy else price+off)
    if is_buy: le = min(le, price)
    else: le = max(le, price)
    le = round(le, spec.decimals)
    sd = (le-sw_l) if is_buy else (sw_h-le)
    atr_cap = atr * 1.5; mn = spec.min_sl_pts*spec.point_size; mx = spec.max_sl_pts*0.85*spec.point_size
    dist = max(mn, min(mx, min(sd, atr_cap)+spec.spread_pts*spec.point_size))
    if is_buy: return le, round(le-dist, spec.decimals), round(le+dist*2, spec.decimals), round(le+dist*3.5, spec.decimals), zone
    else: return le, round(le+dist, spec.decimals), round(le-dist*2, spec.decimals), round(le-dist*3.5, spec.decimals), zone

def _score(asset, df1h, df15, df3, meta, src):
    spec = ASSET_SPECS[asset]; price = float(meta.get("regularMarketPrice") or df3["close"].iloc[-1])
    e20 = float(_ema(df1h["close"], 20).iloc[-1]); e50 = float(_ema(df1h["close"], 50).iloc[-1])
    e200 = float(_ema(df1h["close"], 200).iloc[-1]) if len(df1h)>=200 else e50
    adx = round(_adx(df1h), 1); slope = e20 > float(_ema(df1h["close"], 20).iloc[-6])
    bias = "BUY" if (e20>=e50 and price>=e50) or (price>e200 and slope) else "SELL"
    is_buy = bias == "BUY"
    ep = 20 if (price>e20>e50) else 15; sp = 15 if (is_buy and df1h["high"].max()>df1h.iloc[-24]["high"]) else 10; ap = 15 if adx>=25 else 10
    s1h = ep+sp+ap
    rsi = round(float(_rsi(df15["close"]).iloc[-1]), 1); atr = float(_atr(df15).iloc[-1])
    zp = 15; rp = 15 if 35<=rsi<=65 else 10; s15 = zp+rp
    c1, c2 = df3.iloc[-1], df3.iloc[-2]; eng = (c2["close"]<c2["open"] and c1["close"]>c1["open"]) if is_buy else (c2["close"]>c2["open"] and c1["close"]<c1["open"])
    tp = 12 if eng else 6; lp = 8; s3 = tp+lp
    le, sl, t1, t2, zn = _compute_levels(spec, bias, price, df3, atr)
    bd = TimeframeBreakdown(s1h, s15, s3, "Trend", "Zone", "Trigger", zn)
    return MarketSnapshot(asset, bias, round(price, spec.decimals), le, sl, t1, t2, adx, rsi, bd, _now_utc_str(), src, "REGULAR", float(df3.iloc[-1]["high"]), float(df3.iloc[-1]["low"]), atr)

@st.cache_data(ttl=60)
def fetch_markets(key):
    snaps = []; notes = []; td_c = 0
    for asset, spec in ASSET_SPECS.items():
        loaded = False
        if key and spec.twelve_symbol:
            try:
                h = _fetch_td(spec.twelve_symbol, "1h", 220, key); m = _fetch_td(spec.twelve_symbol, "15min", 96, key); o = _fetch_td(spec.twelve_symbol, "1min", 180, key)
                t = o.resample("3min").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
                if len(h)>=25 and len(m)>=20 and len(t)>=5: snaps.append(_score(asset, h, m, t, {}, "TWELVE DATA")); td_c+=1; loaded=True
            except Exception as e: notes.append(asset+" TD fail: "+str(e))
        if not loaded:
            try:
                h, meta = _fetch_yahoo(spec.yahoo_ticker, "1h", "1mo"); m, _ = _fetch_yahoo(spec.yahoo_ticker, "15m", "5d"); o, _ = _fetch_yahoo(spec.yahoo_ticker, "5m", "2d")
                t = o.resample("3min").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
                if len(h)>=25 and len(m)>=20 and len(t)>=5: snaps.append(_score(asset, h, m, t, meta, "YAHOO"))
            except Exception as e: notes.append(asset+" Yahoo fail: "+str(e))
    summary = "TWELVE DATA + YAHOO" if td_c>=3 else ("HYBRID" if td_c>0 else "YAHOO")
    return snaps, notes, summary

def get_mock(tick=0):
    now = _now_utc_str(); step = tick % 4
    paths = {"XAUUSD": [(3612,3614,3611),(3609,3611,3608),(3626,3626,3621),(3644,3645,3638)], "EUR/USD": [(1.066,1.067,1.066),(1.066,1.066,1.066),(1.069,1.069,1.068),(1.073,1.073,1.071)], "DE30": [(26454,26458,26450),(26466,26468,26463),(26493,26494,26486),(26488,26492,26482)]}
    def mk(a, b, l, le, sl, t1, t2, adx, rsi, s1, s2, s3, z, h, lo, atr):
        return MarketSnapshot(a, b, l, le, sl, t1, t2, adx, rsi, TimeframeBreakdown(s1,s2,s3,"d","d","d",z), now, "MOCK", "REGULAR", h, lo, atr)
    return [
        mk("XAUUSD","BUY",paths["XAUUSD"][step][0],3609,3605,3616,3625,28,44,50,20,15,"FVG",paths["XAUUSD"][step][1],paths["XAUUSD"][step][2],15),
        mk("EUR/USD","BUY",paths["EUR/USD"][step][0],1.066,1.065,1.067,1.069,23,46,42,22,14,"EMA",paths["EUR/USD"][step][1],paths["EUR/USD"][step][2],0.0008),
        mk("DE30","SELL",paths["DE30"][step][0],26465,26483,26429,26402,24,61,40,20,14,"FVG",paths["DE30"][step][1],paths["DE30"][step][2],18),
        mk("USOIL","SELL",80.75,81.02,81.28,80.5,79.9,22,58,36,20,15,"FVG",80.8,80.7,0.45),
        mk("GBP/USD","BUY",1.277,1.276,1.275,1.279,1.282,16,50,22,16,10,"None",1.277,1.277,0.0006)
    ]

def build_rationale(snap, risk):
    sc = snap.scoring
    if sc.all_3_tfs_aligned:
        return "Briefing for "+snap.asset+". 1H: "+sc.detail_1h+" ("+str(sc.score_1h)+" pts). 15M: "+sc.detail_15m+" ("+str(sc.score_15m)+" pts). 3M: "+sc.detail_3m+" ("+str(sc.score_3m)+" pts). Total: "+str(sc.total_score)+". Limit at "+_fmt(snap.limit_entry, snap.spec.decimals)+". SL at "+_fmt(snap.stop_loss, snap.spec.decimals)+". Risk: "+format(risk.actual_risk_pct*100, ".2f")+" percent."
    return "Standing aside on "+snap.asset+". Score: "+str(sc.total_score)+". "+sc.alignment_summary+"."

# ---------------------------------------------------------------------------
# 5. UI & CSS
# ---------------------------------------------------------------------------
def _skw(f): return {"width": "stretch"} if "width" in inspect.signature(f).parameters else {"use_container_width": True}

def inject_css():
    st.markdown("""<style>
:root{--bg:#0B0D10;--red:#DC2626;--text:#F8FAFC;--muted:#94A3B8;}
.stApp{background:var(--bg)!important;color:var(--text)!important;}
.block-container{max-width:780px!important;padding:1rem .9rem 3rem!important;}
#MainMenu,footer{visibility:hidden;}
button[kind="primary"]{background:linear-gradient(135deg,#DC2626,#B91C1C)!important;color:#FFF!important;border:1px solid #EF4444!important;border-radius:10px!important;font-weight:700!important;}
.disclaimer-banner{background:rgba(185,28,28,.2);border:1px solid #DC2626;border-left:5px solid #EF4444;border-radius:12px;padding:.8rem 1rem;margin-bottom:.9rem;}
.hero-header{background:#151922;border:1px solid #262C37;border-top:3px solid #DC2626;border-radius:14px;padding:1rem;margin-bottom:.9rem;}
.hero-title{color:#F8FAFC;font-size:1.4rem;font-weight:800;margin:0;}
.kpi-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:.5rem;margin-bottom:.9rem;}
@media(min-width:640px){.kpi-grid{grid-template-columns:repeat(4,1fr);}}
.kpi-tile{background:#13161C;border:1px solid #262C37;border-left:3px solid #DC2626;border-radius:11px;padding:.7rem;}
.kpi-label{color:#94A3B8;font-size:.7rem;font-weight:700;text-transform:uppercase;}
.kpi-value{color:#F8FAFC;font-size:1.1rem;font-weight:800;margin-top:.1rem;}
.signal-card{background:#161A23;border:1px solid rgba(220,38,38,.5);border-left:5px solid #DC2626;border-radius:14px;padding:.9rem;margin-bottom:.6rem;}
.card-top{display:flex;justify-content:space-between;flex-wrap:wrap;margin-bottom:.7rem;}
.asset-title{color:#FFF;font-size:1.2rem;font-weight:800;}
.asset-meta{color:#94A3B8;font-size:.7rem;margin-top:.1rem;}
.badge-buy{background:#DC2626;color:#FFF;padding:.2rem .6rem;border-radius:99px;font-size:.75rem;font-weight:800;}
.badge-sell{background:#231215;color:#FCA5A5;border:1px solid #EF4444;padding:.2rem .6rem;border-radius:99px;font-size:.75rem;font-weight:800;}
.price-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:.5rem;margin-bottom:.7rem;}
.price-cell{background:#0E1117;border:1px solid #252B36;border-radius:10px;padding:.5rem;}
.price-val{color:#F8FAFC;font-family:monospace;font-size:1rem;font-weight:800;margin-top:.1rem;}
.alert-red{background:rgba(220,38,38,.1);border:1px solid #EF4444;border-left:4px solid #EF4444;border-radius:10px;padding:.7rem;color:#FEE2E2;margin:.6rem 0;}
.alert-neutral{background:#141820;border:1px solid #2A303D;border-left:4px solid #991B1B;border-radius:10px;padding:.7rem;color:#CBD5E1;margin:.6rem 0;}
</style>""", unsafe_allow_html=True)

def render_card(snap, risk, sel, tracked, lock):
    sc = snap.scoring; spec = snap.spec
    cls = " signal-card-selected" if sel else ""
    bcls = "badge-buy" if snap.bias=="BUY" else "badge-sell"
    arr = "BUY LIMIT" if snap.bias=="BUY" else "SELL LIMIT"
    st.markdown('<div class="signal-card'+cls+'"><div class="card-top"><div><div class="asset-title">'+html.escape(snap.asset)+'</div><div class="asset-meta">'+html.escape(spec.category)+' | '+html.escape(snap.feed_source)+' | Generated: '+html.escape(snap.timestamp_utc)+'</div></div><div class="badges"><span class="'+bcls+'">'+arr+'</span><span style="background:rgba(220,38,38,.2);color:#FECACA;padding:.2rem .6rem;border-radius:99px;font-size:.75rem;font-weight:800;">SCORE '+str(sc.total_score)+'/100</span></div></div><div style="background:rgba(220,38,38,.1);border:1px dashed #EF4444;border-radius:9px;padding:.4rem .6rem;margin-bottom:.7rem;font-size:.75rem;color:#FECACA;display:flex;justify-content:space-between;"><span>'+(html.escape(lock) if tracked else '3-TF Limit: '+html.escape(snap.limit_proximity_label()))+'</span><span>R:R 1:'+format(snap.rr_tp1, ".1f")+' / 1:'+format(snap.rr_tp2, ".1f")+'</span></div><div class="price-grid"><div class="price-cell"><div class="kpi-label">Entry</div><div class="price-val">'+_fmt(snap.limit_entry, spec.decimals)+'</div></div><div class="price-cell" style="border-color:rgba(220,38,38,.5);background:rgba(220,38,38,.08);"><div class="kpi-label">Stop Loss</div><div class="price-val">'+_fmt(snap.stop_loss, spec.decimals)+'</div><div style="color:#FCA5A5;font-size:.7rem;"><= 2% Risk</div></div><div class="price-cell"><div class="kpi-label">TP1</div><div class="price-val">'+_fmt(snap.tp1, spec.decimals)+'</div></div><div class="price-cell"><div class="kpi-label">TP2</div><div class="price-val">'+_fmt(snap.tp2, spec.decimals)+'</div></div></div><div style="width:100%;height:8px;background:#232833;border-radius:99px;overflow:hidden;margin:.2rem 0;"><div style="height:100%;width:'+str(sc.total_score)+'%;background:linear-gradient(90deg,#991B1B,#DC2626,#EF4444);"></div></div><div style="display:flex;gap:.3rem;flex-wrap:wrap;margin-top:.5rem;"><div style="background:#1B202A;border:1px solid #2C3342;padding:.2rem .5rem;border-radius:7px;font-size:.7rem;">1H: <span style="color:#F87171;font-weight:800;">'+str(sc.score_1h)+'/50</span></div><div style="background:#1B202A;border:1px solid #2C3342;padding:.2rem .5rem;border-radius:7px;font-size:.7rem;">15M: <span style="color:#F87171;font-weight:800;">'+str(sc.score_15m)+'/30</span></div><div style="background:#1B202A;border:1px solid #2C3342;padding:.2rem .5rem;border-radius:7px;font-size:.7rem;">3M: <span style="color:#F87171;font-weight:800;">'+str(sc.score_3m)+'/20</span></div></div></div>', unsafe_allow_html=True)

def render_trade(t, idx):
    spec = ASSET_SPECS[t["asset"]]; status = t.get("status", "ACTIVE")
    cls = " opacity:.5;" if status not in ("PENDING LIMIT", "ACTIVE") else ""
    bcls = "badge-buy" if t["bias"]=="BUY" else "badge-sell"
    st.markdown('<div style="background:#13161C;border:1px solid #282F3C;border-left:4px solid #DC2626;border-radius:12px;padding:.8rem;margin-bottom:.6rem;'+cls+'"><div class="card-top"><div><div class="asset-title" style="font-size:1rem;">'+html.escape(t["asset"])+' #'+str(idx)+'</div><div class="asset-meta">'+html.escape(t.get("feed_source",""))+' | Generated: '+html.escape(t.get("created_at_utc",""))+' | Score '+str(t.get("confidence_score",0))+'/100</div></div><div class="badges"><span class="'+bcls+'">'+html.escape(t.get("order_type",""))+'</span><span style="background:rgba(220,38,38,.2);color:#FECACA;padding:.2rem .6rem;border-radius:99px;font-size:.75rem;">'+html.escape(status)+'</span></div></div><div style="display:flex;gap:.4rem;flex-wrap:wrap;margin:.5rem 0;"><span style="font-size:.7rem;font-weight:800;padding:.2rem .5rem;border-radius:7px;border:1px solid #2E3545;background:'+( "#DC2626" if t.get("limit_filled") else "#181C24")+';color:'+( "#FFF" if t.get("limit_filled") else "#94A3B8")+';">'+("[FILLED]" if t.get("limit_filled") else "[PENDING]")+'</span><span style="font-size:.7rem;font-weight:800;padding:.2rem .5rem;border-radius:7px;border:1px solid #2E3545;background:'+( "#DC2626" if t.get("tp1_hit") else "#181C24")+';color:'+( "#FFF" if t.get("tp1_hit") else "#94A3B8")+';">'+("[TP1]" if t.get("tp1_hit") else "[TP1]")+'</span><span style="font-size:.7rem;font-weight:800;padding:.2rem .5rem;border-radius:7px;border:1px solid #2E3545;background:'+( "#DC2626" if t.get("tp2_hit") else "#181C24")+';color:'+( "#FFF" if t.get("tp2_hit") else "#94A3B8")+';">'+("[TP2]" if t.get("tp2_hit") else "[TP2]")+'</span><span style="font-size:.7rem;font-weight:800;padding:.2rem .5rem;border-radius:7px;border:1px solid #2E3545;background:'+( "#2D1215" if t.get("sl_hit") else "#181C24")+';color:'+( "#FCA5A5" if t.get("sl_hit") else "#94A3B8")+';">'+("[SL]" if t.get("sl_hit") else "[SAFE]")+'</span></div></div>', unsafe_allow_html=True)

def audio_player(txt):
    j = json.dumps(txt)
    h = '<div style="display:flex;gap:10px;"><button id="p" style="background:#DC2626;color:#fff;border:none;padding:8px 14px;border-radius:9px;cursor:pointer;">Play</button><button id="s" style="background:#161A22;color:#FCA5A5;border:1px solid #EF4444;padding:8px 12px;border-radius:9px;cursor:pointer;">Stop</button></div><script>var t='+j+';document.getElementById("p").onclick=function(){var u=new SpeechSynthesisUtterance(t);u.rate=0.98;speechSynthesis.speak(u);};document.getElementById("s").onclick=function(){speechSynthesis.cancel();};</script>'
    components.html(h, height=50)

# ---------------------------------------------------------------------------
# 6. MAIN
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Signal Desk", layout="centered", initial_sidebar_state="collapsed")
    inject_css()
    journal = load_trade_journal()
    key = _get_key() or str(st.session_state.get("td_key", "")).strip()
    live, notes, banner = fetch_markets(key)
    using_live = len(live) > 0
    
    if "mode" not in st.session_state: st.session_state["mode"] = "Live" if using_live else "Mock"
    dataset = live if st.session_state["mode"]=="Live" and using_live else get_mock(st.session_state.get("tick", 0))
    snaps_map = {s.asset: s for s in dataset}
    
    if "cap" not in st.session_state: st.session_state["cap"] = 10000.0
    if "risk" not in st.session_state: st.session_state["risk"] = 2.0
    if "cd" not in st.session_state: st.session_state["cd"] = 15
    if "sel" not in st.session_state: st.session_state["sel"] = dataset[0].asset if dataset else "EUR/USD"

    # NEWS CHECK (FIXED)
    news_bl, news_msg = check_news_blackout(key)
    if news_bl: new_trades = []; sync_and_learn(journal, snaps_map); save_trade_journal(journal)
    else: new_trades = auto_register(journal, dataset, st.session_state["cap"], st.session_state["risk"]/100, st.session_state["cd"])

    st.markdown('<div class="disclaimer-banner"><strong>NOTICE:</strong> '+html.escape(DISCLAIMER_TEXT)+'</div>', unsafe_allow_html=True)
    if news_bl: st.markdown('<div class="alert-red"><strong>'+html.escape(news_msg)+'</strong></div>', unsafe_allow_html=True)
    else: st.markdown('<div class="alert-neutral">'+html.escape(news_msg)+'</div>', unsafe_allow_html=True)

    st.markdown('<div class="hero-header"><div style="color:#EF4444;font-size:.7rem;font-weight:800;text-transform:uppercase;">'+html.escape(banner)+'</div><h1 class="hero-title">Adaptive Signal Desk</h1><div style="color:#94A3B8;font-size:.8rem;margin-top:.3rem;">3-TF Limits | News Brain | ATR-Capped SL | <= 2% Risk</div></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Scan / Step", type="primary", key="scan", **_skw(st.button)):
            if st.session_state["mode"]=="Live": fetch_markets.clear()
            st.session_state["tick"] = st.session_state.get("tick", 0) + 1; st.rerun()
    with c2:
        cats = ["All", "Forex", "Commodities", "Indices"]
        filt = st.selectbox("Filter", cats, index=0, label_visibility="collapsed")

    with st.expander("Settings", expanded=False):
        k1, k2 = st.columns(2)
        with k1: st.session_state["cap"] = st.number_input("Capital ($)", 100.0, 10000000.0, float(st.session_state["cap"]), 500.0)
        with k2: st.session_state["risk"] = st.slider("Risk % (max 2)", 0.25, 2.0, float(st.session_state["risk"]), 0.25)
        m1, m2 = st.columns(2)
        with m1:
            mode = st.selectbox("Mode", ["Live", "Mock"], index=0 if st.session_state["mode"]=="Live" else 1)
            if mode != st.session_state["mode"]: st.session_state["mode"] = mode; st.rerun()
        with m2: st.session_state["cd"] = st.selectbox("Cooldown (min)", [5, 15, 30, 60], index=1)
        if not _get_key(): st.text_input("Twelve Data Key", type="password", key="td_key")

    filtered = [s for s in dataset if filt=="All" or s.spec.category.startswith(filt[:3])]
    qualified = sorted([s for s in filtered if s.scoring.all_3_tfs_aligned and s.scoring.total_score >= get_brain_gate(s.asset)], key=lambda x: x.scoring.total_score, reverse=True)
    blocked = [s for s in filtered if not s.scoring.all_3_tfs_aligned or s.scoring.total_score < get_brain_gate(s.asset)]
    trades = journal.get("trades", [])
    open_t = [t for t in trades if t.get("status") in ("PENDING LIMIT", "ACTIVE")]
    
    st.markdown('<div class="kpi-grid"><div class="kpi-tile"><div class="kpi-label">Setups</div><div class="kpi-value">'+str(len(qualified))+'/'+str(len(filtered))+'</div><div class="kpi-sub">Open: '+str(len(open_t))+'</div></div><div class="kpi-tile"><div class="kpi-label">Results</div><div class="kpi-value">TP1:'+str(sum(1 for t in trades if t.get("tp1_hit")))+' TP2:'+str(sum(1 for t in trades if t.get("tp2_hit")))+'</div><div class="kpi-sub">SL: '+str(sum(1 for t in trades if t.get("sl_hit")))+'</div></div><div class="kpi-tile"><div class="kpi-label">Risk</div><div class="kpi-value">'+format(st.session_state["risk"], ".2f")+'%</div><div class="kpi-sub">Max $'+format(st.session_state["cap"]*st.session_state["risk"]/100, ",.2f")+'</div></div><div class="kpi-tile"><div class="kpi-label">News</div><div class="kpi-value">'+("BLOCKED" if news_bl else "CLEAR")+'</div><div class="kpi-sub">Adaptive Brain Active</div></div></div>', unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["Signals", "Tracker", "Brain", "Matrix"])
    with t1:
        if new_trades: st.markdown('<div class="alert-red"><strong>New Trades:</strong> '+html.escape(", ".join(t.asset for t in new_trades))+'</div>', unsafe_allow_html=True)
        if not qualified: st.markdown('<div class="alert-neutral"><strong>No aligned setups.</strong></div>', unsafe_allow_html=True)
        for s in qualified:
            r = calculate_position_size(st.session_state["cap"], s.sl_distance_points, s.spec.default_point_value, st.session_state["risk"]/100, s.tp1_distance_price, s.tp2_distance_price)
            _, lmsg, trk = check_eligibility(s.asset, journal, st.session_state["cd"])
            render_card(s, r, s.asset==st.session_state["sel"], trk, lmsg)
            if st.button(("Selected: " if s.asset==st.session_state["sel"] else "Inspect: ")+s.asset, key="s_"+s.asset, type="secondary" if s.asset==st.session_state["sel"] else "primary", **_skw(st.button)):
                st.session_state["sel"] = s.asset; st.rerun()
        if qualified:
            sel = next((s for s in qualified if s.asset==st.session_state["sel"]), qualified[0])
            sr = calculate_position_size(st.session_state["cap"], sel.sl_distance_points, sel.spec.default_point_value, st.session_state["risk"]/100, sel.tp1_distance_price, sel.tp2_distance_price)
            st.markdown("---"); st.subheader("Rationale - "+sel.asset); st.text_area("Script", build_rationale(sel, sr), height=150); audio_player(build_rationale(sel, sr))

    with t2:
        st.subheader("Trade Tracker")
        if not trades: st.markdown('<div class="alert-neutral">No trades yet.</div>', unsafe_allow_html=True)
        else:
            for i, t in enumerate(reversed(trades)):
                if t.get("status") in ("PENDING LIMIT", "ACTIVE"): render_trade(t, len(trades)-i)
            st.markdown("---")
            for i, t in enumerate(reversed(trades)):
                if t.get("status") not in ("PENDING LIMIT", "ACTIVE"): render_trade(t, len(trades)-i)
        if st.button("Reset Journal", key="reset", **_skw(st.button)): save_trade_journal({"trades":[]}); st.rerun()

    with t3:
        st.subheader("Adaptive Brain")
        mem = load_brain_memory()
        for a in ASSET_SPECS: st.write(a+" Gate: "+str(get_brain_gate(a))+"/100")
        st.markdown("---"); st.write("Session Stats:"); 
        for a, ss in mem.get("sessions", {}).items():
            for sn, st_data in ss.items(): st.write(a+" "+sn+": "+str(st_data.get("wins",0))+"W / "+str(st_data.get("losses",0))+"L")
        st.markdown("---"); st.write("Recent Faults:")
        for f in reversed(mem.get("faults", [])[-5:]): st.write(f.get("asset","")+" - "+f.get("fault",""))

    with t4:
        st.subheader("Scanner Matrix")
        rows = []
        for s in dataset:
            r = calculate_position_size(st.session_state["cap"], s.sl_distance_points, s.spec.default_point_value, st.session_state["risk"]/100, s.tp1_distance_price, s.tp2_distance_price)
            ok, lm, _ = check_eligibility(s.asset, journal, st.session_state["cd"])
            gate = "WAIT" if not s.scoring.all_3_tfs_aligned else ("LOCKED" if not ok else "ACTIVE")
            rows.append({"Asset":s.asset, "Feed":s.feed_source, "Score":s.scoring.total_score, "Gate":get_brain_gate(s.asset), "Status":gate, "Size":format(r.safe_position_size, ".2f"), "Generated":s.timestamp_utc})
        st.dataframe(pd.DataFrame(rows), hide_index=True, **_skw(st.dataframe))

if __name__ == "__main__":
    main()
