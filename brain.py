"""
Adaptive Brain and News Engine. Pure ASCII only - no special characters.
This file lives next to app.py and is imported by it.
"""
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

MEMORY_FILE = Path(__file__).with_name("adaptive_memory.json")
BASE_GATE = 70
NEWS_WINDOW_MIN = 60

SESSION_WINDOWS = {
    "ASIAN": (0, 8),
    "LONDON": (7, 16),
    "NY": (12, 21),
    "LDN_NY_OVERLAP": (12, 16),
}

_NEWS_CACHE = {"ts": 0.0, "result": (False, "News check not run yet")}


def load_memory():
    try:
        if MEMORY_FILE.exists():
            return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"gates": {}, "sessions": {}, "faults": []}


def save_memory(mem):
    try:
        MEMORY_FILE.write_text(json.dumps(mem, indent=2), encoding="utf-8")
    except Exception:
        pass


def get_gate(asset):
    mem = load_memory()
    return int(mem.get("gates", {}).get(asset, BASE_GATE))


def current_session():
    hour = datetime.now(timezone.utc).hour
    for name, window in SESSION_WINDOWS.items():
        if window[0] <= hour < window[1]:
            return name
    return "OFF_SESSION"


def check_news_blackout(api_key):
    """Blocks new signals when high impact news is within 60 minutes."""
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
                evt_time = datetime.strptime(ev.get("date", ""), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            except Exception:
                continue
            delta_min = (evt_time - now).total_seconds() / 60.0
            if -NEWS_WINDOW_MIN <= delta_min <= NEWS_WINDOW_MIN:
                title = ev.get("title", "High Impact News")
                if delta_min >= 0:
                    result = (True, "NEWS BLACKOUT: " + title + " in " + str(int(delta_min)) + " min - new signals paused")
                else:
                    result = (True, "NEWS BLACKOUT: " + title + " released " + str(int(-delta_min)) + " min ago - new signals paused")
                _NEWS_CACHE["ts"] = now_ts
                _NEWS_CACHE["result"] = result
                return result
        result = (False, "News feed clear - no high impact events within 60 min")
    except Exception:
        result = (False, "News check failed - signals continue as normal")
    _NEWS_CACHE["ts"] = now_ts
    _NEWS_CACHE["result"] = result
    return result


def classify_fault(asset, snap, mem):
    """Works out WHY a trade lost so the brain can adapt."""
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
    sess = current_session()
    stats = mem.get("sessions", {}).get(asset, {}).get(sess, {})
    if stats.get("losses", 0) > stats.get("wins", 0) + 2:
        return "BAD_SESSION"
    return "STRUCTURAL_BREAKDOWN"


def on_loss(asset, snap):
    """Raises the score gate for this asset after a loss."""
    mem = load_memory()
    fault = classify_fault(asset, snap, mem)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    mem.setdefault("faults", []).append({"ts": stamp, "asset": asset, "fault": fault})
    mem["faults"] = mem["faults"][-50:]
    gate = int(mem.get("gates", {}).get(asset, BASE_GATE))
    recent = sum(1 for f in mem["faults"][-10:] if f.get("asset") == asset)
    mem.setdefault("gates", {})[asset] = min(90, gate + recent * 2)
    sess = current_session()
    mem.setdefault("sessions", {}).setdefault(asset, {}).setdefault(sess, {"wins": 0, "losses": 0})
    mem["sessions"][asset][sess]["losses"] += 1
    save_memory(mem)
    return fault


def on_win(asset):
    """Gently lowers the gate back toward 70 after a win."""
    mem = load_memory()
    gate = int(mem.get("gates", {}).get(asset, BASE_GATE))
    mem.setdefault("gates", {})[asset] = max(BASE_GATE, gate - 1)
    sess = current_session()
    mem.setdefault("sessions", {}).setdefault(asset, {}).setdefault(sess, {"wins": 0, "losses": 0})
    mem["sessions"][asset][sess]["wins"] += 1
    save_memory(mem)


def sync_and_learn(journal, snaps_map):
    """Checks open trades against live prices and learns from every close."""
    changed = False
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    for t in journal.get("trades", []):
        status = t.get("status", "")
        if status not in ("PENDING LIMIT", "ACTIVE"):
            continue
        asset = t.get("asset", "")
        snap = snaps_map.get(asset)
        if snap is None:
            continue
        is_buy = t.get("bias") == "BUY"
        live = snap.live_price
        hi = max(live, snap.candle_high) if snap.candle_high is not None else live
        lo = min(live, snap.candle_low) if snap.candle_low is not None else live
        new_status = status

        if status == "PENDING LIMIT":
            age = time.time() - float(t.get("created_ts", 0.0))
            if age > 4 * 3600:
                new_status = "EXPIRED"
            elif is_buy and lo <= float(t["stop_loss"]) and float(t["limit_entry"]) > lo:
                new_status = "EXPIRED"
            elif not is_buy and hi >= float(t["stop_loss"]) and float(t["limit_entry"]) < hi:
                new_status = "EXPIRED"
            elif (is_buy and lo <= float(t["limit_entry"])) or (not is_buy and hi >= float(t["limit_entry"])):
                t["limit_filled"] = True
                t["filled_at_utc"] = now
                new_status = "ACTIVE"

        if new_status == "ACTIVE":
            if is_buy:
                if hi >= float(t["tp1"]) and not t.get("tp1_hit"):
                    t["tp1_hit"] = True
                    t["tp1_hit_at_utc"] = now
                if hi >= float(t["tp2"]) and not t.get("tp2_hit"):
                    t["tp2_hit"] = True
                    t["tp2_hit_at_utc"] = now
                    new_status = "CLOSED TP2"
                elif lo <= float(t["stop_loss"]):
                    t["sl_hit"] = True
                    t["sl_hit_at_utc"] = now
                    new_status = "CLOSED SL"
            else:
                if lo <= float(t["tp1"]) and not t.get("tp1_hit"):
                    t["tp1_hit"] = True
                    t["tp1_hit_at_utc"] = now
                if lo <= float(t["tp2"]) and not t.get("tp2_hit"):
                    t["tp2_hit"] = True
                    t["tp2_hit_at_utc"] = now
                    new_status = "CLOSED TP2"
                elif hi >= float(t["stop_loss"]):
                    t["sl_hit"] = True
                    t["sl_hit_at_utc"] = now
                    new_status = "CLOSED SL"

        if new_status != status:
            t["status"] = new_status
            if new_status in ("CLOSED TP2", "CLOSED SL", "EXPIRED"):
                t["closed_at_utc"] = now
                t["closed_ts"] = time.time()
            if new_status == "CLOSED TP2":
                on_win(asset)
            elif new_status == "CLOSED SL":
                on_loss(asset, snap)
            changed = True
    return changed
