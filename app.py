def _compute_limit_trade_levels(
    spec: AssetSpec, bias: str, price: float, df_3m: pd.DataFrame, atr_15m: float
) -> Tuple[float, float, float, float, str, bool]:
    """
    Tightened Limit-Only Execution Engine with Recoverable Risk Guardrails.
    Returns: (limit_entry, sl, tp1, tp2, zone_desc, is_valid)
    """
    is_buy = bias == "BUY"
    
    # --- 1. CALCULATE STRUCTURAL LIMIT ENTRY (UNCHANGED) ---
    ema20_3m = float(_calc_ema(df_3m["close"], 20).iloc[-1])
    recent_12 = df_3m.tail(12)
    swing_low = float(recent_12["low"].min())
    swing_high = float(recent_12["high"].max())
    
    fvg_mid: Optional[float] = None
    zone_desc = "3M 50% Impulse Retracement"
    bars = df_3m.tail(12).reset_index(drop=True)
    for i in range(len(bars) - 3, 1, -1):
        b_prev, b_curr, b_next = bars.iloc[i - 1], bars.iloc[i], bars.iloc[i + 1]
        if is_buy and float(b_prev["high"]) < float(b_next["low"]):
            fvg_mid = (float(b_prev["high"]) + float(b_next["low"])) / 2.0
            zone_desc = "3M Bullish FVG Midpoint"
            break
        if (not is_buy) and float(b_prev["low"]) > float(b_next["high"]):
            fvg_mid = (float(b_prev["low"]) + float(b_next["high"]) / 2.0
            zone_desc = "3M Bearish FVG Midpoint"
            break

    pullback_offset = min((swing_high - swing_low) * 0.35, atr_15m * 0.60)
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

    if is_buy: limit_entry = min(limit_entry, price)
    else: limit_entry = max(limit_entry, price)
    limit_entry = round(limit_entry, spec.decimals)

    # --- 2. TIGHTENED SL WITH ATR CEILING (NEW) ---
    struct_sl_dist = (limit_entry - swing_low) if is_buy else (swing_high - limit_entry)
    atr_sl_cap = atr_15m * 1.5  # HARD CAP: Never exceed 1.5x 15M ATR
    
    # Take the SMALLER of structural distance or ATR cap
    sl_dist_price = min(struct_sl_dist, atr_sl_cap)
    
    # Enforce minimum viable SL (spread + buffer)
    min_sl_price = (spec.min_sl_pts + spec.spread_pts) * spec.point_size
    sl_dist_price = max(min_sl_price, sl_dist_price)
    
    if is_buy:
        sl = round(limit_entry - sl_dist_price, spec.decimals)
        tp1 = round(limit_entry + sl_dist_price * 2.0, spec.decimals)  # Tightened to 2R
        tp2 = round(limit_entry + sl_dist_price * 3.5, spec.decimals)  # Tightened to 3.5R
    else:
        sl = round(limit_entry + sl_dist_price, spec.decimals)
        tp1 = round(limit_entry - sl_dist_price * 2.0, spec.decimals)
        tp2 = round(limit_entry - sl_dist_price * 3.5, spec.decimals)

    # --- 3. RECOVERABILITY VALIDATION (NEW) ---
    # If SL distance in points exceeds max allowed, reject trade
    sl_pts = sl_dist_price / spec.point_size
    is_valid = sl_pts <= spec.max_sl_pts
    
    return limit_entry, sl, tp1, tp2, zone_desc, is_valid
