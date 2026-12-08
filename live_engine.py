"""
BTC AI Engine v2 (Combo A1) - Live Feature & Inference Engine.
100% BTCUSDT-only, zero training-serving skew against notebook_v2.ipynb.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from catboost import CatBoostClassifier

SPOT_HOSTS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api1.binance.com",
    "https://api2.binance.com",
    "https://api3.binance.com",
]
FUTURES_HOSTS = [
    "https://fapi.binance.com",
]

KEEP_COLS = [
    "open_time", "close_time", "open", "high", "low", "close",
    "volume", "quote_volume", "trades_count",
    "taker_buy_base_vol", "taker_buy_quote_vol",
]


def _request_json_with_fallback(hosts: list[str], path: str, params: dict[str, Any], timeout: int = 15) -> Any:
    last_err: Exception | None = None
    for host in hosts:
        url = f"{host}{path}"
        for attempt in range(2):
            try:
                resp = requests.get(url, params=params, timeout=timeout)
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_err = exc
                time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {path} from all Binance hosts: {last_err}")


def fetch_closed_klines(market: str, symbol: str, interval: str, limit: int, now_ms: int) -> pd.DataFrame:
    hosts = FUTURES_HOSTS if market == "futures" else SPOT_HOSTS
    path = "/fapi/v1/klines" if market == "futures" else "/api/v3/klines"
    max_per_call = 1500 if market == "futures" else 1000

    chunks = []
    remaining = limit
    end_ms = now_ms
    while remaining > 0:
        batch_limit = min(remaining, max_per_call)
        params: dict[str, Any] = {"symbol": symbol, "interval": interval, "limit": batch_limit, "endTime": end_ms}
        raw = _request_json_with_fallback(hosts, path, params)
        if not raw:
            break
        chunks.append(raw)
        first_ot = int(raw[0][0])
        if len(raw) < batch_limit or remaining <= batch_limit:
            break
        remaining -= len(raw)
        end_ms = first_ot - 1

    rows = [r for ch in chunks for r in ch]
    if not rows:
        raise RuntimeError(f"Empty klines returned for {market} {symbol} {interval}")

    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades_count",
        "taker_buy_base_vol", "taker_buy_quote_vol", "ignore",
    ])[KEEP_COLS]

    ot = pd.to_numeric(df["open_time"], errors="coerce")
    ct = pd.to_numeric(df["close_time"], errors="coerce")
    # Strict anti-leakage: only fully closed candles
    closed_mask = ct < (now_ms - 250)
    df = df.loc[closed_mask].copy()
    ot = ot.loc[closed_mask]
    ct = ct.loc[closed_mask]

    df["open_time"] = pd.to_datetime(ot, unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(ct, unit="ms", utc=True)
    for col in [c for c in KEEP_COLS if c not in ("open_time", "close_time")]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    return df.dropna(subset=["open_time", "close_time"]).drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)


def fetch_latest_open_price(symbol: str, prefer_spot: bool = False) -> tuple[float | None, str | None]:
    """Fetch open price of the currently forming 1H bar (t+1) or live ticker price."""
    sources = [("spot", SPOT_HOSTS, "/api/v3/klines", "/api/v3/ticker/price")]
    if not prefer_spot:
        sources.insert(0, ("futures", FUTURES_HOSTS, "/fapi/v1/klines", "/fapi/v1/ticker/price"))
    for _, hosts, kpath, tpath in sources:
        try:
            raw = _request_json_with_fallback(hosts, kpath, {"symbol": symbol, "interval": "1h", "limit": 2}, timeout=8)
            if raw:
                last_row = raw[-1]
                open_ts = pd.to_datetime(int(last_row[0]), unit="ms", utc=True).isoformat()
                return float(last_row[1]), open_ts
        except Exception:
            pass
        try:
            tick = _request_json_with_fallback(hosts, tpath, {"symbol": symbol}, timeout=8)
            return float(tick["price"]), None
        except Exception:
            pass
    return None, None


def fetch_live_funding_rate(symbol: str = "BTCUSDT", limit: int = 120) -> pd.DataFrame:
    try:
        raw = _request_json_with_fallback(FUTURES_HOSTS, "/fapi/v1/fundingRate", {"symbol": symbol, "limit": limit}, timeout=10)
    except Exception:
        return pd.DataFrame(columns=["calc_time", "last_funding_rate"])
    if not raw:
        return pd.DataFrame(columns=["calc_time", "last_funding_rate"])
    df = pd.DataFrame(raw)
    df["calc_time"] = pd.to_datetime(pd.to_numeric(df["fundingTime"], errors="coerce"), unit="ms", utc=True)
    df["last_funding_rate"] = pd.to_numeric(df["fundingRate"], errors="coerce").astype("float64")
    return df[["calc_time", "last_funding_rate"]].dropna().drop_duplicates("calc_time").sort_values("calc_time").reset_index(drop=True)


# --- Exact feature functions matching notebook_v2.ipynb ---
def _calc_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def _calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))


def _calc_stoch_rsi(close: pd.Series, rsi_len=14, stoch_len=14, k_len=3, d_len=3):
    rsi = _calc_rsi(close, rsi_len)
    min_rsi = rsi.rolling(stoch_len).min()
    max_rsi = rsi.rolling(stoch_len).max()
    stoch = (rsi - min_rsi) / (max_rsi - min_rsi + 1e-12)
    k = stoch.rolling(k_len).mean() * 100.0
    d = k.rolling(d_len).mean()
    return k, d


def _calc_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr = _calc_atr(high, low, close, period)
    plus_di = 100.0 * pd.Series(plus_dm, index=high.index).ewm(alpha=1 / period, adjust=False).mean() / (atr + 1e-12)
    minus_di = 100.0 * pd.Series(minus_dm, index=high.index).ewm(alpha=1 / period, adjust=False).mean() / (atr + 1e-12)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12)
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return adx, plus_di, minus_di


def compute_htf_features(df_htf: pd.DataFrame, suffix: str) -> pd.DataFrame:
    df = df_htf.copy().sort_values("close_time").reset_index(drop=True)
    atr = _calc_atr(df["high"], df["low"], df["close"], 14)
    rsi_htf = _calc_rsi(df["close"], 14)
    ema21_htf = df["close"].ewm(span=21, adjust=False).mean()
    out = pd.DataFrame({
        "close_time": df["close_time"],
        f"close_time_{suffix}": df["close_time"],
        f"atr_pct_{suffix}": atr / (df["close"] + 1e-12),
        f"rsi_14_{suffix}": rsi_htf,
        f"rsi_14_slope_3_{suffix}": rsi_htf.diff(3),
        f"ema21_slope_3_{suffix}": (ema21_htf - ema21_htf.shift(3)) / (atr + 1e-12),
    })
    if suffix == "1d":
        out["macro_mayer_200d"] = df["close"] / (df["close"].rolling(200, min_periods=1).mean() + 1e-12)
        out["macro_dd_365d"] = (df["close"] / (df["high"].rolling(365, min_periods=1).max() + 1e-12)) - 1.0
    for n in [21, 50, 200]:
        ema_n = df["close"].ewm(span=n, adjust=False).mean()
        out[f"dist_ema_{n}_{suffix}"] = (df["close"] - ema_n) / (atr + 1e-12)
    k, d = _calc_stoch_rsi(df["close"], 14, 14, 3, 3)
    out[f"stoch_rsi_k_{suffix}"] = k
    out[f"stoch_rsi_d_{suffix}"] = d
    out[f"stoch_rsi_kd_diff_{suffix}"] = k - d
    adx, _, _ = _calc_adx(df["high"], df["low"], df["close"], 14)
    out[f"adx_{suffix}"] = adx
    if suffix == "4h":
        ema12 = df["close"].ewm(span=12, adjust=False).mean()
        ema26 = df["close"].ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        macd_sig = macd_line.ewm(span=9, adjust=False).mean()
        macd_hist = macd_line - macd_sig
        out["macd_line_atr_4h"] = macd_line / (atr + 1e-12)
        out["macd_hist_atr_4h"] = macd_hist / (atr + 1e-12)
        out["macd_hist_accel_4h"] = out["macd_hist_atr_4h"].diff()
    return out


def compute_15m_microstructure(df_15m: pd.DataFrame) -> pd.DataFrame:
    df = df_15m.copy().sort_values("open_time").reset_index(drop=True)
    df["hour_bucket"] = df["open_time"].dt.floor("1h")
    df["ret_15m"] = np.log(df["close"] / df["open"].replace(0, np.nan))
    df["taker_ratio_15m"] = df["taker_buy_base_vol"] / (df["volume"] + 1e-12)
    g = df.groupby("hour_bucket", sort=True)
    vol_sum = g["volume"].sum()
    return pd.DataFrame({
        "open_time": vol_sum.index,
        "m15_last_ret": g["ret_15m"].last().values,
        "m15_vol_backload": (g["volume"].last() / (vol_sum + 1e-12)).values,
        "m15_taker_accel": (g["taker_ratio_15m"].last() - g["taker_ratio_15m"].first()).values,
        "m15_intra_std": g["ret_15m"].std(ddof=0).fillna(0.0).values,
    })


def handle_1h_gaps(df_1h: pd.DataFrame) -> pd.DataFrame:
    df = df_1h.copy().sort_values("open_time").reset_index(drop=True)
    full_grid = pd.date_range(start=df["open_time"].iloc[0], end=df["open_time"].iloc[-1], freq="1h", tz="UTC")
    df = df.set_index("open_time").reindex(full_grid)
    df.index.name = "open_time"
    df["is_gap"] = df["close"].isna().astype(int)
    df["close"] = df["close"].ffill()
    gap_mask = df["is_gap"] == 1
    for col in ["open", "high", "low"]:
        df.loc[gap_mask, col] = df.loc[gap_mask, "close"]
    for col in ["volume", "quote_volume", "trades_count", "taker_buy_base_vol", "taker_buy_quote_vol"]:
        df.loc[gap_mask, col] = 0.0
    df["close_time"] = df["close_time"].fillna(pd.Series(df.index + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1), index=df.index))
    return df.reset_index()


def _safe_float(val: Any, digits: int | None = None) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if not np.isfinite(f):
        return None
    return round(f, digits) if digits is not None else f


def align_mtf(
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
    df_15m: pd.DataFrame,
    df_spot_1h: pd.DataFrame | None = None,
    df_funding: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df_4h_feat = compute_htf_features(df_4h, "4h")
    df_1d_feat = compute_htf_features(df_1d, "1d")
    df_15m_feat = compute_15m_microstructure(df_15m)
    base = df_1h.sort_values("close_time").reset_index(drop=True)
    merged = pd.merge_asof(base, df_4h_feat.sort_values("close_time"), on="close_time", direction="backward")
    merged = pd.merge_asof(merged.sort_values("close_time"), df_1d_feat.sort_values("close_time"), on="close_time", direction="backward")
    merged = merged.merge(df_15m_feat, on="open_time", how="left")

    if df_spot_1h is not None and not df_spot_1h.empty:
        spot_sub = df_spot_1h[["close_time", "close", "volume"]].rename(columns={"close": "spot_close", "volume": "spot_vol"}).sort_values("close_time")
        merged = pd.merge_asof(merged.sort_values("close_time"), spot_sub, on="close_time", direction="backward", tolerance=pd.Timedelta("2h"))
        fut_era = merged["open_time"] >= pd.Timestamp("2020-01-01", tz="UTC")
        merged["fut_spot_basis_bps"] = np.where(fut_era, (merged["close"] / (merged["spot_close"] + 1e-12) - 1.0) * 1e4, np.nan)
        merged["fut_spot_vol_ratio"] = np.where(fut_era, np.log1p(merged["volume"]) - np.log1p(merged["spot_vol"]), np.nan)
        merged = merged.drop(columns=["spot_close", "spot_vol"])

    if df_funding is not None and not df_funding.empty:
        fund_sub = df_funding[["calc_time", "last_funding_rate"]].rename(columns={"calc_time": "close_time", "last_funding_rate": "funding_rate"}).sort_values("close_time")
        fund_sub["funding_calc_time"] = fund_sub["close_time"]
        merged = pd.merge_asof(merged.sort_values("close_time"), fund_sub, on="close_time", direction="backward", tolerance=pd.Timedelta("12h"))

    return merged.sort_values("open_time").reset_index(drop=True)


def build_features(df_in: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df_in.copy()
    eps = 1e-12
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    atr_14 = _calc_atr(h, l, c, 14)
    atr_50 = _calc_atr(h, l, c, 50)
    df["atr_14_raw"] = atr_14

    for k in [1, 2, 3, 6, 12, 24, 48, 72]:
        df[f"log_ret_{k}"] = np.log(c / c.shift(k))
    bar_range = (h - l) + eps
    df["body_ratio"] = (c - o) / bar_range
    df["upper_wick_ratio"] = (h - np.maximum(o, c)) / bar_range
    df["lower_wick_ratio"] = (np.minimum(o, c) - l) / bar_range
    df["close_pos_in_range"] = (c - l) / bar_range

    for win in [20, 50, 120]:
        rh = h.rolling(win).max()
        rl = l.rolling(win).min()
        df[f"dist_high_{win}_atr"] = (rh - c) / (atr_14 + eps)
        df[f"dist_low_{win}_atr"] = (c - rl) / (atr_14 + eps)

    dc_high_20 = h.rolling(20).max()
    dc_low_20 = l.rolling(20).min()
    df["donchian_pos_20"] = (c - dc_low_20) / (dc_high_20 - dc_low_20 + eps)

    emas = {}
    for n in [9, 21, 50, 100, 200]:
        emas[n] = c.ewm(span=n, adjust=False).mean()
        df[f"dist_ema_{n}_1h"] = (c - emas[n]) / (atr_14 + eps)
    df["ema21_slope_3"] = (emas[21] - emas[21].shift(3)) / (atr_14 + eps)
    df["ema_spread_21_50"] = (emas[21] - emas[50]) / (atr_14 + eps)
    df["ema_alignment_score"] = np.sign(emas[9] - emas[21]) + np.sign(emas[21] - emas[50]) + np.sign(emas[50] - emas[200])

    typical_price = (h + l + c) / 3.0
    for win in [24, 168]:
        vwap = (typical_price * v).rolling(win).sum() / (v.rolling(win).sum() + eps)
        df[f"dist_vwap_{win}h_atr"] = (c - vwap) / (atr_14 + eps)

    k_1h, d_1h = _calc_stoch_rsi(c, 14, 14, 3, 3)
    df["stoch_rsi_k"] = k_1h
    df["stoch_rsi_d"] = d_1h
    df["stoch_rsi_kd_diff"] = k_1h - d_1h
    df["stoch_rsi_k_slope_3"] = k_1h.diff(3)
    df["stoch_oversold_cross"] = ((k_1h > d_1h) & (k_1h.shift(1) <= d_1h.shift(1)) & (k_1h < 25)).astype(int)
    df["stoch_overbought_cross"] = ((k_1h < d_1h) & (k_1h.shift(1) >= d_1h.shift(1)) & (k_1h > 75)).astype(int)

    df["rsi_7"] = _calc_rsi(c, 7)
    df["rsi_14"] = _calc_rsi(c, 14)
    df["rsi_14_slope_3"] = df["rsi_14"].diff(3)
    z_rsi = (df["rsi_14"] - df["rsi_14"].rolling(14).mean()) / (df["rsi_14"].rolling(14).std() + eps)
    z_close = (c - c.rolling(14).mean()) / (c.rolling(14).std() + eps)
    df["rsi_div_proxy"] = z_rsi - z_close

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_sig
    df["macd_line_atr"] = macd_line / (atr_14 + eps)
    df["macd_hist_atr"] = macd_hist / (atr_14 + eps)
    df["macd_hist_accel"] = df["macd_hist_atr"].diff()

    tp_ma20 = typical_price.rolling(20).mean()
    tp_md20 = (typical_price - tp_ma20).abs().rolling(20).mean()
    df["cci_20"] = (typical_price - tp_ma20) / (0.015 * tp_md20 + eps)
    hh14 = h.rolling(14).max()
    ll14 = l.rolling(14).min()
    df["willr_14"] = -100.0 * (hh14 - c) / (hh14 - ll14 + eps)

    df["atr_pct_1h"] = atr_14 / (c + eps)
    df["atr_ratio_14_50"] = atr_14 / (atr_50 + eps)
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    df["bb_width"] = (bb_upper - bb_lower) / (bb_mid + eps)
    df["bb_pct_b"] = (c - bb_lower) / (bb_upper - bb_lower + eps)
    df["bb_squeeze_pct_rank"] = df["bb_width"].rolling(120).rank(pct=True)
    kc_mid = c.ewm(span=20, adjust=False).mean()
    kc_upper = kc_mid + 1.5 * atr_14
    kc_lower = kc_mid - 1.5 * atr_14
    df["bb_kc_squeeze"] = ((bb_upper < kc_upper) & (bb_lower > kc_lower)).astype(int)

    adx_1h, pdi_1h, mdi_1h = _calc_adx(h, l, c, 14)
    df["adx_1h"] = adx_1h
    df["di_diff_1h"] = pdi_1h - mdi_1h
    gk_var = 0.5 * (np.log(h / (l + eps)) ** 2) - (2 * np.log(2) - 1) * (np.log(c / (o + eps)) ** 2)
    df["gk_vol_24"] = np.sqrt(gk_var.clip(lower=0.0).rolling(24).mean())

    df["rvol_24"] = v / (v.rolling(24).mean() + eps)
    df["rvol_168"] = v / (v.rolling(168).mean() + eps)
    df["vol_zscore_48"] = (v - v.rolling(48).mean()) / (v.rolling(48).std() + eps)
    df["taker_buy_ratio"] = df["taker_buy_base_vol"] / (v + eps)
    delta_vol = 2.0 * df["taker_buy_base_vol"] - v
    df["taker_imbalance"] = delta_vol / (v + eps)
    for win in [6, 24, 72]:
        df[f"cvd_norm_{win}h"] = delta_vol.rolling(win).sum() / (v.rolling(win).sum() + eps)
    avg_trade_size = v / (df["trades_count"] + 1.0)
    df["avg_trade_size_ratio"] = avg_trade_size / (avg_trade_size.rolling(24).mean() + eps)

    raw_mf = typical_price * v
    pos_mf = np.where(typical_price > typical_price.shift(1), raw_mf, 0.0)
    neg_mf = np.where(typical_price < typical_price.shift(1), raw_mf, 0.0)
    mfr = pd.Series(pos_mf, index=df.index).rolling(14).sum() / (pd.Series(neg_mf, index=df.index).rolling(14).sum() + eps)
    df["mfi_14"] = 100.0 - (100.0 / (1.0 + mfr))

    obv = (np.sign(c.diff().fillna(0.0)) * v).cumsum()
    df["obv_zscore_24"] = (obv - obv.rolling(24).mean()) / (obv.rolling(24).std() + eps)

    abs_diff = c.diff().abs()
    df["er_24"] = (c - c.shift(24)).abs() / (abs_diff.rolling(24).sum() + eps)
    df["er_72"] = (c - c.shift(72)).abs() / (abs_diff.rolling(72).sum() + eps)
    rh168 = h.rolling(168).max()
    rl168 = l.rolling(168).min()
    df["dist_high_168_atr"] = (rh168 - c) / (atr_14 + eps)
    df["dist_low_168_atr"] = (c - rl168) / (atr_14 + eps)
    df["donchian_pos_168"] = (c - rl168) / (rh168 - rl168 + eps)
    df["atr_pct_rank_168"] = df["atr_pct_1h"].rolling(168).rank(pct=True)
    df["ret_autocorr_24"] = df["log_ret_1"].rolling(24).corr(df["log_ret_1"].shift(1)).fillna(0.0)

    hour = df["open_time"].dt.hour
    dow = df["open_time"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    df["is_ny_session"] = ((hour >= 13) & (hour <= 21)).astype(int)
    df["is_london_ny_overlap"] = ((hour >= 13) & (hour <= 16)).astype(int)
    df["is_weekend"] = (dow >= 5).astype(int)
    hours_to_fund = (8 - (hour % 8)) % 8
    df["fund_sin"] = np.sin(2 * np.pi * hours_to_fund / 8.0)
    df["fund_cos"] = np.cos(2 * np.pi * hours_to_fund / 8.0)

    if "funding_rate" in df.columns:
        df["funding_rate_z24"] = (df["funding_rate"] - df["funding_rate"].rolling(72, min_periods=12).mean()) / (df["funding_rate"].rolling(72, min_periods=12).std() + eps)
    if "fut_spot_basis_bps" in df.columns:
        df["fut_spot_basis_z24"] = (df["fut_spot_basis_bps"] - df["fut_spot_basis_bps"].rolling(24, min_periods=12).mean()) / (df["fut_spot_basis_bps"].rolling(24, min_periods=12).std() + eps)

    NON_FEATURE_COLS = {
        "open_time", "close_time", "close_time_4h", "close_time_1d", "funding_calc_time",
        "open", "high", "low", "close", "volume", "quote_volume",
        "trades_count", "taker_buy_base_vol", "taker_buy_quote_vol",
        "is_gap", "atr_14_raw", "macro_mayer_200d", "macro_dd_365d",
    }
    OPTIONAL_ERA_COLS = {"fut_spot_basis_bps", "fut_spot_basis_z24", "fut_spot_vol_ratio", "funding_rate", "funding_rate_z24"}
    feature_cols = [col for col in df.columns if col not in NON_FEATURE_COLS]
    required_cols = [col for col in feature_cols if col not in OPTIONAL_ERA_COLS]
    m15_cols = ["m15_last_ret", "m15_vol_backload", "m15_taker_accel", "m15_intra_std"]
    if "is_gap" in df.columns:
        gap_rows = df["is_gap"] == 1
        for mc in m15_cols:
            if mc in df.columns:
                df.loc[gap_rows, mc] = df.loc[gap_rows, mc].fillna(0.0)

    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    df = df.iloc[250:].dropna(subset=required_cols).reset_index(drop=True)
    return df, feature_cols


class BtcAiV2Predictor:
    """Loads artifacts_v2 or artifacts_v3_dynamic models once and evaluates live closed 1H bar."""

    def __init__(
        self,
        artifact_dir: str | Path = "artifacts_v3_dynamic",
        config_filename: str = "inference_config.json",
    ):
        self.art_dir = Path(artifact_dir)
        self.cfg = json.loads((self.art_dir / config_filename).read_text(encoding="utf-8"))
        manifest = json.loads((self.art_dir / "feature_manifest.json").read_text(encoding="utf-8"))
        self.feature_cols: list[str] = manifest["feature_cols"]
        self.seeds: list[int] = self.cfg["seeds"]

        self.lgb_long = [lgb.Booster(model_file=str(self.art_dir / f"lgbm_long_s{sd}.txt")) for sd in self.seeds]
        self.lgb_short = [lgb.Booster(model_file=str(self.art_dir / f"lgbm_short_s{sd}.txt")) for sd in self.seeds]

        self.cb_long = CatBoostClassifier()
        self.cb_long.load_model(str(self.art_dir / self.cfg["cb_models"]["long"]))
        self.cb_short = CatBoostClassifier()
        self.cb_short.load_model(str(self.art_dir / self.cfg["cb_models"]["short"]))

        self.use_dynamic_tpsl = bool(self.cfg.get("use_dynamic_tpsl", False))
        self.q_models: dict[str, list[lgb.Booster]] = {}
        if self.use_dynamic_tpsl:
            q_seeds = self.cfg.get("q_seeds")
            if q_seeds:
                for k_q in ["mfe_long", "mfe_short", "mae_long", "mae_short"]:
                    self.q_models[k_q] = [
                        lgb.Booster(model_file=str(self.art_dir / f"lgbm_q_{k_q}_s{sd}.txt"))
                        for sd in q_seeds
                    ]
            else:
                q_map = self.cfg.get(
                    "q_models",
                    {
                        "mfe_long": "lgbm_q_mfe_long.txt",
                        "mfe_short": "lgbm_q_mfe_short.txt",
                        "mae_long": "lgbm_q_mae_long.txt",
                        "mae_short": "lgbm_q_mae_short.txt",
                    },
                )
                for k_q, fname in q_map.items():
                    self.q_models[k_q] = [lgb.Booster(model_file=str(self.art_dir / fname))]

    def run_live_inference(self) -> dict[str, Any]:
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        sym = self.cfg["symbol"]

        df_spot_1h = fetch_closed_klines("spot", sym, "1h", 600, now_ms)
        data_source_mode = "FULL_FUTURES_SPOT"
        try:
            df_15m = fetch_closed_klines("futures", sym, "15m", 1400, now_ms)
            df_1h = handle_1h_gaps(fetch_closed_klines("futures", sym, "1h", 600, now_ms))
            df_4h = fetch_closed_klines("futures", sym, "4h", 300, now_ms)
            df_1d = fetch_closed_klines("futures", sym, "1d", 420, now_ms)
            df_fund = fetch_live_funding_rate(sym, limit=120)
        except Exception:
            # Graceful fallback to data-api.binance.vision Spot feeds if fapi.binance.com is geo/ISP blocked
            data_source_mode = "SPOT_FALLBACK"
            df_15m = fetch_closed_klines("spot", sym, "15m", 1400, now_ms)
            df_1h = handle_1h_gaps(df_spot_1h)
            df_4h = fetch_closed_klines("spot", sym, "4h", 300, now_ms)
            df_1d = fetch_closed_klines("spot", sym, "1d", 420, now_ms)
            df_fund = pd.DataFrame(columns=["calc_time", "last_funding_rate"])

        df_aligned = align_mtf(
            df_1h, df_4h, df_1d, df_15m,
            df_spot_1h if data_source_mode == "FULL_FUTURES_SPOT" else None,
            df_fund if not df_fund.empty else None,
        )
        # Ensure OPTIONAL_ERA_COLS exist as NaN when in SPOT_FALLBACK so X_row[feature_cols] never fails
        for opt_col in ["fut_spot_basis_bps", "fut_spot_vol_ratio", "funding_rate"]:
            if opt_col not in df_aligned.columns:
                df_aligned[opt_col] = np.nan
        df_feat, _ = build_features(df_aligned)
        if df_feat.empty:
            raise RuntimeError("No clean feature rows produced from live Binance candles.")

        latest = df_feat.iloc[-1]
        X_row = df_feat.iloc[[-1]][self.feature_cols]

        p_lgb_l = float(np.mean([m.predict(X_row)[0] for m in self.lgb_long]))
        p_lgb_s = float(np.mean([m.predict(X_row)[0] for m in self.lgb_short]))
        p_cb_l = float(self.cb_long.predict_proba(X_row)[0, 1])
        p_cb_s = float(self.cb_short.predict_proba(X_row)[0, 1])

        w_l = float(self.cfg.get("lgb_weight", 0.75))
        w_c = float(self.cfg.get("cb_weight", 0.25))
        p_long_raw = w_l * p_lgb_l + w_c * p_cb_l
        p_short_raw = w_l * p_lgb_s + w_c * p_cb_s

        # Causal Gate C & Halving cycle adjustment
        open_ts = pd.Timestamp(latest["open_time"])
        if open_ts.tzinfo is None:
            open_ts = open_ts.tz_localize("UTC")
        dsh = 0.0
        for hv_str in self.cfg["halving_dates_utc"]:
            hv = pd.Timestamp(hv_str, tz="UTC")
            diff_d = (open_ts - hv).total_seconds() / 86400.0
            if diff_d >= 0:
                dsh = diff_d

        m200 = float(latest["macro_mayer_200d"])
        dd365 = float(latest["macro_dd_365d"])
        bear_macro = (m200 < 0.95) or (dd365 < -0.25)
        bull_macro = (m200 > 1.05) and (dd365 > -0.15)
        post_halv_bull = 0.0 <= dsh <= float(self.cfg["halving_bull_days"])
        post_peak_bear = float(self.cfg["halving_bull_days"]) < dsh <= float(self.cfg["halving_bear_end_days"])

        m_pen = float(self.cfg["macro_counter_penalty"])
        c_pen = float(self.cfg["cycle_counter_penalty"])
        p_long_eff = p_long_raw - (m_pen if bear_macro else 0.0) - (c_pen if post_peak_bear else 0.0)
        p_short_eff = p_short_raw - (m_pen if bull_macro else 0.0) - (c_pen if post_halv_bull else 0.0)

        atr_pct_1h = float(latest["atr_pct_1h"])
        lv_min = float(self.cfg.get("lowvol_atr_1h_min", 0.0))
        lv_pen = float(self.cfg.get("lowvol_penalty", 0.0))
        lowvol_active = (lv_min > 0) and (atr_pct_1h < lv_min)
        th_bar = float(self.cfg["prob_threshold"]) + (lv_pen if lowvol_active else 0.0)
        min_margin = float(self.cfg["prob_margin"])
        margin = abs(p_long_eff - p_short_eff)

        decision = "NO_SIGNAL"
        reason = "BELOW_THRESHOLD"
        p_win_sig = max(p_long_eff, p_short_eff)
        if p_long_eff >= th_bar and (p_long_eff - p_short_eff) >= min_margin:
            decision = "LONG"
            p_win_sig = p_long_eff
            reason = "SIGNAL_TRIGGERED"
        elif p_short_eff >= th_bar and (p_short_eff - p_long_eff) >= min_margin:
            decision = "SHORT"
            p_win_sig = p_short_eff
            reason = "SIGNAL_TRIGGERED"
        elif max(p_long_eff, p_short_eff) >= float(self.cfg["prob_threshold"]) and lowvol_active:
            reason = "FILTERED_LOW_VOL_GUARD"
        elif max(p_long_eff, p_short_eff) >= th_bar and margin < min_margin:
            reason = "FILTERED_LOW_MARGIN"

        # Barriers & Confidence-Scaled Sizing (v3 Dynamic Quantile MFE/MAE or v2 Fixed ATR)
        close_price = float(latest["close"])
        sigma = max(float(latest["atr_14_raw"]) / (close_price + 1e-12), 1e-6)

        if self.use_dynamic_tpsl and self.q_models:
            tp_min, tp_max = self.cfg["dyn_tp_clamp"]
            sl_min, sl_max = self.cfg["dyn_sl_clamp"]
            sl_buf = float(self.cfg.get("sl_buffer_atr", 0.15))
            sl_flr = float(self.cfg.get("sl_floor_atr", 1.80))

            q_mfe_l = float(np.mean([m.predict(X_row)[0] for m in self.q_models["mfe_long"]]))
            q_mfe_s = float(np.mean([m.predict(X_row)[0] for m in self.q_models["mfe_short"]]))
            q_mae_l = float(np.mean([m.predict(X_row)[0] for m in self.q_models["mae_long"]]))
            q_mae_s = float(np.mean([m.predict(X_row)[0] for m in self.q_models["mae_short"]]))

            dyn_tp_l = float(np.clip(q_mfe_l * sigma, tp_min, tp_max))
            dyn_sl_l = float(np.clip(max(q_mae_l + sl_buf, sl_flr) * sigma, sl_min, sl_max))
            dyn_tp_s = float(np.clip(q_mfe_s * sigma, tp_min, tp_max))
            dyn_sl_s = float(np.clip(max(q_mae_s + sl_buf, sl_flr) * sigma, sl_min, sl_max))

            if decision == "SHORT" or (decision == "NO_SIGNAL" and p_short_eff > p_long_eff):
                tp_pct, sl_pct = dyn_tp_s, dyn_sl_s
            else:
                tp_pct, sl_pct = dyn_tp_l, dyn_sl_l

            pred_rr = tp_pct / (sl_pct + 1e-12)
            min_rr = float(self.cfg.get(f"min_dynamic_rr_{decision.lower()}", self.cfg.get("min_dynamic_rr", 0.40)))
            if decision in ("LONG", "SHORT") and pred_rr < min_rr:
                decision = "NO_SIGNAL"
                reason = "FILTERED_LOW_DYNAMIC_RR"
        else:
            dyn_tp_l = dyn_sl_l = dyn_tp_s = dyn_sl_s = None
            tp_pct = float(np.clip(self.cfg["tp_atr_mult"] * sigma, self.cfg["tp_clamp"][0], self.cfg["tp_clamp"][1]))
            sl_pct = float(np.clip(self.cfg["sl_atr_mult"] * sigma, self.cfg["sl_clamp"][0], self.cfg["sl_clamp"][1]))
            pred_rr = tp_pct / (sl_pct + 1e-12)

        low_cut = float(self.cfg.get("conf_low_cut", 0.74))
        high_cut = float(self.cfg.get("conf_high_cut", 0.77))
        if p_win_sig < low_cut:
            mult, tier_lbl = float(self.cfg.get("conf_low_mult", 0.75)), "0.75x"
        elif p_win_sig < high_cut:
            mult, tier_lbl = float(self.cfg.get("conf_mid_mult", 1.00)), "1.00x"
        else:
            mult, tier_lbl = float(self.cfg.get("conf_high_mult", 1.45)), "1.65x"

        if self.cfg.get("rr_boost_enabled", False):
            if pred_rr >= 0.85:
                mult *= 1.15
                tier_lbl += "+RR+"
            elif pred_rr < 0.55:
                mult *= 0.85
                tier_lbl += "+RR-"

        risk_pct = float(self.cfg["risk_per_trade"]) * mult
        pos_size = float(min(risk_pct / (sl_pct + 1e-12), float(self.cfg["max_leverage"])))

        live_open, live_open_ts = fetch_latest_open_price(sym, prefer_spot=(data_source_mode == "SPOT_FALLBACK"))
        entry_price = float(live_open if live_open is not None else close_price)
        if decision == "SHORT":
            tp_price = entry_price * (1.0 - tp_pct)
            sl_price = entry_price * (1.0 + sl_pct)
        else:
            tp_price = entry_price * (1.0 + tp_pct)
            sl_price = entry_price * (1.0 - sl_pct)

        be_trig = self.cfg.get("be_trigger_tp_frac")
        be_lock = self.cfg.get("be_lock_tp_frac", 0.20)
        if be_trig is not None:
            be_dir = -1.0 if decision == "SHORT" else 1.0
            be_trigger_price = entry_price * (1.0 + be_dir * float(be_trig) * tp_pct)
            be_lock_price = entry_price * (1.0 + be_dir * float(be_lock) * tp_pct)
        else:
            be_trigger_price = be_lock_price = None

        td_bar = self.cfg.get("td_trigger_bars")
        td_min_tp = self.cfg.get("td_min_tp_frac", 0.40)
        td_lock = self.cfg.get("td_lock_tp_frac", 0.15)
        if td_bar is not None:
            td_dir = -1.0 if decision == "SHORT" else 1.0
            td_min_trigger_price = entry_price * (1.0 + td_dir * float(td_min_tp) * tp_pct)
            td_lock_price = entry_price * (1.0 + td_dir * float(td_lock) * tp_pct)
        else:
            td_min_trigger_price = td_lock_price = None

        # Recent 48 closed 1H bars for idxspotter open-trade evaluator (avoids Vercel calling Binance US IP!)
        recent_tail = df_1h.tail(48)
        recent_bars_1h = [
            {
                "openTime": pd.Timestamp(r.open_time).isoformat(),
                "closeTime": pd.Timestamp(r.close_time).isoformat(),
                "open": float(r.open),
                "high": float(r.high),
                "low": float(r.low),
                "close": float(r.close),
            }
            for r in recent_tail.itertuples(index=False)
        ]

        macro_regime = "BEAR" if bear_macro else ("BULL" if bull_macro else "NEUTRAL")
        fr_val = latest.get("funding_rate") if "funding_rate" in latest.index else np.nan
        bs_val = latest.get("fut_spot_basis_bps") if "fut_spot_basis_bps" in latest.index else np.nan
        return {
            "symbol": sym,
            "dataSourceMode": data_source_mode,
            "modelArch": self.cfg["architecture"],
            "trainedAtUtc": self.cfg["trained_at_utc"],
            "barOpenTime": pd.Timestamp(latest["open_time"]).isoformat(),
            "barCloseTime": pd.Timestamp(latest["close_time"]).isoformat(),
            "closePrice": round(close_price, 2),
            "entryPrice": round(entry_price, 2),
            "nextBarOpenTime": live_open_ts,
            "decision": decision,
            "decisionReason": reason,
            "pLongRaw": round(p_long_raw, 6),
            "pShortRaw": round(p_short_raw, 6),
            "pLongEff": round(p_long_eff, 6),
            "pShortEff": round(p_short_eff, 6),
            "probMargin": round(margin, 6),
            "thresholdUsed": round(th_bar, 4),
            "atrPct1h": round(atr_pct_1h, 6),
            "tpPct": round(tp_pct, 6),
            "slPct": round(sl_pct, 6),
            "tpPrice": round(tp_price, 2),
            "slPrice": round(sl_price, 2),
            "horizonBars": int(self.cfg["horizon_bars"]),
            "roundTripCost": float(self.cfg.get("round_trip_cost", 0.0014)),
            "mayer200d": _safe_float(m200, 4),
            "dd365d": _safe_float(dd365, 4),
            "macroRegime": macro_regime,
            "lowVolGuardActive": bool(lowvol_active),
            "recommendedRiskPct": round(risk_pct, 6),
            "recommendedPosSize": round(pos_size, 4),
            "confidenceTier": tier_lbl,
            "rawContext": {
                "pLgbLong": round(p_lgb_l, 6),
                "pLgbShort": round(p_lgb_s, 6),
                "pCbLong": round(p_cb_l, 6),
                "pCbShort": round(p_cb_s, 6),
                "adx1h": _safe_float(latest["adx_1h"], 2),
                "adx4h": _safe_float(latest["adx_4h"], 2),
                "adx1d": _safe_float(latest["adx_1d"], 2),
                "rsi14_1h": _safe_float(latest["rsi_14"], 2),
                "rsi14_4h": _safe_float(latest["rsi_14_4h"], 2),
                "fundingRate": _safe_float(fr_val, 6),
                "futSpotBasisBps": _safe_float(bs_val, 2),
                "daysSinceHalving": round(dsh, 1),
                "postHalvingBull": bool(post_halv_bull),
                "postPeakBear": bool(post_peak_bear),
                "dynamicTpsl": self.use_dynamic_tpsl,
                "predRr": round(pred_rr, 3),
                **({"beTriggerTpFrac": float(be_trig), "beLockTpFrac": float(be_lock),
                    "beTriggerPrice": round(be_trigger_price, 2), "beLockPrice": round(be_lock_price, 2)}
                   if be_trigger_price is not None else {}),
                **({"tdTriggerBars": int(td_bar), "tdMinTpFrac": float(td_min_tp), "tdLockTpFrac": float(td_lock),
                    "tdMinTriggerPrice": round(td_min_trigger_price, 2), "tdLockPrice": round(td_lock_price, 2)}
                   if td_min_trigger_price is not None else {}),
                **({"predTpLongPct": round(dyn_tp_l, 5), "predSlLongPct": round(dyn_sl_l, 5),
                    "predTpShortPct": round(dyn_tp_s, 5), "predSlShortPct": round(dyn_sl_s, 5)}
                   if dyn_tp_l is not None else {}),
            },
            "recentBars1h": recent_bars_1h,
        }
