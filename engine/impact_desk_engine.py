from __future__ import annotations

import argparse
import asyncio
import hashlib
import html
import json
import math
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Final

try:
    import aiohttp
except ImportError:
    aiohttp = None  # type: ignore[assignment]

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args: Any, **kwargs: Any):  # type: ignore[misc]
        def wrapper(func: Any) -> Any:
            return func
        return wrapper(args[0]) if (len(args) == 1 and callable(args[0])) else wrapper


EPS: Final[float] = 1e-12
WATCHLIST: Final[tuple[str, ...]] = ("BTC", "ETH", "SOL", "XRP", "BNB", "DOGE")

COIN_KEYWORDS: Final[dict[str, tuple[str, ...]]] = {
    "BTC": ("btc", "bitcoin", "satoshi", "ibit", "microstrategy", "strategy", "saylor", "metaplanet", "halving", "etf", "fed", "fomc", "cpi", "powell", "sec"),
    "ETH": ("eth", "ethereum", "vitalik", "pectra", "lido", "arbitrum", "optimism", "base", "erc-20"),
    "SOL": ("sol", "solana", "jito", "jupiter", "pump.fun", "raydium", "firedancer"),
    "XRP": ("xrp", "ripple", "rlusd", "garlinghouse"),
    "BNB": ("bnb", "binance chain", "bnb chain", "pancakeswap"),
    "DOGE": ("doge", "dogecoin", "shiba", "memecoin"),
}

BULLISH_TERMS: Final[tuple[str, ...]] = (
    "inflow", "approved", "approval", "buy", "bought", "accumulate", "accumulation",
    "adoption", "reserve", "bullish", "cut", "easing", "breakout", "record high",
    "institutional", "etf inflow", "treasury", "launch", "surge", "rally", "demand",
    "short liquidation", "upgrade", "listing", "partnership", "soars", "jumps", "rebound",
)

BEARISH_TERMS: Final[tuple[str, ...]] = (
    "outflow", "hack", "hacked", "exploit", "dump", "sell", "sold", "liquidation",
    "lawsuit", "ban", "reject", "rejected", "seize", "seized", "bankrupt",
    "hawkish", "tariff", "crackdown", "investigation", "outage", "drop", "plunge",
    "long liquidation", "delist", "unlock", "crash", "falls", "slumps", "hike", "war",
)

SOURCE_PRIORS: Final[dict[str, float]] = {
    "Federal Reserve": 0.96,
    "SEC": 0.96,
    "Bloomberg": 0.94,
    "Reuters": 0.94,
    "The Block": 0.87,
    "CoinDesk": 0.86,
    "Blockworks": 0.84,
    "CryptoSlate": 0.83,
    "Decrypt": 0.82,
    "Bitcoin Magazine": 0.82,
    "Cointelegraph": 0.80,
    "NewsBTC": 0.75,
    "Bitcoinist": 0.75,
    "CryptoCompare": 0.76,
    "Mempool.space": 0.99,
}

RSS_FEEDS: Final[dict[str, str]] = {
    "CryptoSlate": "https://cryptoslate.com/feed/",
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "Cointelegraph BTC": "https://cointelegraph.com/rss/tag/bitcoin",
    "Cointelegraph Alts": "https://cointelegraph.com/rss/tag/altcoin",
    "Decrypt": "https://decrypt.co/feed",
    "Bitcoin Magazine": "https://bitcoinmagazine.com/.rss/full/",
    "The Block": "https://www.theblock.co/rss.xml",
    "Blockworks": "https://blockworks.co/feed",
    "NewsBTC": "https://www.newsbtc.com/feed/",
    "Bitcoinist": "https://bitcoinist.com/feed/",
}

IMG_FALLBACKS: Final[dict[str, str]] = {
    "BTC": (
        "data:image/svg+xml;utf8,"
        "%3Csvg xmlns='http://www.w3.org/2000/svg' width='480' height='270' viewBox='0 0 480 270'%3E"
        "%3Cdefs%3E%3ClinearGradient id='g1' x1='0' y1='0' x2='1' y2='1'%3E"
        "%3Cstop offset='0%25' stop-color='%23091326'/%3E%3Cstop offset='100%25' stop-color='%23163252'/%3E"
        "%3C/linearGradient%3E%3C/defs%3E"
        "%3Crect width='480' height='270' fill='url(%23g1)'/%3E"
        "%3Cpath d='M24 210 L110 175 L195 190 L290 120 L370 135 L455 72' fill='none' stroke='%23eab308' stroke-width='3.5'/%3E"
        "%3Ctext x='28' y='112' font-family='sans-serif' font-size='34' font-weight='800' fill='%23f8fafc'%3EBITCOIN%3C/text%3E"
        "%3Ctext x='28' y='148' font-family='sans-serif' font-size='21' font-weight='700' fill='%2338bdf8'%3EWIRE BRIEF%3C/text%3E"
        "%3C/svg%3E"
    ),
    "ALT": (
        "data:image/svg+xml;utf8,"
        "%3Csvg xmlns='http://www.w3.org/2000/svg' width='480' height='270' viewBox='0 0 480 270'%3E"
        "%3Cdefs%3E%3ClinearGradient id='g3' x1='0' y1='0' x2='1' y2='1'%3E"
        "%3Cstop offset='0%25' stop-color='%2315102b'/%3E%3Cstop offset='100%25' stop-color='%232f1957'/%3E"
        "%3C/linearGradient%3E%3C/defs%3E"
        "%3Crect width='480' height='270' fill='url(%23g3)'/%3E"
        "%3Cpolygon points='384,48 438,125 384,202 330,125' fill='%238b5cf6' fill-opacity='0.18' stroke='%23c4b5fd' stroke-opacity='0.45' stroke-width='2'/%3E"
        "%3Ctext x='28' y='112' font-family='sans-serif' font-size='34' font-weight='800' fill='%23f8fafc'%3EALTCOINS%3C/text%3E"
        "%3Ctext x='28' y='148' font-family='sans-serif' font-size='21' font-weight='700' fill='%23c4b5fd'%3EBETA + ALPHA%3C/text%3E"
        "%3C/svg%3E"
    ),
}


@njit(cache=True)
def run_kalman_filter_ohlc(
    timestamps: np.ndarray,
    closes: np.ndarray,
    kappa: float = 0.08,
    q_pos: float = 1e-6,
    q_vel: float = 2e-7,
    obs_var: float = 1.5e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal 2-state Local Linear Trend Kalman Filter with Joseph covariance update."""
    n = closes.shape[0]
    fair_out = np.zeros(n, dtype=np.float64)
    vel_out = np.zeros(n, dtype=np.float64)
    z_out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return fair_out, vel_out, z_out

    first_valid = 0.0
    for idx in range(n):
        if np.isfinite(closes[idx]) and closes[idx] > 0.0:
            first_valid = math.log(max(closes[idx], 1e-8))
            break

    mu = first_valid
    vel = 0.0
    p00, p01, p10, p11 = 1e-4, 0.0, 0.0, 1e-4
    prev_t = timestamps[0] if np.isfinite(timestamps[0]) else 0.0

    for k in range(n):
        t_raw = timestamps[k]
        t_k = t_raw if np.isfinite(t_raw) else prev_t + 3600.0
        dt_hr = min(max((t_k - prev_t) / 3600.0, 1e-3), 24.0)
        prev_t = t_k

        decay = math.exp(-kappa * dt_hr)
        mu_pred = mu + dt_hr * vel
        vel_pred = decay * vel

        fp00 = p00 + dt_hr * p10
        fp01 = p01 + dt_hr * p11
        fp10 = decay * p10
        fp11 = decay * p11

        p00_pred = fp00 + dt_hr * fp01 + q_pos * dt_hr
        p01_pred = fp01 * decay
        p10_pred = fp10 + dt_hr * fp11
        p11_pred = fp11 * decay + q_vel * dt_hr

        raw_p = closes[k]
        if not np.isfinite(raw_p) or raw_p <= 0.0:
            mu, vel = mu_pred, vel_pred
            p00, p01, p10, p11 = p00_pred, p01_pred, p10_pred, p11_pred
            fair_out[k] = math.exp(mu)
            vel_out[k] = vel
            z_out[k] = 0.0
            continue

        y_k = math.log(max(raw_p, 1e-8))
        nu = y_k - mu_pred
        s_var = p00_pred + obs_var + 1e-12
        inv_s = 1.0 / s_var

        k0 = p00_pred * inv_s
        k1 = p10_pred * inv_s

        mu = mu_pred + k0 * nu
        vel = vel_pred + k1 * nu

        a0 = 1.0 - k0
        b00 = a0 * p00_pred
        b01 = a0 * p01_pred
        b10 = -k1 * p00_pred + p10_pred
        b11 = -k1 * p01_pred + p11_pred

        p00 = b00 * a0 + (k0 * k0) * obs_var + 1e-15
        p01 = -b00 * k1 + b01 + (k0 * k1) * obs_var
        p10 = p01
        p11 = -b10 * k1 + b11 + (k1 * k1) * obs_var + 1e-15

        fair_out[k] = math.exp(mu)
        vel_out[k] = vel
        z_out[k] = max(-15.0, min(15.0, nu / math.sqrt(s_var)))

    return fair_out, vel_out, z_out


@njit(cache=True)
def compute_causal_gk_bar_sigma(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    window: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal Garman-Klass per-bar log volatility and annualized volatility (%)."""
    n = closes.shape[0]
    sigma_bar = np.zeros(n, dtype=np.float64)
    ann_vol_pct = np.zeros(n, dtype=np.float64)
    if n == 0:
        return sigma_bar, ann_vol_pct

    gk_var = np.zeros(n, dtype=np.float64)
    c_coeff = 2.0 * math.log(2.0) - 1.0
    ann_scale = math.sqrt(8760.0) * 100.0

    for k in range(n):
        o, h, l, c = opens[k], highs[k], lows[k], closes[k]
        if (
            np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c)
            and o > 0.0 and h > 0.0 and l > 0.0 and c > 0.0 and h >= l
        ):
            hl = math.log(h / l)
            co = math.log(c / o)
            v = 0.5 * hl * hl - c_coeff * co * co
            gk_var[k] = v if v > 0.0 else 0.0
        else:
            gk_var[k] = 0.0

        start = 0 if k - window + 1 < 0 else k - window + 1
        cnt = k - start + 1
        acc = 0.0
        for j in range(start, k + 1):
            acc += gk_var[j]
        s_b = math.sqrt(max(acc / float(cnt), 1e-10))
        sigma_bar[k] = s_b
        ann_vol_pct[k] = s_b * ann_scale

    return sigma_bar, ann_vol_pct


@njit(cache=True)
def compute_causal_shannon_entropy(
    closes: np.ndarray,
    window: int = 24,
    deadband_bps: float = 12.0,
) -> np.ndarray:
    """Strictly causal rolling normalized Shannon entropy on 1H ternary return states."""
    n = closes.shape[0]
    ent = np.ones(n, dtype=np.float64)
    if n <= 2:
        return ent

    states = np.zeros(n, dtype=np.int8)
    thresh = deadband_bps * 1e-4
    inv_ln3 = 1.0 / math.log(3.0)

    for k in range(1, n):
        p0, p1 = closes[k - 1], closes[k]
        if np.isfinite(p0) and np.isfinite(p1) and p0 > 0.0 and p1 > 0.0:
            r = math.log(p1 / p0)
            states[k] = 1 if r > thresh else (-1 if r < -thresh else 0)

        start = 1 if k - window + 1 < 1 else k - window + 1
        length = k - start + 1
        if length < 6:
            ent[k] = 1.0
            continue

        cn, cz, cp = 0, 0, 0
        for j in range(start, k + 1):
            st = states[j]
            if st == -1:
                cn += 1
            elif st == 1:
                cp += 1
            else:
                cz += 1

        inv = 1.0 / float(length)
        pn, pz, pp = cn * inv, cz * inv, cp * inv
        h = -(pn * math.log(pn + 1e-12) + pz * math.log(pz + 1e-12) + pp * math.log(pp + 1e-12)) * inv_ln3
        ent[k] = max(0.0, min(1.0, h))

    return ent


@njit(cache=True)
def compute_causal_rolling_beta_alpha(
    asset_closes: np.ndarray,
    btc_closes: np.ndarray,
    window: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling OLS beta and cumulative 24h idiosyncratic alpha (%) vs BTC."""
    n = min(asset_closes.shape[0], btc_closes.shape[0])
    beta_out = np.ones(n, dtype=np.float64)
    alpha_24h_pct = np.zeros(n, dtype=np.float64)
    if n <= 2:
        return beta_out, alpha_24h_pct

    ra = np.zeros(n, dtype=np.float64)
    rb = np.zeros(n, dtype=np.float64)
    for k in range(1, n):
        if (
            np.isfinite(asset_closes[k]) and np.isfinite(asset_closes[k - 1])
            and asset_closes[k] > 0.0 and asset_closes[k - 1] > 0.0
            and np.isfinite(btc_closes[k]) and np.isfinite(btc_closes[k - 1])
            and btc_closes[k] > 0.0 and btc_closes[k - 1] > 0.0
        ):
            ra[k] = math.log(asset_closes[k] / asset_closes[k - 1])
            rb[k] = math.log(btc_closes[k] / btc_closes[k - 1])

    for k in range(1, n):
        start = 1 if k - window + 1 < 1 else k - window + 1
        cnt = k - start + 1
        if cnt < 5:
            beta_out[k] = 1.0
            alpha_24h_pct[k] = 0.0
            continue

        mean_a, mean_b = 0.0, 0.0
        for j in range(start, k + 1):
            mean_a += ra[j]
            mean_b += rb[j]
        inv_c = 1.0 / float(cnt)
        mean_a *= inv_c
        mean_b *= inv_c

        cov_ab, var_b = 0.0, 0.0
        for j in range(start, k + 1):
            da = ra[j] - mean_a
            db = rb[j] - mean_b
            cov_ab += da * db
            var_b += db * db

        b_hat = max(-2.0, min(4.0, cov_ab / (var_b + 1e-12)))
        beta_out[k] = b_hat

        sum_a, sum_b = 0.0, 0.0
        for j in range(start, k + 1):
            sum_a += ra[j]
            sum_b += rb[j]
        alpha_24h_pct[k] = (sum_a - b_hat * sum_b) * 100.0

    return beta_out, alpha_24h_pct


@njit(cache=True)
def compute_causal_event_impact_arrays(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    window: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal Standardized Abnormal Return (SAR), Volume Surge Multiple, and Volume Z-score
    normalized exclusively against strictly prior [k-window, k-1] baselines.
    """
    n = closes.shape[0]
    sar_out = np.zeros(n, dtype=np.float64)
    vol_mult_out = np.ones(n, dtype=np.float64)
    vol_z_out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return sar_out, vol_mult_out, vol_z_out

    sigma_bar, _ = compute_causal_gk_bar_sigma(opens, highs, lows, closes, window=window)
    log_vol = np.zeros(n, dtype=np.float64)
    for k in range(n):
        v = volumes[k] if (np.isfinite(volumes[k]) and volumes[k] > 0.0) else 0.0
        log_vol[k] = math.log(v + 1.0)

    for k in range(1, n):
        prev_sigma = max(sigma_bar[k - 1], 1e-4)
        o_k, c_k = opens[k], closes[k]
        if np.isfinite(o_k) and np.isfinite(c_k) and o_k > 0.0 and c_k > 0.0:
            sar_out[k] = max(-15.0, min(15.0, math.log(c_k / o_k) / prev_sigma))

        start = 0 if k - window < 0 else k - window
        cnt = k - start
        if cnt >= 4:
            sum_v, sum_lv = 0.0, 0.0
            for j in range(start, k):
                sum_v += volumes[j] if (np.isfinite(volumes[j]) and volumes[j] > 0.0) else 0.0
                sum_lv += log_vol[j]
            mean_v = sum_v / float(cnt)
            mean_lv = sum_lv / float(cnt)

            var_lv = 0.0
            for j in range(start, k):
                d = log_vol[j] - mean_lv
                var_lv += d * d
            std_lv = math.sqrt(max(var_lv / float(cnt), 1e-6))

            cur_v = volumes[k] if (np.isfinite(volumes[k]) and volumes[k] > 0.0) else 0.0
            vol_mult_out[k] = cur_v / (mean_v + 1e-9)
            vol_z_out[k] = max(-10.0, min(10.0, (log_vol[k] - mean_lv) / std_lv))

    return sar_out, vol_mult_out, vol_z_out


@njit(cache=True)
def compute_causal_rolling_zscore(values: np.ndarray, window: int = 24) -> np.ndarray:
    """Strictly causal rolling Z-score using strictly past [k-window, k-1] baseline."""
    n = values.shape[0]
    z_out = np.zeros(n, dtype=np.float64)
    if n < 5:
        return z_out
    for k in range(4, n):
        start = 0 if k - window < 0 else k - window
        cnt = k - start
        mean_v = 0.0
        for j in range(start, k):
            mean_v += values[j] if np.isfinite(values[j]) else 0.0
        mean_v /= float(cnt)
        var_v = 0.0
        for j in range(start, k):
            v = values[j] if np.isfinite(values[j]) else mean_v
            d = v - mean_v
            var_v += d * d
        std_v = math.sqrt(max(var_v / float(cnt), 1e-12))
        cur = values[k] if np.isfinite(values[k]) else mean_v
        z_out[k] = max(-10.0, min(10.0, (cur - mean_v) / std_v))
    return z_out


def classify_derivatives_positioning(
    price_chg_24h_pct: float,
    oi_chg_24h_pct: float,
    funding_rate_pct: float,
    funding_z: float,
) -> dict[str, Any]:
    """
    4-Quadrant Institutional Derivatives Positioning Regime:
    Separates real leverage build-up from liquidation cascades and short covering.
    """
    if price_chg_24h_pct >= 0.35 and oi_chg_24h_pct >= 1.0:
        quad = "LONG BUILD"
        note = "Fresh leveraged longs entering; watch for long-squeeze if funding stays crowded." if funding_z > 1.5 else "Healthy long build with constructive OI expansion."
    elif price_chg_24h_pct <= -0.35 and oi_chg_24h_pct >= 1.0:
        quad = "SHORT BUILD"
        note = "Aggressive short positioning rising; high short-squeeze potential if spot bids absorb."
    elif price_chg_24h_pct <= -0.35 and oi_chg_24h_pct <= -1.0:
        quad = "LONG DELEVERAGING"
        note = "Long liquidation flush / forced deleveraging active; reset risk clearing."
    elif price_chg_24h_pct >= 0.35 and oi_chg_24h_pct <= -1.0:
        quad = "SHORT COVERING"
        note = "Upside driven mainly by short closures rather than fresh spot/perp demand."
    else:
        quad = "NEUTRAL POSITIONING"
        note = "Balanced leverage; no extreme OI-funding crowding anomaly."

    return {
        "quadrant": quad,
        "note": note,
        "funding_z": round(float(funding_z), 2),
        "oi_chg_24h_pct": round(float(oi_chg_24h_pct), 2),
    }


def compute_uncertainty_regime(
    entropy: float,
    gk_vol_pct: float,
    kalman_z: float,
    funding_pct: float,
) -> dict[str, Any]:
    chop = max(0.0, min(1.0, entropy))
    vol_stress = math.tanh(max(gk_vol_pct, 0.0) / 80.0)
    clarity = math.tanh(abs(kalman_z) / 2.2)
    score = int(round(max(0.0, min(100.0, (0.58 * chop + 0.42 * vol_stress - 0.28 * clarity) * 100.0))))

    if abs(kalman_z) >= 2.2 and gk_vol_pct >= 55.0:
        label = "SHOCK / BREAKOUT"
        note = "Structural impulse detected; inspect pinned chart markers & derivatives positioning."
    elif score >= 62:
        label = "HIGH UNCERTAINTY"
        note = "High return entropy & whipsaw chop on BTC; monitor OI/funding divergence & altcoin alpha."
    elif abs(kalman_z) >= 1.2 and entropy <= 0.78:
        label = "TREND EXPANSION"
        note = "Directional structure active with lower chop; follow confirmed volume flow."
    else:
        label = "BALANCED RANGE"
        note = "Contained volatility; wait for a verified news shock or 1H candle breakout."

    if abs(funding_pct) >= 0.03:
        note += " Crowded perp positioning."

    return {
        "uncertainty_score": score,
        "regime_label": label,
        "regime_note": note,
        "entropy": round(entropy, 3),
        "gk_vol_pct": round(gk_vol_pct, 2),
        "kalman_z": round(kalman_z, 3),
    }


def detect_target_coin(text: str, forced_coin: str = "") -> str:
    if forced_coin in WATCHLIST:
        return forced_coin
    low = text.lower()
    best_coin = "BTC"
    best_pos = 10**9
    for coin in WATCHLIST:
        for kw in COIN_KEYWORDS[coin]:
            m = re.search(rf"\b{re.escape(kw)}\b", low)
            if m and m.start() < best_pos:
                best_pos = m.start()
                best_coin = coin
    return best_coin


def extract_best_image(node: ET.Element, raw_html_desc: str) -> str:
    for el in node.iter():
        tag_low = el.tag.lower()
        if tag_low.endswith(("content", "thumbnail", "enclosure")):
            url = (el.attrib.get("url") or "").strip()
            if url.startswith("https://") and not any(bad in url.lower() for bad in (".mp4", ".mp3", "1x1", "pixel", "avatar")):
                return url
    match = re.search(r"<img[^>]+src=[\x22\x27](https://[^\x22\x27]+)[\x22\x27]", raw_html_desc, flags=re.IGNORECASE)
    if match:
        cand = match.group(1).strip()
        if not any(bad in cand.lower() for bad in ("1x1", "pixel", "feedburner", "gravatar")):
            return cand
    return ""


@dataclass(frozen=True)
class NewsEvent:
    id: str
    coin: str
    section: str  # "BTC_NEWS" | "ALT_NEWS"
    source: str
    title: str
    summary: str
    image_url: str
    url: str
    timestamp: int
    newsroom_count: int
    impact_score: int
    verification_badge: str
    bias_label: str
    chart_impacted: bool
    impact_bar_time: int
    impact_pct: float
    impact_sar: float
    impact_vol_mult: float
    impact_label: str


class CausalNewsImpactEngine:
    def __init__(self, corroboration_window_sec: int = 3600) -> None:
        self.window_sec = corroboration_window_sec
        self._history: list[tuple[int, str, frozenset[str]]] = []

    @staticmethod
    def _tokenize(text: str) -> frozenset[str]:
        words = re.findall(r"[a-z0-9]{4,}", text.lower())
        stop = {"bitcoin", "crypto", "market", "price", "after", "with", "from", "that", "this", "what", "will"}
        return frozenset(w for w in words if w not in stop)

    @staticmethod
    def _polarity(text: str) -> float:
        low = text.lower()
        pos = sum(1 for w in BULLISH_TERMS if w in low)
        neg = sum(1 for w in BEARISH_TERMS if w in low)
        return 0.0 if (pos + neg) == 0 else float(np.clip((pos - neg) / float(pos + neg), -1.0, 1.0))

    def score_news(
        self,
        *,
        coin: str,
        source: str,
        title: str,
        summary: str,
        image_url: str,
        url: str,
        timestamp: int,
        coin_bars: list[dict[str, Any]],
    ) -> NewsEvent:
        tokens = self._tokenize(f"{title} {summary}")
        self._history = [h for h in self._history if h[0] <= timestamp and (timestamp - h[0]) <= self.window_sec]

        corrob: set[str] = set()
        if tokens:
            for past_ts, past_src, past_tok in self._history:
                if past_src.lower() == source.lower() or past_ts > timestamp:
                    continue
                if len(tokens & past_tok) / (len(tokens | past_tok) + EPS) >= 0.25:
                    corrob.add(past_src.lower())
        self._history.append((timestamp, source, tokens))

        newsrooms = 1 + len(corrob)
        badge = f"Confirmed · {newsrooms} newsrooms" if newsrooms >= 2 else "Single source"

        chart_impacted = False
        impact_bar_time = 0
        impact_pct = 0.0
        impact_sar = 0.0
        impact_vol_mult = 1.0
        impact_label = "Normal bar"

        if coin_bars:
            bar_idx = -1
            for idx, b in enumerate(coin_bars):
                bt = int(b["time"])
                if bt <= timestamp < bt + 3600:
                    bar_idx = idx
                    break
            if bar_idx == -1 and timestamp >= int(coin_bars[-1]["time"]):
                bar_idx = len(coin_bars) - 1

            if bar_idx >= 0:
                b = coin_bars[bar_idx]
                impact_bar_time = int(b["time"])
                o_px = max(float(b["open"]), 1e-8)
                c_px = float(b["close"])
                impact_pct = ((c_px - o_px) / o_px) * 100.0
                impact_sar = float(b.get("sar", 0.0))
                impact_vol_mult = float(b.get("vol_mult", 1.0))

                if (timestamp - impact_bar_time) >= 2700 and bar_idx + 1 < len(coin_bars):
                    nb = coin_bars[bar_idx + 1]
                    if abs(float(nb.get("sar", 0.0))) > abs(impact_sar):
                        impact_bar_time = int(nb["time"])
                        impact_pct = ((float(nb["close"]) - max(float(nb["open"]), 1e-8)) / max(float(nb["open"]), 1e-8)) * 100.0
                        impact_sar = float(nb.get("sar", 0.0))
                        impact_vol_mult = float(nb.get("vol_mult", 1.0))

                if abs(impact_sar) >= 1.35 or impact_vol_mult >= 1.85:
                    chart_impacted = True
                    impact_label = f"{impact_pct:+.2f}% · {impact_vol_mult:.1f}x Vol ({impact_sar:+.1f}σ)"
                else:
                    impact_label = f"{impact_pct:+.2f}% · {impact_vol_mult:.1f}x Vol"

        pol = self._polarity(f"{title} {summary}")
        combined = 0.55 * pol + (0.45 * math.tanh(impact_sar / 1.5) if chart_impacted else 0.0)
        bias = "BULLISH" if combined >= 0.16 else ("BEARISH" if combined <= -0.16 else "NEUTRAL")
        imp_score = int(max(1, min(10, round(3.4 + 2.0 * abs(pol) + 1.3 * min(newsrooms - 1, 3) + (2.0 if chart_impacted else 0.0)))))

        section = "BTC_NEWS" if coin == "BTC" else "ALT_NEWS"
        safe_img = image_url if image_url.startswith("https://") else IMG_FALLBACKS["BTC" if coin == "BTC" else "ALT"]
        evt_id = hashlib.sha1(f"{coin}:{title[:75]}".encode("utf-8")).hexdigest()[:12]

        return NewsEvent(
            id=evt_id,
            coin=coin,
            section=section,
            source=source,
            title=title,
            summary=summary,
            image_url=safe_img,
            url=url,
            timestamp=timestamp,
            newsroom_count=newsrooms,
            impact_score=imp_score,
            verification_badge=badge,
            bias_label=bias,
            chart_impacted=chart_impacted,
            impact_bar_time=impact_bar_time,
            impact_pct=round(impact_pct, 2),
            impact_sar=round(impact_sar, 2),
            impact_vol_mult=round(impact_vol_mult, 2),
            impact_label=impact_label,
        )


async def fetch_json(session: aiohttp.ClientSession, url: str, timeout: float = 10.0) -> Any:
    async with session.get(url, headers={"User-Agent": "Mozilla/5.0 Crypto-Impact-Desk-v2/1.0"}, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
        r.raise_for_status()
        return await r.json()


async def fetch_text(session: aiohttp.ClientSession, url: str, timeout: float = 10.0) -> str:
    async with session.get(url, headers={"User-Agent": "Mozilla/5.0 Crypto-Impact-Desk-v2/1.0"}, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
        r.raise_for_status()
        return await r.text()


async def fetch_coin_1h_bars(session: aiohttp.ClientSession, coin: str) -> list[dict[str, Any]]:
    bars: list[dict[str, Any]] = []
    try:
        cb = await fetch_json(session, f"https://api.exchange.coinbase.com/products/{coin}-USD/candles?granularity=3600")
        for row in reversed(cb[:120]):
            bars.append({"time": int(row[0]), "low": float(row[1]), "high": float(row[2]), "open": float(row[3]), "close": float(row[4]), "volume": float(row[5])})
    except Exception:
        try:
            bv = await fetch_json(session, f"https://data-api.binance.vision/api/v3/klines?symbol={coin}USDT&interval=1h&limit=120")
            for row in bv:
                bars.append({"time": int(row[0] // 1000), "open": float(row[1]), "high": float(row[2]), "low": float(row[3]), "close": float(row[4]), "volume": float(row[5])})
        except Exception:
            pass

    if not bars:
        return bars

    ts = np.array([b["time"] for b in bars], dtype=np.float64)
    op = np.array([b["open"] for b in bars], dtype=np.float64)
    hi = np.array([b["high"] for b in bars], dtype=np.float64)
    lo = np.array([b["low"] for b in bars], dtype=np.float64)
    cl = np.array([b["close"] for b in bars], dtype=np.float64)
    vo = np.array([b["volume"] for b in bars], dtype=np.float64)

    fair, _, kz = run_kalman_filter_ohlc(ts, cl)
    sar, vm, _ = compute_causal_event_impact_arrays(op, hi, lo, cl, vo, window=24)
    for i, b in enumerate(bars):
        b["kalman"] = round(float(fair[i]), 4)
        b["kf_z"] = round(float(kz[i]), 3)
        b["sar"] = round(float(sar[i]), 3)
        b["vol_mult"] = round(float(vm[i]), 2)
    return bars


async def fetch_btc_derivatives_series(session: aiohttp.ClientSession, spot_px: float) -> dict[str, Any]:
    """Fetches historical BTC Funding Rate & Open Interest time-series for the 3 separate mini-charts."""
    funding_series: list[dict[str, Any]] = []
    oi_series: list[dict[str, Any]] = []
    mark_px = spot_px
    iv_pct = 0.0

    # 1. Historical Funding Rates (Bybit V5 -> Kraken fallback)
    try:
        bf = await fetch_json(session, "https://api.bybit.com/v5/market/funding/history?category=linear&symbol=BTCUSDT&limit=48")
        for row in reversed((bf.get("result") or {}).get("list") or []):
            funding_series.append({
                "time": int(row["fundingRateTimestamp"]) // 1000,
                "value": round(float(row["fundingRate"]) * 100.0, 5),
            })
    except Exception:
        pass

    # 2. Historical 1H Open Interest (Bybit V5)
    try:
        bo = await fetch_json(session, "https://api.bybit.com/v5/market/open-interest?category=linear&symbol=BTCUSDT&intervalTime=1h&limit=48")
        for row in reversed((bo.get("result") or {}).get("list") or []):
            oi_btc = float(row["openInterest"])
            oi_series.append({
                "time": int(row["timestamp"]) // 1000,
                "oi_btc": round(oi_btc, 1),
                "oi_usd": round(oi_btc * max(spot_px, 1.0), 0),
            })
    except Exception:
        pass

    # 3. Live Kraken Futures mark/funding/OI fallback if Bybit is geo-blocked on runner
    try:
        kf = await fetch_json(session, "https://futures.kraken.com/derivatives/api/v3/tickers")
        for tk in kf.get("tickers", []):
            if tk.get("symbol") == "PF_XBTUSD":
                mark_px = float(tk.get("markPrice", mark_px))
                f_val = float(tk.get("fundingRate", 0.0)) * 100.0
                oi_val = float(tk.get("openInterest", 0.0)) * mark_px
                if not funding_series:
                    funding_series.append({"time": int(time.time()), "value": round(f_val, 5)})
                if not oi_series:
                    oi_series.append({"time": int(time.time()), "oi_btc": round(float(tk.get("openInterest", 0.0)), 1), "oi_usd": round(oi_val, 0)})
                break
    except Exception:
        pass

    try:
        vi = await fetch_json(session, "https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=BTC&resolution=1D")
        rows = (vi.get("result") or {}).get("data") or []
        if rows:
            iv_pct = float(rows[-1][4])
    except Exception:
        pass

    cur_funding = funding_series[-1]["value"] if funding_series else 0.005
    f_arr = np.array([x["value"] for x in funding_series], dtype=np.float64)
    f_z = float(compute_causal_rolling_zscore(f_arr, window=24)[-1]) if len(f_arr) >= 5 else 0.0

    cur_oi_usd = oi_series[-1]["oi_usd"] if oi_series else 0.0
    oi_chg_24h = 0.0
    if len(oi_series) >= 24 and oi_series[-24]["oi_usd"] > 0:
        oi_chg_24h = ((cur_oi_usd - oi_series[-24]["oi_usd"]) / oi_series[-24]["oi_usd"]) * 100.0

    basis_bps = ((mark_px - spot_px) / max(spot_px, 1.0)) * 1e4 if spot_px > 0 else 0.0

    return {
        "funding_rate_pct": round(cur_funding, 5),
        "funding_apr_pct": round(cur_funding * 3.0 * 365.0, 2),
        "funding_z": round(f_z, 2),
        "mark_price": round(mark_px, 2),
        "basis_bps": round(basis_bps, 2),
        "open_interest_usd": round(cur_oi_usd, 0),
        "oi_chg_24h_pct": round(oi_chg_24h, 2),
        "mark_iv_pct": round(iv_pct, 2),
        "funding_series": funding_series,
        "oi_series": oi_series,
    }


async def fetch_onchain_section(session: aiohttp.ClientSession, btc_px: float) -> dict[str, Any]:
    """Dedicated On-Chain Intelligence collector (Mempool.space public REST)."""
    fees = {"fastestFee": 0, "halfHourFee": 0, "hourFee": 0}
    mempool_stats = {"count": 0, "vsize": 0, "total_fee": 0}
    block_height = 0
    whales: list[dict[str, Any]] = []

    try:
        fees = await fetch_json(session, "https://mempool.space/api/v1/fees/recommended")
    except Exception:
        pass
    try:
        mempool_stats = await fetch_json(session, "https://mempool.space/api/mempool")
    except Exception:
        pass
    try:
        bh_txt = await fetch_text(session, "https://mempool.space/api/blocks/tip/height")
        block_height = int(bh_txt.strip())
    except Exception:
        pass
    try:
        txs = await fetch_json(session, "https://mempool.space/api/mempool/recent")
        now_ts = int(time.time())
        for tx in txs:
            btc_v = float(tx.get("value", 0.0)) / 1e8
            if btc_v >= 12.0:
                txid = str(tx.get("txid", ""))
                fee_sats = int(tx.get("fee", 0))
                vsize = max(int(tx.get("vsize", 1)), 1)
                whales.append({
                    "id": "tx-" + txid[:14],
                    "txid": txid,
                    "btc": round(btc_v, 2),
                    "usd": round(btc_v * max(btc_px, 1.0), 0),
                    "fee_rate": round(fee_sats / vsize, 1),
                    "timestamp": now_ts,
                    "url": f"https://mempool.space/tx/{txid}",
                    "tag": "WHALE TRANSFER" if btc_v >= 100.0 else "LARGE TX",
                })
    except Exception:
        pass

    return {
        "block_height": block_height,
        "fast_fee_sat_vb": int(fees.get("fastestFee", 0)),
        "half_hour_fee": int(fees.get("halfHourFee", 0)),
        "hour_fee": int(fees.get("hourFee", 0)),
        "mempool_tx_count": int(mempool_stats.get("count", 0)),
        "mempool_vsize_mb": round(float(mempool_stats.get("vsize", 0)) / 1e6, 2),
        "whale_txs": whales[:16],
    }


async def collect_news(session: aiohttp.ClientSession) -> list[dict[str, Any]]:
    raw_items: list[dict[str, Any]] = []

    async def pull_rss(name: str, url: str) -> None:
        try:
            xml_txt = await fetch_text(session, url)
            root = ET.fromstring(xml_txt)
            for node in root.findall(".//item")[:12]:
                title = html.unescape((node.findtext("title") or "").strip())
                desc_html = (node.findtext("description") or "") + " " + (node.findtext("{http://purl.org/rss/1.0/modules/content/}encoded") or "")
                img = extract_best_image(node, desc_html)
                summary = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", node.findtext("description") or ""))).strip()[:200]
                link = (node.findtext("link") or "").strip()
                pub = (node.findtext("pubDate") or "").strip()
                if not title:
                    continue
                coin = detect_target_coin(f"{title} {summary}")
                try:
                    ts = int(parsedate_to_datetime(pub).timestamp())
                except Exception:
                    ts = int(time.time())
                raw_items.append({
                    "coin": coin,
                    "source": name.replace(" BTC", "").replace(" Alts", ""),
                    "title": title,
                    "summary": summary or title,
                    "image_url": img,
                    "url": link,
                    "timestamp": ts,
                })
        except Exception:
            return

    await asyncio.gather(*(pull_rss(n, u) for n, u in RSS_FEEDS.items()))

    for api_cat in ("BTC", "ETH", "SOL", "Altcoin"):
        try:
            cc = await fetch_json(session, f"https://min-api.cryptocompare.com/data/v2/news/?lang=EN&categories={api_cat}")
            for row in cc.get("Data", [])[:14]:
                title = html.unescape(str(row.get("title", "")).strip())
                body = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", str(row.get("body", ""))))).strip()[:200]
                img = str(row.get("imageurl", "")).strip()
                if not title:
                    continue
                raw_items.append({
                    "coin": detect_target_coin(f"{title} {body}"),
                    "source": str(row.get("source_info", {}).get("name") or "CryptoCompare"),
                    "title": title,
                    "summary": body or title,
                    "image_url": img,
                    "url": str(row.get("url", "")),
                    "timestamp": int(row.get("published_on", int(time.time()))),
                })
        except Exception:
            continue

    raw_items.sort(key=lambda x: x["timestamp"])
    return raw_items


async def build_snapshot(output_path: Path) -> dict[str, Any]:
    async with aiohttp.ClientSession() as session:
        coin_bars_list = await asyncio.gather(*(fetch_coin_1h_bars(session, c) for c in WATCHLIST))
        coin_bars_map = {c: b for c, b in zip(WATCHLIST, coin_bars_list)}
        btc_spot = coin_bars_map["BTC"][-1]["close"] if coin_bars_map["BTC"] else 0.0

        deriv_data, onchain_data, raw_news = await asyncio.gather(
            fetch_btc_derivatives_series(session, btc_spot),
            fetch_onchain_section(session, btc_spot),
            collect_news(session),
        )

    btc_bars = coin_bars_map.get("BTC", [])
    btc_closes = np.array([b["close"] for b in btc_bars], dtype=np.float64) if btc_bars else np.zeros(0)

    if len(btc_bars) >= 10:
        op = np.array([b["open"] for b in btc_bars], dtype=np.float64)
        hi = np.array([b["high"] for b in btc_bars], dtype=np.float64)
        lo = np.array([b["low"] for b in btc_bars], dtype=np.float64)
        _, ann_gk = compute_causal_gk_bar_sigma(op, hi, lo, btc_closes, window=24)
        ent_arr = compute_causal_shannon_entropy(btc_closes, window=24)
        btc_regime = compute_uncertainty_regime(
            entropy=float(ent_arr[-1]),
            gk_vol_pct=float(ann_gk[-1]),
            kalman_z=float(btc_bars[-1].get("kf_z", 0.0)),
            funding_pct=deriv_data["funding_rate_pct"],
        )
    else:
        btc_regime = compute_uncertainty_regime(0.85, 45.0, 0.0, deriv_data["funding_rate_pct"])

    watchlist: dict[str, dict[str, Any]] = {}
    for coin in WATCHLIST:
        bars = coin_bars_map.get(coin, [])
        if len(bars) >= 2:
            cl = np.array([b["close"] for b in bars], dtype=np.float64)
            px = float(cl[-1])
            ref24 = float(bars[max(0, len(bars) - 24)]["open"])
            chg24 = ((px - ref24) / max(ref24, 1e-8)) * 100.0
            if coin == "BTC" or len(btc_closes) < 10:
                b_val, a_val = 1.0, 0.0
            else:
                ml = min(len(cl), len(btc_closes))
                ba, aa = compute_causal_rolling_beta_alpha(cl[-ml:], btc_closes[-ml:], window=24)
                b_val, a_val = float(ba[-1]), float(aa[-1])
            watchlist[coin] = {
                "price": round(px, 4 if px < 10 else 2),
                "chg_24h_pct": round(chg24, 2),
                "beta_btc": round(b_val, 2),
                "alpha_24h_pct": round(a_val, 2),
            }
        else:
            watchlist[coin] = {"price": 0.0, "chg_24h_pct": 0.0, "beta_btc": 1.0, "alpha_24h_pct": 0.0}

    pos_regime = classify_derivatives_positioning(
        price_chg_24h_pct=watchlist["BTC"]["chg_24h_pct"],
        oi_chg_24h_pct=deriv_data["oi_chg_24h_pct"],
        funding_rate_pct=deriv_data["funding_rate_pct"],
        funding_z=deriv_data["funding_z"],
    )
    deriv_data["positioning"] = pos_regime

    eng = CausalNewsImpactEngine()
    btc_news: list[dict[str, Any]] = []
    alt_news: list[dict[str, Any]] = []
    seen: set[str] = set()

    for item in raw_news:
        evt = eng.score_news(
            coin=item["coin"],
            source=item["source"],
            title=item["title"],
            summary=item["summary"],
            image_url=item["image_url"],
            url=item["url"],
            timestamp=item["timestamp"],
            coin_bars=coin_bars_map.get(item["coin"], btc_bars),
        )
        key = re.sub(r"\W+", "", item["title"].lower())[:68]
        if key in seen:
            continue
        seen.add(key)
        if evt.section == "BTC_NEWS":
            btc_news.append(asdict(evt))
        else:
            alt_news.append(asdict(evt))

    btc_news.sort(key=lambda x: x["timestamp"], reverse=True)
    alt_news.sort(key=lambda x: x["timestamp"], reverse=True)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "btc_regime": btc_regime,
        "derivatives": deriv_data,
        "onchain": onchain_data,
        "watchlist": watchlist,
        "candles_1h": coin_bars_map,
        "btc_news": btc_news[:40],
        "alt_news": alt_news[:40],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("docs/desk_snapshot.json"))
    args = parser.parse_args()
    snap = asyncio.run(build_snapshot(args.output))
    print(f"Synced BTC News={len(snap['btc_news'])} | Alt News={len(snap['alt_news'])} | Whales={len(snap['onchain']['whale_txs'])}")
