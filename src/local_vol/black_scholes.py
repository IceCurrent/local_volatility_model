"""Vectorised Black-Scholes pricer, greeks, and a couple of rate helpers.

All option formulas are written in the *forward* form

    Call = D * (F * N(d1) - K * N(d2))
    Put  = D * (K * N(-d2) - F * N(-d1))

where ``F`` is the forward at maturity ``T`` and ``D`` is the discount
factor. This is consistent with how forwards / discounts are inferred from
put-call parity elsewhere in the project.
"""

from __future__ import annotations

from math import exp, log, sqrt

import numpy as np
import requests
from scipy.special import erf as _erf
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Discount / rate helpers
# ---------------------------------------------------------------------------
def fred_sofr_on(dt: str, api_key: str) -> float:
    """Fetch the SOFR overnight rate from FRED on a given ``YYYY-MM-DD`` date.

    Returns the rate in decimal form (``0.0532`` for 5.32%).
    """
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": "SOFR",
        "api_key": api_key,
        "file_type": "json",
        "observation_start": dt,
        "observation_end": dt,
    }
    j = requests.get(url, params=params, timeout=30).json()
    obs = j["observations"]
    if not obs or obs[0]["value"] == ".":
        raise ValueError(f"No SOFR for {dt}")
    return float(obs[0]["value"]) / 100.0


def discount_factor_flat_sofr(T: float, r: float) -> float:
    return float(np.exp(-r * T))


# ---------------------------------------------------------------------------
# Normal pdf / cdf (no SciPy dependency for these hot paths)
# ---------------------------------------------------------------------------
def _norm_cdf(x):
    return 0.5 * (1.0 + _erf(x / np.sqrt(2.0)))


def _norm_pdf(x):
    return (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * x * x)


# ---------------------------------------------------------------------------
# Forward-form BS pricer and greeks
# ---------------------------------------------------------------------------
def bs_price_fwd(F, K, T, sigma, D=1.0, is_call=True):
    """Black-Scholes price using forward ``F`` and discount ``D``."""
    F = np.asarray(F)
    K = np.asarray(K)
    T = np.asarray(T)
    sigma = np.asarray(sigma)
    D = np.asarray(D)

    eps = 1e-16
    sqrtT = np.sqrt(np.maximum(T, eps))
    sig_sqrtT = np.maximum(sigma * sqrtT, 1e-12)
    d1 = (np.log(np.maximum(F, eps) / np.maximum(K, eps)) + 0.5 * sigma * sigma * T) / sig_sqrtT
    d2 = d1 - sig_sqrtT

    call = D * (F * _norm_cdf(d1) - K * _norm_cdf(d2))
    put = D * (K * _norm_cdf(-d2) - F * _norm_cdf(-d1))
    return np.where(is_call, call, put)


def bs_vega_fwd(F, K, T, sigma, D=1.0):
    """``∂Price/∂sigma`` in forward form, vectorised."""
    F = np.asarray(F)
    K = np.asarray(K)
    T = np.asarray(T)
    sigma = np.asarray(sigma)
    D = np.asarray(D)

    eps = 1e-16
    sqrtT = np.sqrt(np.maximum(T, eps))
    sig_sqrtT = np.maximum(sigma * sqrtT, 1e-12)
    d1 = (np.log(np.maximum(F, eps) / np.maximum(K, eps)) + 0.5 * sigma * sigma * T) / sig_sqrtT
    return D * F * sqrtT * _norm_pdf(d1)


def bs_delta_fwd(F, K, T, sigma, D=1.0, is_call=True):
    """Forward-form Black-Scholes delta (already discounted)."""
    T = max(T, 1e-12)
    sigma = np.maximum(sigma, 1e-12)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / (sigma * np.sqrt(T))
    if is_call:
        return D * norm.cdf(d1)
    return D * (norm.cdf(d1) - 1.0)


# ---------------------------------------------------------------------------
# Full BS greeks (spot/q form) -- used in PDE validation
# ---------------------------------------------------------------------------
def bs_price_greeks_flat(
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    *,
    is_call: bool,
) -> dict:
    """Return ``{price, delta, gamma, vega, theta}`` for a flat-rate BS model.

    ``theta`` is per year; ``vega`` is per 1.0 vol (not per 1%).
    """
    S0 = float(S0)
    K = float(K)
    T = float(T)
    r = float(r)
    q = float(q)
    sigma = float(sigma)

    if T <= 0:
        if is_call:
            price = max(S0 - K, 0.0)
            delta = 1.0 if S0 > K else 0.0
        else:
            price = max(K - S0, 0.0)
            delta = -1.0 if S0 < K else 0.0
        return {"price": price, "delta": delta, "gamma": 0.0, "vega": 0.0, "theta": 0.0}

    sig = max(sigma, 1e-12)
    vol_sqrtT = sig * sqrt(T)

    d1 = (log(S0 / K) + (r - q + 0.5 * sig * sig) * T) / vol_sqrtT
    d2 = d1 - vol_sqrtT

    disc_r = exp(-r * T)
    disc_q = exp(-q * T)

    Nd1 = norm.cdf(d1)
    Nd2 = norm.cdf(d2)
    n_d1 = norm.pdf(d1)

    if is_call:
        price = S0 * disc_q * Nd1 - K * disc_r * Nd2
        delta = disc_q * Nd1
        theta = (
            -S0 * disc_q * n_d1 * sig / (2 * sqrt(T))
            - r * K * disc_r * Nd2
            + q * S0 * disc_q * Nd1
        )
    else:
        price = K * disc_r * norm.cdf(-d2) - S0 * disc_q * norm.cdf(-d1)
        delta = disc_q * (Nd1 - 1.0)
        theta = (
            -S0 * disc_q * n_d1 * sig / (2 * sqrt(T))
            + r * K * disc_r * norm.cdf(-d2)
            - q * S0 * disc_q * norm.cdf(-d1)
        )

    gamma = disc_q * n_d1 / (S0 * vol_sqrtT)
    vega = S0 * disc_q * n_d1 * sqrt(T)

    return {
        "price": float(price),
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta": float(theta),
    }
