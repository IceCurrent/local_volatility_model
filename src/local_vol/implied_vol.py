"""Implied-volatility solvers.

After we have a parity-implied forward / discount per maturity, every quote
can be inverted for its own implied vol. ``_solve_iv_from_price`` uses a
guarded Newton step (with vega) and falls back to a Brent bracket on
``[1e-6, 5.0]``. ``add_implied_vols_from_mids`` is the driver that fills in
implied vols for mid / bid / ask of both calls and puts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .black_scholes import bs_price_fwd, bs_vega_fwd
from .forward_curve import infer_forward_discount_from_parity_best


def _solve_iv_from_price(
    price: float,
    F: float,
    K: float,
    T: float,
    D: float,
    is_call: bool,
    init: float | None = None,
    tol: float = 1e-7,
    max_iter: int = 30,
) -> float:
    """Invert ``bs_price_fwd`` for sigma at a single quote."""
    if not all(np.isfinite([price, F, K, T, D])):
        return np.nan
    if price <= 0 or F <= 0 or K <= 0 or T <= 0 or D <= 0:
        return np.nan

    if is_call:
        intrinsic = D * max(F - K, 0.0)
        upper = D * F
    else:
        intrinsic = D * max(K - F, 0.0)
        upper = D * K

    if price < intrinsic - 1e-10 or price > upper + 1e-10:
        return np.nan

    price = min(max(price, intrinsic + 1e-12), upper - 1e-12)

    if init is None or not np.isfinite(init) or init <= 0:
        sig = 0.2
    else:
        sig = float(init)
    sig = min(max(sig, 1e-6), 5.0)

    for _ in range(max_iter):
        px = bs_price_fwd(F, K, T, sig, D=D, is_call=is_call)
        diff = px - price
        if abs(diff) < tol:
            return sig
        vega = bs_vega_fwd(F, K, T, sig, D=D)
        if not np.isfinite(vega) or vega < 1e-10:
            break
        sig -= diff / vega
        if sig <= 1e-8 or sig > 5.0:
            sig = min(max(sig, 1e-6), 5.0)

    try:
        def f(x):
            return bs_price_fwd(F, K, T, x, D=D, is_call=is_call) - price

        lo, hi = 1e-6, 5.0
        flo, fhi = f(lo), f(hi)
        if flo == 0:
            return lo
        if fhi == 0:
            return hi
        if flo * fhi > 0:
            return np.nan
        return brentq(f, lo, hi, maxiter=100, xtol=1e-8)
    except Exception:
        return np.nan


def add_implied_vols_from_mids(
    df: pd.DataFrame, fc: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Add solved implied vols from mid / bid / ask using parity-implied F, D.

    Requires columns ``C_MID, P_MID, K, T`` (plus bid/ask if you want IV
    spreads). When ``fc`` is ``None`` the forward curve is inferred on the
    fly via ``infer_forward_discount_from_parity_best``.
    """
    out = df.copy()
    if "C_MID" not in out.columns or "P_MID" not in out.columns:
        raise KeyError("Expected columns C_MID and P_MID in df.")
    if fc is None:
        fc = infer_forward_discount_from_parity_best(out)

    out = out.merge(
        fc[["T", "F", "D", "r_eff", "carry_eff", "q_eff"]], on="T", how="left"
    )

    F = out["F"].to_numpy()
    D = out["D"].to_numpy()
    K = out["K"].to_numpy()
    T = out["T"].to_numpy()
    C_mid = out["C_MID"].to_numpy()
    P_mid = out["P_MID"].to_numpy()
    C_ask = out["C_ASK"].to_numpy()
    P_ask = out["P_ASK"].to_numpy()
    C_bid = out["C_BID"].to_numpy()
    P_bid = out["P_BID"].to_numpy()
    C_iv0 = out["C_IV"].to_numpy() if "C_IV" in out.columns else np.full(len(out), np.nan)
    P_iv0 = out["P_IV"].to_numpy() if "P_IV" in out.columns else np.full(len(out), np.nan)

    n = len(out)
    C_iv = np.full(n, np.nan)
    P_iv = np.full(n, np.nan)
    C_iv_ask = np.full(n, np.nan)
    P_iv_ask = np.full(n, np.nan)
    C_iv_bid = np.full(n, np.nan)
    P_iv_bid = np.full(n, np.nan)

    mask = (
        np.isfinite(F) & (F > 0)
        & np.isfinite(D) & (D > 0)
        & np.isfinite(K) & (K > 0)
        & np.isfinite(T) & (T > 0)
    )
    for i in np.where(mask)[0]:
        C_iv[i] = _solve_iv_from_price(C_mid[i], F[i], K[i], T[i], D[i], True, init=C_iv0[i])
        P_iv[i] = _solve_iv_from_price(P_mid[i], F[i], K[i], T[i], D[i], False, init=P_iv0[i])
        C_iv_bid[i] = _solve_iv_from_price(C_bid[i], F[i], K[i], T[i], D[i], True, init=C_iv0[i])
        C_iv_ask[i] = _solve_iv_from_price(C_ask[i], F[i], K[i], T[i], D[i], True, init=C_iv0[i])
        P_iv_bid[i] = _solve_iv_from_price(P_bid[i], F[i], K[i], T[i], D[i], False, init=P_iv0[i])
        P_iv_ask[i] = _solve_iv_from_price(P_ask[i], F[i], K[i], T[i], D[i], False, init=P_iv0[i])

    out["C_IV_SOLVE"] = C_iv
    out["P_IV_SOLVE"] = P_iv
    out["C_IV_BID"] = C_iv_bid
    out["C_IV_ASK"] = C_iv_ask
    out["C_IV_Spread"] = C_iv_ask - C_iv_bid
    out["P_IV_BID"] = P_iv_bid
    out["P_IV_ASK"] = P_iv_ask
    out["P_IV_Spread"] = P_iv_ask - P_iv_bid

    return out
