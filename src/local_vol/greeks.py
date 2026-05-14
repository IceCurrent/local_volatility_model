"""Finite-difference Greeks from the local-vol PDE pricer.

- ``pde_greeks_fd_constant_vol`` -- runs the PDE against a flat
  ``ConstVolInterp`` and bumps spot / time / vol. Used in BS validation.
- ``pde_greeks_fd``              -- the same but against an arbitrary LV
  interpolator, with optional 5-point stencils (cleaner gamma).
- ``lv_pde_greeks_one``          -- thin wrapper that tags rows with the
  option metadata.
"""

from __future__ import annotations

import numpy as np

from .pricing import ConstVolInterp, price_localvol_pde


def pde_greeks_fd_constant_vol(
    *,
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma0: float,
    is_call: bool,
    nx: int = 801,
    nt: int = 4000,
    x_width: float = 8.0,
    dS_rel: float = 1e-3,
    dT: float = 1.0 / 252.0,
    dvol: float = 1e-3,
):
    """PDE greeks against a constant-vol surface; used by the BS validation."""
    S0 = float(S0); K = float(K); T = float(T)
    r = float(r); q = float(q); sigma0 = float(sigma0)
    carry = r - q

    interp_ty = ConstVolInterp(sigma0)
    T_grid = np.array([0.0, max(2.0 * T, 1.0)], dtype=float)
    y_grid = np.array([-5.0, 5.0], dtype=float)
    F_t_func = lambda t: float(S0 * np.exp(carry * float(t)))

    class _BumpedInterp:
        def __init__(self, base, bump):
            self.base, self.bump = base, float(bump)

        def __call__(self, X):
            return np.asarray(self.base(X), float) + self.bump

    def _price(S, T_, vol_bump=0.0):
        interp_use = interp_ty if vol_bump == 0.0 else _BumpedInterp(interp_ty, vol_bump)
        return float(price_localvol_pde(
            S0=float(S), K=K, T=float(T_),
            interp_ty=interp_use, y_grid=y_grid, T_grid=T_grid,
            for_call=bool(is_call), r=r, carry=carry, F_t_func=F_t_func,
            nx=int(nx), nt=int(nt), x_width=float(x_width), bump_rel=None,
        ))

    V0 = _price(S0, T, 0.0)
    hS = max(1e-8, dS_rel * S0)
    Vup = _price(S0 + hS, T, 0.0)
    Vdn = _price(S0 - hS, T, 0.0)
    delta = (Vup - Vdn) / (2.0 * hS)
    gamma = (Vup - 2.0 * V0 + Vdn) / (hS * hS)

    dT_eff = min(float(dT), max(T - 1e-8, 0.0))
    theta = np.nan
    if dT_eff > 0:
        theta = (_price(S0, T - dT_eff, 0.0) - V0) / dT_eff

    vega = np.nan
    if dvol > 0:
        vega = (_price(S0, T, +dvol) - _price(S0, T, -dvol)) / (2.0 * dvol)

    return {"price": float(V0), "delta": float(delta), "gamma": float(gamma),
            "vega": float(vega), "theta": float(theta)}


def pde_greeks_fd(
    *,
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    is_call: bool,
    nx: int = 801,
    nt: int = 4000,
    x_width: float = 8.0,
    dS_rel: float = 1e-3,
    dT: float = 1.0 / 252.0,
    dvol: float = 1e-3,
    interp_ty=None,
    T_grid=None,
    y_grid=None,
    F_t_func=None,
    use_5pt: bool = True,
):
    """PDE greeks against an arbitrary LV interpolator.

    The forward curve ``F_t_func`` is held fixed at the *unbumped* spot so
    that the ``y = ln(S/F(t))`` mapping stays consistent across spot bumps.
    """
    S0 = float(S0); K = float(K); T = float(T)
    r = float(r); q = float(q)
    carry = r - q

    S0_base = S0
    if F_t_func is None:
        F_t_func = lambda t: float(S0_base * np.exp(carry * float(t)))

    class _BumpedInterp:
        def __init__(self, base, bump):
            self.base, self.bump = base, float(bump)

        def __call__(self, X):
            return np.asarray(self.base(X), float) + self.bump

    def _price(S_for_pde, T_, vol_bump=0.0):
        interp_use = interp_ty if vol_bump == 0.0 else _BumpedInterp(interp_ty, vol_bump)
        return float(price_localvol_pde(
            S0=float(S_for_pde), K=K, T=float(T_),
            interp_ty=interp_use, y_grid=y_grid, T_grid=T_grid,
            for_call=bool(is_call), r=r, carry=carry, F_t_func=F_t_func,
            nx=int(nx), nt=int(nt), x_width=float(x_width), bump_rel=None,
        ))

    V0 = _price(S0, T, 0.0)
    hS = max(1e-8, dS_rel * S0)

    if use_5pt:
        Vm2 = _price(S0 - 2 * hS, T, 0.0)
        Vm1 = _price(S0 - 1 * hS, T, 0.0)
        Vp1 = _price(S0 + 1 * hS, T, 0.0)
        Vp2 = _price(S0 + 2 * hS, T, 0.0)
        delta = (Vm2 - 8 * Vm1 + 8 * Vp1 - Vp2) / (12 * hS)
        gamma = (-Vp2 + 16 * Vp1 - 30 * V0 + 16 * Vm1 - Vm2) / (12 * hS * hS)
    else:
        Vup = _price(S0 + hS, T, 0.0)
        Vdn = _price(S0 - hS, T, 0.0)
        delta = (Vup - Vdn) / (2 * hS)
        gamma = (Vup - 2 * V0 + Vdn) / (hS * hS)

    dT_eff = min(float(dT), max(T - 1e-8, 0.0))
    theta = np.nan
    if dT_eff > 0:
        theta = (_price(S0, T - dT_eff, 0.0) - V0) / dT_eff

    vega = np.nan
    if dvol > 0:
        vega = (_price(S0, T, +dvol) - _price(S0, T, -dvol)) / (2 * dvol)

    return {"price": float(V0), "delta": float(delta), "gamma": float(gamma),
            "vega": float(vega), "theta": float(theta)}


def lv_pde_greeks_one(
    *,
    S0: float,
    K: float,
    T: float,
    interp_ty,
    T_grid,
    y_grid,
    r: float,
    q: float,
    F_t_func,
    is_call: bool,
    nx: int = 401,
    nt: int = 1200,
    x_width: float = 8.0,
    dS_rel: float = 2e-3,
    dT: float = 1 / 252,
    dvol: float = 1e-3,
):
    """One-row LV greek -- thin wrapper that tags the output with metadata."""
    out = pde_greeks_fd(
        S0=S0, K=K, T=T,
        interp_ty=interp_ty, T_grid=T_grid, y_grid=y_grid,
        is_call=is_call, r=r, q=q, F_t_func=F_t_func,
        nx=nx, nt=nt, x_width=x_width, dS_rel=dS_rel, dT=dT, dvol=dvol, use_5pt=True,
    )
    out.update({
        "S0": float(S0), "K": float(K), "T": float(T),
        "type": "C" if is_call else "P",
        "nx": int(nx), "nt": int(nt), "x_width": float(x_width),
        "dS_rel": float(dS_rel), "dT": float(dT), "dvol": float(dvol),
    })
    return out
