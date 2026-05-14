"""Pricers under the local-volatility model.

Two engines:

- ``price_localvol_mc``  -- log-Euler Monte Carlo with optional antithetics.
- ``price_localvol_pde`` -- Crank-Nicolson in ``x = ln(S / S0)`` with a
  Thomas-algorithm tridiagonal solve.

Both use the same ``sigma_loc(t, S)`` interface coming out of
``build_lv_interpolator_pde`` -> ``sigma_loc_S_t``.
"""

from __future__ import annotations

import numpy as np

from .local_volatility import sigma_loc_S_t


# ---------------------------------------------------------------------------
# Constant-vol "interpolators" -- useful for PDE-vs-BS validation
# ---------------------------------------------------------------------------
def make_constant_interp(sigma0: float):
    """Return a callable compatible with the LV interpolator interface."""
    sigma0 = float(sigma0)

    def _interp(pts):
        pts = np.asarray(pts)
        n = pts.shape[0]
        return np.full(n, sigma0, dtype=float)

    return _interp


class ConstVolInterp:
    """Object-style constant-vol interpolator (so we can ``+ bump``)."""

    def __init__(self, sigma0: float):
        self.sigma0 = float(sigma0)

    def __call__(self, X):
        X = np.asarray(X)
        n = X.shape[0] if X.ndim == 2 else 1
        return np.full(n, self.sigma0, dtype=float)


# ---------------------------------------------------------------------------
# Thomas tri-diagonal solver
# ---------------------------------------------------------------------------
def _thomas_tridiag(a, b, c, d):
    """Solve ``a[i] x[i-1] + b[i] x[i] + c[i] x[i+1] = d[i]`` with
    ``a[0] = c[-1] = 0``.
    """
    n = len(b)
    a = np.array(a, float, copy=True)
    b = np.array(b, float, copy=True)
    c = np.array(c, float, copy=True)
    d = np.array(d, float, copy=True)

    for i in range(1, n):
        w = a[i] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]

    x = np.empty(n, float)
    x[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------
def price_localvol_mc(
    S0,
    K,
    T,
    interp_ty,
    y_grid,
    for_call: bool = False,
    r: float = 0.0,
    n_paths: int = 200_000,
    n_steps: int = 800,
    seed: int = 0,
    carry: float | None = None,
    F_t_func=None,
    antithetic: bool = True,
):
    """European vanilla under local vol via log-Euler.

    ``r`` is the discount rate, ``carry = r - q`` is the drift of
    ``ln S``. ``F_t_func(t)`` (if given) overrides the implied forward used
    to map ``S -> y``.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    sqrt_dt = np.sqrt(dt)

    if antithetic:
        n_paths = int(n_paths // 2) * 2

    X = np.full(n_paths, np.log(S0), dtype=float)
    t = 0.0

    drift = float(carry if carry is not None else 0.0)

    for _ in range(n_steps):
        S = np.exp(X)
        sig = sigma_loc_S_t(t, S, S0, interp_ty=interp_ty, y_grid=y_grid, carry=carry, F_t_func=F_t_func)

        if antithetic:
            Z = rng.standard_normal(n_paths // 2)
            Z = np.concatenate([Z, -Z])
        else:
            Z = rng.standard_normal(n_paths)

        X += (drift - 0.5 * sig ** 2) * dt + sig * sqrt_dt * Z
        t += dt

    ST = np.exp(X)
    payoff = np.maximum(ST - K, 0.0) if for_call else np.maximum(K - ST, 0.0)
    disc = np.exp(-r * T)

    price = disc * payoff.mean()
    stderr = disc * payoff.std(ddof=1) / np.sqrt(n_paths)
    return price, stderr


# ---------------------------------------------------------------------------
# Crank-Nicolson PDE in log-spot
# ---------------------------------------------------------------------------
def price_localvol_pde(
    S0: float,
    K: float,
    T: float,
    interp_ty,
    y_grid=None,
    T_grid=None,
    for_call: bool = False,
    r: float = 0.0,
    carry: float | None = None,
    F_t_func=None,
    nx: int = 401,
    nt: int = 1000,
    x_width: float = 1.0,
    bump_rel: float | None = None,
    sigma=None,
    sigma_up: bool = False,
    sigma_down: bool = False,
):
    """European option price under LV using Crank-Nicolson in
    ``x = ln(S / S0)``.

    Dynamics:
        ``dS = (r - q) S dt + sigma_loc(t, S) S dW``,
    ``carry = r - q``. The PDE in ``x``:
        ``V_t + A V_x + B V_xx - r V = 0``
    with ``B = 0.5 sigma^2`` and ``A = (r-q) - 0.5 sigma^2``.

    Set ``bump_rel`` to also return a bumped-spot delta.
    """
    if T <= 0:
        if for_call:
            v = max(S0 - K, 0.0)
            return v if bump_rel is None else (v, 1.0 if S0 > K else 0.0)
        v = max(K - S0, 0.0)
        return v if bump_rel is None else (v, -1.0 if S0 < K else 0.0)

    nx = int(nx)
    nt = int(nt)
    if nx < 51:
        raise ValueError("nx too small; use >= 201 for stability.")
    if nt < 50:
        raise ValueError("nt too small; use >= 200 for stability.")
    if nx % 2 == 0:
        nx += 1

    x = np.linspace(-x_width, x_width, nx)
    dx = x[1] - x[0]
    S = S0 * np.exp(x)
    dt = T / nt
    inv_dx = 1.0 / dx
    inv_dx2 = 1.0 / (dx * dx)

    V = np.maximum(S - K, 0.0) if for_call else np.maximum(K - S, 0.0)

    def apply_boundaries(Vvec, t_now):
        tau = max(T - t_now, 0.0)
        Smin, Smax = S[0], S[-1]
        disc_r = np.exp(-r * tau)
        if F_t_func is None:
            carry_eff = float(carry if carry is not None else 0.0)
            F_t = S0 * np.exp(carry_eff * tau)
            disc_q = (F_t / S0) * disc_r
        else:
            disc_q = (F_t_func(tau) / S0) * disc_r

        if for_call:
            Vvec[0] = 0.0
            Vvec[-1] = max(Smax * disc_q - K * disc_r, 0.0)
        else:
            Vvec[-1] = 0.0
            Vvec[0] = max(K * disc_r - Smin * disc_q, 0.0)
        return Vvec

    V = apply_boundaries(V, t_now=T)

    t_next = T
    for n in range(nt):
        t = T - (n + 1) * dt
        t_mid = 0.5 * (t + t_next)
        tau_mid = T - t_mid

        if sigma is not None:
            sig = sigma
            if sigma_up:
                sig = sigma + 0.0001
            elif sigma_down:
                sig = sigma - 0.0001
        else:
            sig = sigma_loc_S_t(
                tau_mid,
                S,
                S0,
                interp_ty=interp_ty,
                y_grid=y_grid,
                T_grid=T_grid,
                carry=carry,
                F_t_func=F_t_func,
            )
        sig = np.maximum(sig, 1e-12)

        eps = max(1e-5, 0.5 * dt)
        if F_t_func is None:
            carry_eff = float(carry if carry is not None else 0.0)
            _F = lambda tt, _c=carry_eff: S0 * np.exp(_c * tt)
        else:
            _F = F_t_func
        mu = (np.log(_F(tau_mid + eps)) - np.log(_F(tau_mid - eps))) / (2 * eps)

        B = 0.5 * sig * sig
        A = mu - 0.5 * sig * sig

        lower = B * inv_dx2 - 0.5 * A * inv_dx
        diag = -2.0 * B * inv_dx2 - r
        upper = B * inv_dx2 + 0.5 * A * inv_dx

        i0, i1 = 1, nx - 2

        a = -0.5 * dt * lower[i0 : i1 + 1]
        b = 1.0 - 0.5 * dt * diag[i0 : i1 + 1]
        c = -0.5 * dt * upper[i0 : i1 + 1]

        rhs = (
            (1.0 + 0.5 * dt * diag[i0 : i1 + 1]) * V[i0 : i1 + 1]
            + (0.5 * dt * upper[i0 : i1 + 1]) * V[i0 + 1 : i1 + 2]
            + (0.5 * dt * lower[i0 : i1 + 1]) * V[i0 - 1 : i1]
        )
        rhs[0] -= a[0] * V[0]
        rhs[-1] -= c[-1] * V[-1]

        a[0] = 0.0
        c[-1] = 0.0

        V[i0 : i1 + 1] = _thomas_tridiag(a, b, c, rhs)
        V = apply_boundaries(V, t_now=t)
        t_next = t

    mid = nx // 2
    price = float(V[mid])

    if bump_rel is None:
        return price

    h = max(1e-8, float(bump_rel) * S0)
    p_up = price_localvol_pde(
        S0 + h, K, T, interp_ty, y_grid, T_grid, for_call,
        r=r, carry=carry, F_t_func=F_t_func, nx=nx, nt=nt, x_width=x_width, bump_rel=None,
    )
    p_dn = price_localvol_pde(
        S0 - h, K, T, interp_ty, y_grid, T_grid, for_call,
        r=r, carry=carry, F_t_func=F_t_func, nx=nx, nt=nt, x_width=x_width, bump_rel=None,
    )
    return price, float((p_up - p_dn) / (2.0 * h))
