"""Dupire local volatility from the calibrated SVI surface.

Pipeline per call:

1. Evaluate ``w(T, y)`` on the ``(T, y)`` grid from the calibrated SVI
   parameters.
2. Enforce calendar arbitrage-freeness column-wise with isotonic
   regression in ``T``.
3. Take numerical derivatives in ``T`` and ``y`` (you can swap in a
   smoothing pass via ``smooth_in_y`` or PCHIP via
   ``smooth_in_T_and_dwdT_monotone``).
4. Compute the Dupire denominator ``D(y) = (1 - y*w_y / (2w))^2 -
   (w_y^2/4)(1/w + 1/4) + 0.5*w_yy`` and ``sigma_loc = sqrt(w_T / D)``.

``build_lv_interpolator_pde`` builds a ``RegularGridInterpolator`` over
``(T, y)`` for use by the PDE / MC pricers, with safe clipping at the
boundary so the pricer never extrapolates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.signal import savgol_filter
from sklearn.isotonic import IsotonicRegression

from .config import SMOOTH_Y_POLY, SMOOTH_Y_WIN
from .svi import svi_dupire_D, svi_raw_w, w_der


def smooth_in_y(W: np.ndarray) -> np.ndarray:
    """Per-row (constant T) Savitzky-Golay smoothing in the ``y`` direction."""
    W_sm = W.copy()
    ny = W.shape[1]
    win = SMOOTH_Y_WIN
    if win >= ny:
        win = ny if ny % 2 == 1 else ny - 1
    if win >= 5:
        for i in range(W.shape[0]):
            W_sm[i, :] = savgol_filter(W_sm[i, :], window_length=win, polyorder=SMOOTH_Y_POLY, mode="interp")
    return W_sm


def smooth_monotone_T_curvature_penalty(W_raw, T, lam: float = 1e2, eps: float = 1e-6):
    """Smooth ``W(T)`` with a discrete-second-derivative penalty and force
    ``dW/dT >= eps`` (calendar floor).
    """
    n = len(W_raw)
    dt = np.diff(T)

    D2 = np.zeros((n - 2, n))
    for i in range(n - 2):
        D2[i, i] = 1.0 / dt[i]
        D2[i, i + 1] = -1.0 / dt[i] - 1.0 / dt[i + 1]
        D2[i, i + 2] = 1.0 / dt[i + 1]

    A = np.eye(n) + lam * (D2.T @ D2)
    W_sm = np.linalg.solve(A, W_raw)

    dWdt = np.gradient(W_sm, T)
    for i in range(1, n):
        if dWdt[i] < eps:
            W_sm[i] = W_sm[i - 1] + eps * (T[i] - T[i - 1])

    dWdt = np.maximum(np.gradient(W_sm, T), eps)
    return W_sm, dWdt


def make_calendar_arbitrage_free(W: np.ndarray, Ts: np.ndarray) -> np.ndarray:
    """Force ``W(T, y_j)`` to be monotone non-decreasing in ``T`` for every
    ``y_j`` via isotonic regression.
    """
    W_iso = W.copy()
    ir = IsotonicRegression(increasing=True, out_of_bounds="clip")
    for j in range(W.shape[1]):
        W_iso[:, j] = ir.fit_transform(Ts, W[:, j])
    return W_iso


def smooth_in_T_and_dwdT_monotone(W: np.ndarray, Ts: np.ndarray, *, method: str = "pchip"):
    """Shape-preserving monotone interpolant of ``T -> w(T, y_j)``.

    Returns ``(W_smooth, dwdT)`` evaluated on the same ``Ts`` grid.
    """
    Ts = np.asarray(Ts, float)
    W = np.asarray(W, float)

    if method == "pchip":
        nT, ny = W.shape
        W_s = np.empty_like(W)
        dwdT = np.empty_like(W)
        for j in range(ny):
            f = PchipInterpolator(Ts, W[:, j], extrapolate=True)
            W_s[:, j] = f(Ts)
            dwdT[:, j] = f.derivative()(Ts)
        return W_s, dwdT

    if method == "fd":
        return W.copy(), np.gradient(W, Ts, axis=0)

    raise ValueError("method must be 'pchip' or 'fd'")


def local_vol(svi_params: pd.DataFrame, y_grd: np.ndarray | None = None) -> pd.DataFrame:
    """Evaluate Dupire local vol from calibrated SVI parameters.

    Returns a tidy ``DataFrame`` with columns
    ``[T, y, w, dwdT, dwdy, d2wdy2, dupire_denom, sigma_loc]``.
    """
    p = svi_params.sort_values("T").reset_index(drop=True)
    Ts = np.sort(p["T"].to_numpy())

    if y_grd is None:
        y_grd = np.linspace(-0.2, 0.2, 401)

    nT, ny = len(Ts), len(y_grd)

    W = np.zeros((nT, ny))
    for i, row in p.iterrows():
        W[i, :] = svi_raw_w(y_grd, row.a, row.b, row.rho, row.m, row.eta)

    W = make_calendar_arbitrage_free(W, Ts)

    k = y_grd[None, :]
    dy = y_grd[1] - y_grd[0]

    dwdy = np.gradient(W, dy, axis=1)
    dwdT = np.gradient(W, Ts, axis=0)
    d2wdy2 = np.gradient(dwdy, dy, axis=1)

    D = svi_dupire_D(k, W, dwdy, d2wdy2)

    dwdT_clipped = np.maximum(dwdT, 1e-6)
    D_clipped = np.maximum(D, 1e-6)

    lv2 = dwdT_clipped / D_clipped
    lv2 = np.clip(lv2, 1e-8, 0.25)
    lv = np.sqrt(lv2)

    out = []
    for i, T in enumerate(Ts):
        out.append(
            pd.DataFrame(
                {
                    "T": T,
                    "y": y_grd,
                    "w": W[i, :],
                    "dwdT": dwdT[i, :],
                    "dwdy": dwdy[i, :],
                    "d2wdy2": d2wdy2[i, :],
                    "dupire_denom": D[i, :],
                    "sigma_loc": lv[i, :],
                }
            )
        )

    lv_df = pd.concat(out, ignore_index=True)
    lv_df.loc[lv_df["dupire_denom"] <= 0, "sigma_loc"] = np.nan

    print("dwdT min/max:", dwdT.min(), dwdT.max())
    print("fraction dwdT<1e-8:", np.mean(np.abs(dwdT) < 1e-8))
    print("D min/max:", D.min(), D.max())
    print("fraction D<=0:", np.mean(D <= 0))

    return lv_df


def build_lv_interpolator_pde(
    final: pd.DataFrame, *, y_max: float = 0.30, ny: int = 301
):
    """Build a ``RegularGridInterpolator(t, y)`` over the LV surface.

    Returns ``(interp_pde, T_grid, y_pde, sigma_pde)`` ready for use by the
    PDE / MC pricers. Inputs are clipped to the fit support so the pricer
    never extrapolates.
    """
    g = final[["T", "y", "sigma_loc"]].copy().dropna()

    T_grid = np.sort(g["T"].unique())
    y_fit = np.sort(g["y"].unique())

    Z = (
        g.pivot_table(index="T", columns="y", values="sigma_loc", aggfunc="mean")
        .reindex(index=T_grid, columns=y_fit)
        .ffill(axis=1)
        .bfill(axis=1)
        .ffill(axis=0)
        .bfill(axis=0)
    )

    sigma_fit = np.clip(Z.to_numpy(float), 1e-4, 3.0)
    interp_fit = RegularGridInterpolator(
        (T_grid, y_fit), sigma_fit, bounds_error=False, fill_value=None
    )

    y_max_eff = min(float(y_max), float(max(abs(y_fit[0]), abs(y_fit[-1]))))
    y_pde = np.linspace(-y_max_eff, y_max_eff, int(ny))

    TT, YY = np.meshgrid(T_grid, y_pde, indexing="ij")
    YYc = np.clip(YY, float(y_fit[0]), float(y_fit[-1]))
    pts = np.column_stack([TT.ravel(), YYc.ravel()])
    sigma_pde = interp_fit(pts).reshape(len(T_grid), len(y_pde))
    sigma_pde = np.clip(sigma_pde, 1e-4, 3.0)

    interp_pde = RegularGridInterpolator(
        (T_grid, y_pde), sigma_pde, bounds_error=False, fill_value=None
    )

    print("y_fit range:", y_fit[0], y_fit[-1])
    print("y_pde range:", y_pde[0], y_pde[-1])
    print("sigma_pde floor hits:", np.mean(sigma_pde <= 1e-4))
    print("sigma_pde cap hits:", np.mean(sigma_pde >= 3.0))
    return interp_pde, T_grid, y_pde, sigma_pde


def sigma_loc_S_t(
    t,
    S,
    S0,
    interp_ty,
    y_grid,
    *,
    T_grid=None,
    carry: float | None = None,
    F_t_func=None,
):
    """Evaluate ``sigma_loc(t, S)`` by mapping to ``(t, y=ln(S/F_t))``.

    ``F_t`` comes either from a callable forward curve ``F_t_func(t)`` or
    from ``S0 * exp(carry * t)``.
    """
    if T_grid is not None:
        t = float(np.clip(t, float(T_grid[0]), float(T_grid[-1])))
    S = np.asarray(S, float)

    if F_t_func is not None:
        F_t = float(F_t_func(t))
    else:
        carry = float(carry if carry is not None else 0.0)
        F_t = float(S0 * np.exp(carry * t))

    y = np.log(np.maximum(S, 1e-300) / max(F_t, 1e-300))
    if y_grid is not None:
        y = np.clip(y, float(y_grid[0]), float(y_grid[-1]))
    sig = interp_ty(np.column_stack([np.full_like(y, t, dtype=float), y]))
    return np.clip(np.asarray(sig, float), 1e-6, 5.0)


# ---------------------------------------------------------------------------
# Pre-pricing utilities (optional)
# ---------------------------------------------------------------------------
def convexify_prices_strike(K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Enforce strike-convexity of ``V(K)`` by isotonic regression on the
    first difference.
    """
    K = np.asarray(K)
    V = np.asarray(V)
    idx = np.argsort(K)
    K = K[idx]
    V = V[idx]

    dV = np.diff(V) / np.diff(K)
    K_mid = 0.5 * (K[1:] + K[:-1])

    ir = IsotonicRegression(increasing=True)
    dV_iso = ir.fit_transform(K_mid, dV)

    V_hat = np.zeros_like(V)
    V_hat[0] = V[0]
    for i in range(1, len(V)):
        V_hat[i] = V_hat[i - 1] + dV_iso[i - 1] * (K[i] - K[i - 1])

    V_out = np.empty_like(V_hat)
    V_out[idx] = V_hat
    return V_out


def enforce_parity_from_calls(df: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    """Reset ``P_MID`` to be parity-consistent with ``C_MID`` using ``(F, D)``."""
    out = df.merge(fc[["T", "F", "D"]], on="T", how="left").copy()
    out["A"] = out["F"] * out["D"]
    out["P_MID"] = out["C_MID"] - out["A"] + out["D"] * out["K"]
    return out
