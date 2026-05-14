"""SVI calibration in the *quasi-explicit* parameterization.

The raw SVI total-variance is

    w(y; a, b, rho, m, eta) = a + b * ( rho * (y - m) + sqrt((y - m)^2 + eta^2) )

The quasi-explicit form decomposes the linear-in-(a,p,q) part once ``(m, eta)``
is fixed:

    w(y) = a + p * (y - m) + q * sqrt((y - m)^2 + eta^2)
    with q = b, p = b * rho

This lets us solve ``(a, p, q)`` via weighted LS in closed form and only run
a 2D optimizer over the non-linear pair ``(m, eta)``.

Three penalties are added on top of the residual SSE:

- **Roger-Lee wing slopes**: ``q + p < 2``, ``q - p < 2`` (no static arb).
- **Gatheral butterfly**: density ``g(y) >= 0`` on a dense grid.
- **Calendar crossedness**: previous slice should lie below current one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize


# ---------------------------------------------------------------------------
# SVI primitives
# ---------------------------------------------------------------------------
def svi_raw_w(y, a, b, rho, m, eta):
    z = y - m
    return a + b * (rho * z + np.sqrt(z * z + eta * eta))


def svi_w_apq(y, a, p, q, m, eta):
    z1 = y - m
    z2 = np.sqrt(z1 * z1 + eta * eta)
    return a + p * z1 + q * z2


def w_der(y, b, rho, m, eta):
    """Analytical ``(∂w/∂y, ∂²w/∂y²)`` for SVI raw."""
    z = y - m
    w1 = b * (rho + z / np.sqrt(z * z + eta * eta))
    w2 = b * eta ** 2 / ((z * z + eta * eta) ** 1.5)
    return [w1, w2]


def svi_dupire_D(y, w, wy, wyy):
    """Dupire denominator ``D(y)`` -- positive iff density is positive."""
    eps = 1e-12
    w = np.maximum(w, eps)
    return (
        (1 - (y * wy) / (2 * w)) ** 2
        - (wy ** 2 / 4) * (1 / w + 1 / 4)
        + 0.5 * wyy
    )


# ---------------------------------------------------------------------------
# Inner linear fit: (a, p, q) for fixed (m, eta)
# ---------------------------------------------------------------------------
def _proj_soc_1d(p: float, q: float):
    """Project ``(p, q)`` onto the cone ``q >= |p|, q >= 0`` (2D SOC).

    Enforces ``b = q >= 0`` and ``|rho| = |p/q| <= 1``.
    """
    s = abs(p)
    if q >= s and q >= 0:
        return p, q
    if q <= -s:
        return 0.0, 0.0
    qp = 0.5 * (q + s)
    pp = np.sign(p) * qp
    return pp, qp


def _inner_svi_linear_fit(y, w_mkt, wt, m, eta):
    """Weighted LS for ``(a, p, q)``; then project ``(p, q)`` onto the SOC
    and refit ``a`` optimally (closed form).
    """
    z1 = y - m
    z2 = np.sqrt(z1 * z1 + eta * eta)

    W = np.sqrt(np.maximum(wt, 1e-12))
    X = np.column_stack([np.ones_like(y), z1, z2])
    Xw = X * W[:, None]
    yw = w_mkt * W

    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    a, p, q = float(beta[0]), float(beta[1]), float(beta[2])

    p, q = _proj_soc_1d(p, q)

    resid_no_a = (p * z1 + q * z2 - w_mkt)
    a = -np.sum(wt * resid_no_a) / np.sum(wt)
    a = max(a, 1e-12)

    w_fit = np.maximum(a + p * z1 + q * z2, 1e-12)
    sse = np.sum(wt * (w_fit - w_mkt) ** 2)
    return a, p, q, sse


# ---------------------------------------------------------------------------
# Arbitrage penalties
# ---------------------------------------------------------------------------
def _calc_butterfly_penalty(a, b, rho, m, eta, y_grid):
    """Squared-violation penalty on negative Gatheral density."""
    disk = np.sqrt((y_grid - m) ** 2 + eta ** 2)
    w = a + b * (rho * (y_grid - m) + disk)

    dw_dy = b * (rho + (y_grid - m) / disk)
    d2w_dy2 = b * (eta ** 2 / disk ** 3)

    term1 = (1 - (y_grid * dw_dy) / (2 * w)) ** 2
    term2 = (dw_dy ** 2 / 4) * (1 / w + 0.25)
    term3 = d2w_dy2 / 2

    g_y = term1 - term2 + term3
    violation = np.minimum(g_y, 0)
    return np.sum(violation ** 2)


def crossedness_apq(prev_params, curr_params, *, kmax: float = 3.0, n_grid: int = 2001) -> float:
    """Approximate calendar 'crossedness' between two SVI slices.

    Finds sign-change points of ``w_prev - w_curr`` (numerically with
    ``brentq``), then evaluates the difference at the bracketing
    ``k-tildes`` and returns the max positive lift (paper-style).
    """
    a1, p1, q1, m1, e1 = (
        prev_params["a"], prev_params["p"], prev_params["q"], prev_params["m"], prev_params["eta"],
    )
    a2, p2, q2, m2, e2 = (
        curr_params["a"], curr_params["p"], curr_params["q"], curr_params["m"], curr_params["eta"],
    )

    def diff(k):
        return svi_w_apq(k, a1, p1, q1, m1, e1) - svi_w_apq(k, a2, p2, q2, m2, e2)

    xs = np.linspace(-kmax, kmax, int(n_grid))
    fs = np.array([diff(x) for x in xs], dtype=float)
    good = np.isfinite(fs)
    xs = xs[good]
    fs = fs[good]
    if len(xs) < 10:
        return 0.0

    roots = []
    for i in range(len(xs) - 1):
        f0, f1 = fs[i], fs[i + 1]
        if f0 == 0.0:
            roots.append(xs[i])
            continue
        if f0 * f1 < 0:
            try:
                roots.append(float(brentq(diff, xs[i], xs[i + 1], maxiter=100)))
            except Exception:
                pass

    if not roots:
        return 0.0
    roots = sorted(roots)
    merged = [roots[0]]
    for r in roots[1:]:
        if abs(r - merged[-1]) > 1e-4:
            merged.append(r)
    roots = np.array(merged, dtype=float)

    ktilde = [roots[0] - 1.0]
    for i in range(1, len(roots)):
        ktilde.append(0.5 * (roots[i - 1] + roots[i]))
    ktilde.append(roots[-1] + 1.0)
    ktilde = np.array(ktilde, dtype=float)

    w1 = svi_w_apq(ktilde, a1, p1, q1, m1, e1)
    w2 = svi_w_apq(ktilde, a2, p2, q2, m2, e2)
    c = np.maximum(0.0, w1 - w2)
    return float(np.max(c)) if len(c) else 0.0


# ---------------------------------------------------------------------------
# Per-maturity calibration
# ---------------------------------------------------------------------------
def fit_svi_one_maturity_qe(g: pd.DataFrame, prev: dict | pd.Series | None = None) -> dict:
    """Fit SVI for one maturity using the quasi-explicit reduction.

    ``g`` is the per-maturity slice from ``build_otm_smile`` and must
    contain ``y, w, wt``.
    """
    g = g.copy().sort_values("y")
    y = g["y"].to_numpy(float)
    w_mkt = g["w"].to_numpy(float)
    wt = g["wt"].to_numpy(float) if "wt" in g.columns else np.ones_like(y)

    if prev is not None:
        m0, eta0 = float(prev["m"]), float(prev["eta"])
    else:
        m0, eta0 = float(np.median(y)), 0.20
    bnds = [(-1.5, 1.5), (0.05, 1.5)]

    LAMBDA_SLOPE = 1.0
    LAMBDA_BFLY = 30.0
    LAMBDA_CAL = 10.0
    y_penalty_grid = np.linspace(-0.1, 0.1, 500)

    def obj(theta):
        m, eta = float(theta[0]), float(theta[1])
        if not np.isfinite(m) or not np.isfinite(eta) or eta <= 0:
            return 1e50

        a, p, q, sse = _inner_svi_linear_fit(y, w_mkt, wt, m, eta)

        b_param = q
        rho_param = p / q if q > 1e-14 else 0.0

        penalty_slope = 0.0
        if q + p > 1.9:
            penalty_slope += (q + p - 1.9) ** 2
        if q - p > 1.9:
            penalty_slope += (q - p - 1.9) ** 2

        penalty_bfly = _calc_butterfly_penalty(a, b_param, rho_param, m, eta, y_penalty_grid)

        penalty_cross = 0.0
        if prev is not None:
            prev_params = {
                "a": float(prev["a"]),
                "p": float(prev.get("p", prev["b"] * prev["rho"]))
                if hasattr(prev, "get")
                else float(prev["p"]),
                "q": float(prev.get("q", prev["b"])) if hasattr(prev, "get") else float(prev["q"]),
                "m": float(prev["m"]),
                "eta": float(prev["eta"]),
            }
            curr_params = {"a": a, "p": p, "q": q, "m": m, "eta": eta}
            cr = crossedness_apq(prev_params, curr_params, kmax=3.0, n_grid=2001)
            penalty_cross = cr * cr

        return sse + LAMBDA_SLOPE * penalty_slope + LAMBDA_BFLY * penalty_bfly + LAMBDA_CAL * penalty_cross

    res = minimize(
        obj,
        x0=np.array([m0, eta0], float),
        method="L-BFGS-B",
        bounds=bnds,
        options={"maxiter": 1000},
    )

    m_hat, eta_hat = float(res.x[0]), float(res.x[1])
    a, p, q, sse = _inner_svi_linear_fit(y, w_mkt, wt, m_hat, eta_hat)

    b = float(q)
    rho = float(p / q) if q > 1e-14 else 0.0
    rho = float(np.clip(rho, -0.999, 0.999))
    return {"a": a, "b": b, "rho": rho, "m": m_hat, "eta": eta_hat, "sse_w": float(sse), "opt": res}


def calibrate_svi_surface(df_otm: pd.DataFrame, min_pts: int = 15) -> pd.DataFrame:
    """Fit SVI per maturity in increasing-``T`` order, threading the previous
    slice into the calendar penalty.
    """
    out = []
    for T, g in df_otm.groupby("T"):
        g = g.sort_values("y")
        if len(g) < min_pts:
            continue

        try:
            prev = out[-1] if out else None
            result = fit_svi_one_maturity_qe(g, prev=prev)
            if result is None:
                print(f"[SKIP] T={T:.6f} fit returned None")
                continue
        except Exception as e:
            print(f"[SKIP] T={T:.6f} failed: {e}")
            continue

        out.append(
            {
                "T": float(T),
                "a": result["a"],
                "b": result["b"],
                "rho": result["rho"],
                "m": result["m"],
                "eta": result["eta"],
                "cost": result["sse_w"],
                "n": len(g),
            }
        )

    return pd.DataFrame(out).sort_values("T").reset_index(drop=True)
