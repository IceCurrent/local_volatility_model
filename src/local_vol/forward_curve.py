"""Forward / discount inference from put-call parity.

Given mid prices ``C`` and ``P`` per strike, put-call parity reads

    C - P = D(T) * (F(T) - K)

so ``y = C - P`` is linear in ``K`` with slope ``-D`` and intercept ``D * F``.
Two estimators are implemented:

- ``_fit_forward_pv_from_parity_paper`` -- minimises
  ``sum w * (pv * (f - K) - (C - P))^2`` on a few near-ATM strikes (the
  approach used in Carr & Madan-style discount/forward extraction).
- ``infer_forward_discount_from_parity_best`` -- driver that loops over
  maturities and emits a tidy ``DataFrame`` of ``(T, D, F, r_eff, q_eff,
  carry_eff)`` plus quality diagnostics.

``forward_consistency_report`` is a quick diagnostic that compares the
parity-implied forward against the model forward ``S * exp((r-q) * T)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Diagnostic: forward consistency
# ---------------------------------------------------------------------------
def forward_consistency_report(
    df: pd.DataFrame,
    *,
    T_col: str = "T",
    K_col: str = "K",
    S_col: str = "S",
    C_mid_col: str = "C_MID",
    P_mid_col: str = "P_MID",
    C_bid_col: str = "C_BID",
    C_ask_col: str = "C_ASK",
    P_bid_col: str = "P_BID",
    P_ask_col: str = "P_ASK",
    r_col: str = "r_eff",
    q_col: str | None = None,
    mny_band: float = 0.01,
    min_pts_per_T: int = 8,
    trim_frac: float = 0.10,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compare market-implied forward to model forward per maturity.

    See module docstring for the put-call parity identity used.
    """
    d = df.copy()

    for col in [T_col, K_col, S_col, "C_MID", "P_MID"]:
        if col not in d.columns:
            raise ValueError(f"Missing required column: {col}")

    if r_col not in d.columns:
        d[r_col] = 0.0

    d["k_log"] = np.log(d[K_col] / d[S_col])
    d["cp_mid"] = d[C_mid_col] - d[P_mid_col]
    d["disc_inv"] = np.exp(d[r_col] * d[T_col])
    d["F_hat"] = d[K_col] + d["disc_inv"] * d["cp_mid"]

    if all(c in d.columns for c in [C_bid_col, C_ask_col, P_bid_col, P_ask_col]):
        crossed = (d[C_bid_col] > d[C_ask_col]) | (d[P_bid_col] > d[P_ask_col])
        d = d.loc[~crossed].copy()

    d_atm = d.loc[np.abs(d["k_log"]) <= mny_band].copy()
    if d_atm.empty:
        raise ValueError(
            f"No rows in ATM band. Try increasing mny_band (currently {mny_band})."
        )

    rows = []
    for T, g in d_atm.groupby(T_col, sort=True):
        if len(g) < min_pts_per_T:
            continue

        F = g["F_hat"].to_numpy()
        lo = np.quantile(F, trim_frac)
        hi = np.quantile(F, 1 - trim_frac)
        gg = g.loc[(g["F_hat"] >= lo) & (g["F_hat"] <= hi)].copy()

        S0 = float(np.median(gg[S_col].to_numpy()))
        r_used = float(np.median(gg[r_col].to_numpy()))

        F_hat_med = float(np.median(gg["F_hat"].to_numpy()))
        F_hat_mean = float(np.mean(gg["F_hat"].to_numpy()))
        F_hat_std = float(np.std(gg["F_hat"].to_numpy(), ddof=1)) if len(gg) > 1 else 0.0

        if q_col is not None and q_col in gg.columns:
            q_used = float(np.median(gg[q_col].to_numpy()))
            F_model = S0 * np.exp((r_used - q_used) * T)
            carry_used = r_used - q_used
        else:
            carry_used = np.log(max(F_hat_med, 1e-12) / max(S0, 1e-12)) / max(T, 1e-12)
            F_model = S0 * np.exp(carry_used * T)

        abs_err = F_hat_med - F_model
        rel_err_bp = 1e4 * abs_err / max(S0, 1e-12)

        rows.append(
            dict(
                T=float(T),
                n_raw=int(len(g)),
                n_used=int(len(gg)),
                S0=S0,
                r_eff=r_used,
                F_hat_med=F_hat_med,
                F_hat_mean=F_hat_mean,
                F_hat_std=F_hat_std,
                F_model=F_model,
                F_abs_err=abs_err,
                F_rel_err_bps=rel_err_bp,
                implied_carry_from_Fhat=carry_used,
            )
        )

    out = pd.DataFrame(rows).sort_values("T").reset_index(drop=True)

    if verbose:
        if out.empty:
            print(
                "No maturities passed min_pts_per_T filter. Lower min_pts_per_T or widen mny_band."
            )
        else:
            med_disp = np.median(out["F_hat_std"].to_numpy())
            worst_bp = np.max(np.abs(out["F_rel_err_bps"].to_numpy()))
            print(
                f"[Forward consistency] maturities={len(out)} | "
                f"median(F_hat_std)={med_disp:.6g} | worst |err|={worst_bp:.2f} bps of spot"
            )
            print(
                out[
                    [
                        "T",
                        "n_used",
                        "S0",
                        "r_eff",
                        "F_hat_med",
                        "F_hat_std",
                        "F_model",
                        "F_abs_err",
                        "F_rel_err_bps",
                    ]
                ]
                .head(12)
                .to_string(index=False)
            )

    return out


# ---------------------------------------------------------------------------
# Parity fit: (f, pv) per maturity
# ---------------------------------------------------------------------------
def _fit_forward_pv_from_parity_paper(
    K,
    imid,
    wt=None,
    n_atm: int = 15,
    pv_bounds=(0.5, 2.0),
    f_bounds=None,
):
    """Fit ``(f, pv)`` to ``imid ≈ pv * (f - K)`` on the ``n_atm`` strikes
    with the smallest ``|imid|`` (i.e. closest to the at-the-money point).
    """
    K = np.asarray(K, float)
    imid = np.asarray(imid, float)
    wt = np.ones_like(imid) if wt is None else np.asarray(wt, float)

    idx = np.argsort(np.abs(imid))[: min(n_atm, len(imid))]
    K0 = K[idx]
    im0 = imid[idx]
    w0 = wt[idx]

    pv0 = 1.0
    f0 = float(np.mean(im0 + K0))

    if f_bounds is None:
        f_bounds = (float(np.min(K0)), float(np.max(K0)))

    def obj(x):
        f, pv = float(x[0]), float(x[1])
        err = pv * (f - K0) - im0
        return float(np.sum(w0 * err * err))

    res = minimize(
        obj,
        x0=np.array([f0, pv0]),
        method="L-BFGS-B",
        bounds=[f_bounds, pv_bounds],
    )

    return float(res.x[0]), float(res.x[1]), float(res.fun), idx


def infer_forward_discount_from_parity_best(
    df: pd.DataFrame,
    sofr_rate: float | None = None,
    use_sofr_discount: bool = False,
    *,
    T_col: str = "T",
    K_col: str = "K",
    S_col: str = "S",
    Cmid_col: str = "C_MID",
    Pmid_col: str = "P_MID",
    Cbid_col: str = "C_BID",
    Cask_col: str = "C_ASK",
    Pbid_col: str = "P_BID",
    Pask_col: str = "P_ASK",
    mny_max: float = 0.08,
    min_pts: int = 10,
    spread_cap_frac: float = 0.20,
    w_floor: float = 1e-10,
    trim_frac: float = 0.05,
) -> pd.DataFrame:
    """Estimate per-maturity ``D, F`` (and derived ``r_eff, q_eff,
    carry_eff``) by weighted-LS fits to put-call parity on a near-ATM band.
    """
    rows = []
    d = df.copy()

    req = [T_col, K_col, S_col, Cmid_col, Pmid_col]
    missing = [c for c in req if c not in d.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    for T, g in d.groupby(T_col):
        T = float(T)
        if not np.isfinite(T) or T <= 0:
            continue

        g = g.dropna(subset=[K_col, S_col, Cmid_col, Pmid_col]).copy()
        if len(g) < min_pts:
            continue

        g = g[(g[Cmid_col] > 0) & (g[Pmid_col] > 0)].copy()
        if len(g) < min_pts:
            continue

        S_ref = float(np.nanmedian(g[S_col].to_numpy()))
        if not np.isfinite(S_ref) or S_ref <= 0:
            continue

        K_arr = g[K_col].to_numpy(float)
        mny = np.abs(np.log(np.maximum(K_arr, 1e-16) / S_ref))
        g = g.loc[mny <= mny_max].copy()
        if len(g) < min_pts:
            continue

        have_spreads = all(c in g.columns for c in [Cbid_col, Cask_col, Pbid_col, Pask_col])
        imid = (g[Cmid_col] - g[Pmid_col]).to_numpy(float)
        K_arr = g[K_col].to_numpy(float)

        if have_spreads:
            Csprd = (g[Cask_col] - g[Cbid_col]).to_numpy(float)
            Psprd = (g[Pask_col] - g[Pbid_col]).to_numpy(float)
            sprd_y = np.maximum(Csprd + Psprd, 1e-6)
            wt = np.maximum(1.0 / (sprd_y * sprd_y), w_floor)
        else:
            wt = np.ones_like(imid)

        f_bounds = (float(np.min(K_arr)), float(np.max(K_arr)))
        pv_bounds = (np.exp(-0.20 * T), 1.05)
        f_hat, pv_hat, sse, idx_atm = _fit_forward_pv_from_parity_paper(
            K_arr, imid, wt=wt, n_atm=15, pv_bounds=pv_bounds, f_bounds=f_bounds
        )

        D = pv_hat
        F = f_hat
        A = D * F

        if not (np.isfinite(D) and D > 0 and np.isfinite(F) and F > 0 and np.isfinite(A) and A > 0):
            continue

        r_eff = -np.log(D) / T
        q_eff = -np.log(A / S_ref) / T
        carry_eff = r_eff - q_eff

        rows.append(
            {
                "T": float(T),
                "S_ref": float(S_ref),
                "D": float(D),
                "A": float(A),
                "F": float(F),
                "r_eff": float(r_eff),
                "q_eff": float(q_eff),
                "carry_eff": float(carry_eff),
                "rmse_w": float(np.sqrt(sse / max(np.sum(wt[idx_atm]), 1e-16))),
                "n": int(len(g)),
                "n_used": int(len(idx_atm)),
            }
        )

    return pd.DataFrame(rows).sort_values("T").reset_index(drop=True)
