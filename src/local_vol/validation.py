"""Validation suite: the PDE pricer should recover Black-Scholes when
``sigma_loc`` is constant. We also benchmark the greeks (delta, gamma,
vega, theta) and a put-call parity check on delta.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .black_scholes import bs_price_fwd, bs_price_greeks_flat
from .greeks import pde_greeks_fd_constant_vol
from .pricing import make_constant_interp, price_localvol_pde


def test_pde_recovers_bs_constant_sigma(
    S0: float = 100.0,
    T: float = 0.5,
    sigma0: float = 0.20,
    r: float = 0.02,
    q: float = 0.01,
    nx: int = 801,
    nt: int = 4000,
    x_width: float = 8.0,
) -> pd.DataFrame:
    """Drive the LV PDE with a flat surface and compare to BS at multiple
    moneynesses.
    """
    carry = r - q
    const_interp = make_constant_interp(sigma0)
    Ks = S0 * np.array([0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3], float)
    F = S0 * np.exp(carry * T)
    D = np.exp(-r * T)

    rows = []
    for K in Ks:
        pde_c = price_localvol_pde(
            S0=S0, K=float(K), T=float(T), interp_ty=const_interp, y_grid=None,
            for_call=True, r=float(r), carry=float(carry), F_t_func=None,
            nx=int(nx), nt=int(nt), x_width=float(x_width),
        )
        bs_c = float(bs_price_fwd(F, K, T, sigma0, D=D, is_call=True))

        pde_p = price_localvol_pde(
            S0=S0, K=float(K), T=float(T), interp_ty=const_interp, y_grid=None,
            for_call=False, r=float(r), carry=float(carry), F_t_func=None,
            nx=int(nx), nt=int(nt), x_width=float(x_width),
        )
        bs_p = float(bs_price_fwd(F, K, T, sigma0, D=D, is_call=False))

        rows.append({
            "K": float(K),
            "call_pde": float(pde_c), "call_bs": float(bs_c), "call_err": float(pde_c - bs_c),
            "put_pde": float(pde_p), "put_bs": float(bs_p), "put_err": float(pde_p - bs_p),
        })

    out = pd.DataFrame(rows)
    call_mae = float(np.mean(np.abs(out["call_err"])))
    put_mae = float(np.mean(np.abs(out["put_err"])))
    call_max = float(np.max(np.abs(out["call_err"])))
    put_max = float(np.max(np.abs(out["put_err"])))

    print("=== PDE vs BS (constant sigma) ===")
    print(f"S0={S0}, T={T}, sigma0={sigma0}, r={r}, q={q}, carry={carry}")
    print(f"nx={nx}, nt={nt}, x_width={x_width}")
    print(f"Call MAE={call_mae:.6g}, Call max|err|={call_max:.6g}")
    print(f"Put  MAE={put_mae:.6g},  Put  max|err|={put_max:.6g}")
    print(out)
    return out


def validate_pde_greeks_vs_bs(
    *,
    S0: float = 100.0,
    r: float = 0.02,
    q: float = 0.01,
    sigma0: float = 0.20,
    T: float = 0.50,
    Ks=(70, 80, 90, 100, 110, 120, 130),
    nx: int = 801,
    nt: int = 4000,
    x_width: float = 8.0,
    dS_rel: float = 0.005,
    dT: float = 1.0 / 252.0,
    dvol: float = 1e-3,
    verbose: bool = True,
):
    """Per-strike PDE greeks vs analytic BS greeks, plus a delta parity check."""
    rows = []
    for K in Ks:
        for is_call in (True, False):
            pde = pde_greeks_fd_constant_vol(
                S0=S0, K=K, T=T, r=r, q=q, sigma0=sigma0, is_call=is_call,
                nx=nx, nt=nt, x_width=x_width, dS_rel=dS_rel, dT=dT, dvol=dvol,
            )
            bs = bs_price_greeks_flat(S0, K, T, r, q, sigma0, is_call=is_call)
            rows.append({
                "K": float(K), "type": "C" if is_call else "P",
                "price_pde": pde["price"], "price_bs": bs["price"], "price_err": pde["price"] - bs["price"],
                "delta_pde": pde["delta"], "delta_bs": bs["delta"], "delta_err": pde["delta"] - bs["delta"],
                "gamma_pde": pde["gamma"], "gamma_bs": bs["gamma"], "gamma_err": pde["gamma"] - bs["gamma"],
                "vega_pde":  pde["vega"],  "vega_bs":  bs["vega"],  "vega_err":  pde["vega"]  - bs["vega"],
                "theta_pde": pde["theta"], "theta_bs": bs["theta"], "theta_err": pde["theta"] - bs["theta"],
            })

    df = pd.DataFrame(rows).sort_values(["type", "K"]).reset_index(drop=True)

    def mae_max(col):
        x = df[col].to_numpy(float)
        return float(np.nanmean(np.abs(x))), float(np.nanmax(np.abs(x)))

    summary = {
        "inputs": {
            "S0": float(S0), "T": float(T), "r": float(r), "q": float(q), "sigma0": float(sigma0),
            "nx": int(nx), "nt": int(nt), "x_width": float(x_width),
            "dS_rel": float(dS_rel), "dT": float(dT), "dvol": float(dvol),
        },
        "price_err": dict(zip(("mae", "max_abs"), mae_max("price_err"))),
        "delta_err": dict(zip(("mae", "max_abs"), mae_max("delta_err"))),
        "gamma_err": dict(zip(("mae", "max_abs"), mae_max("gamma_err"))),
        "vega_err":  dict(zip(("mae", "max_abs"), mae_max("vega_err"))),
        "theta_err": dict(zip(("mae", "max_abs"), mae_max("theta_err"))),
    }

    C = df[df["type"] == "C"].set_index("K")
    P = df[df["type"] == "P"].set_index("K")
    target = float(np.exp(-q * T))
    parity_df = pd.DataFrame({
        "K": C.index.astype(float),
        "delta_C_minus_P": (C["delta_pde"] - P["delta_pde"]).to_numpy(float),
        "delta_parity_err": (C["delta_pde"] - P["delta_pde"]).to_numpy(float) - target,
        "gamma_C_minus_P": (C["gamma_pde"] - P["gamma_pde"]).to_numpy(float),
        "vega_C_minus_P":  (C["vega_pde"]  - P["vega_pde"]).to_numpy(float),
    }).reset_index(drop=True)

    summary["parity"] = {
        "target_delta_C_minus_P": target,
        "delta_parity_mae": float(np.nanmean(np.abs(parity_df["delta_parity_err"]))),
        "delta_parity_max_abs": float(np.nanmax(np.abs(parity_df["delta_parity_err"]))),
        "gamma_diff_max_abs": float(np.nanmax(np.abs(parity_df["gamma_C_minus_P"]))),
        "vega_diff_max_abs":  float(np.nanmax(np.abs(parity_df["vega_C_minus_P"]))),
    }

    if verbose:
        print("=== PDE Greeks vs Black-Scholes (constant vol unit test) ===")
        print(summary["inputs"])
        for k in ["price_err", "delta_err", "gamma_err", "vega_err", "theta_err"]:
            print(f"{k}: MAE={summary[k]['mae']:.6g}, max|err|={summary[k]['max_abs']:.6g}")
        print("--- Parity ---")
        print(summary["parity"])
        print(df[["K", "type", "price_err", "delta_err", "gamma_err", "vega_err", "theta_err"]])
        print(parity_df)

    return df, summary, parity_df
