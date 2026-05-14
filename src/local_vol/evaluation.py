"""Pricing-error diagnostics and stability checks against the LV surface."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .black_scholes import bs_price_fwd
from .greeks import lv_pde_greeks_one
from .plotting import plot_local_vol_slice
from .pricing import price_localvol_mc, price_localvol_pde


# ---------------------------------------------------------------------------
# Step 1: surface sanity
# ---------------------------------------------------------------------------
def step1_surface_sanity(
    final: pd.DataFrame,
    df_otm: pd.DataFrame,
    *,
    y_slices=None,
    T_slices=None,
):
    """Sanity gates on the LV surface: NaN counts, calendar floor at ATM."""
    out = {}
    f = final.copy()

    out["n_rows_final"] = int(len(f))
    out["frac_nan_sigma_loc"] = (
        float(np.mean(~np.isfinite(f["sigma_loc"].to_numpy())))
        if "sigma_loc" in f.columns
        else np.nan
    )

    if "dwdT" in f.columns and "y" in f.columns:
        atm = f[np.abs(f["y"]) < 0.05]
        out["frac_dwdT_le_0_ATM"] = (
            float(np.mean((atm["dwdT"].to_numpy() <= 0) | (~np.isfinite(atm["dwdT"].to_numpy()))))
            if len(atm) > 0
            else np.nan
        )
    else:
        out["frac_dwdT_le_0_ATM"] = np.nan

    print("\n[Step 1] Surface sanity summary:")
    for k, v in out.items():
        print(f"  - {k}: {v}")

    if y_slices is None:
        y_slices = [-0.2, -0.1, 0.0, 0.1, 0.2]
    if T_slices is None:
        Ts = np.sort(f["T"].unique())
        if len(Ts) >= 3:
            T_slices = [float(Ts[0]), float(Ts[len(Ts) // 2]), float(Ts[-1])]
        else:
            T_slices = list(map(float, Ts))

    try:
        for T0 in T_slices:
            plot_local_vol_slice(f, df_otm, T_pick=T0)
    except Exception as e:
        print(f"[Step 1] Plot slice failed: {e}")

    return out


# ---------------------------------------------------------------------------
# Pricing-error tables
# ---------------------------------------------------------------------------
def evaluate_put_error_across_maturities(
    df: pd.DataFrame,
    fc: pd.DataFrame,
    interp_ty,
    y_grid,
    *,
    for_call: bool = False,
    S0: float | None = None,
    mkt_col: str = "P_MID",
    T_col: str = "T",
    K_col: str = "K",
    k_col: str = "k",
    k_band: float = 0.25,
    max_strikes_per_T: int = 15,
    seed: int = 123,
    n_paths: int = 120_000,
    n_steps: int = 900,
    antithetic: bool = True,
):
    """LV-MC pricing error vs market mid by maturity."""
    d = df.copy()
    if S0 is None:
        S0 = float(d["S"].median())
    if for_call:
        mkt_col = "C_MID"
    if k_col in d.columns:
        d = d[d[k_col].between(-k_band, k_band)].copy()

    d = d.dropna(subset=[T_col, K_col, mkt_col]).copy()
    d[mkt_col] = pd.to_numeric(d[mkt_col], errors="coerce")
    d = d.dropna(subset=[mkt_col]).copy()
    d["T_bucket"] = d[T_col].round(8)

    rng = np.random.default_rng(seed)
    rows = []

    fc_sorted = fc.sort_values("T").reset_index(drop=True)

    def _get_fc_row(T):
        j = (fc_sorted["T"] - T).abs().idxmin()
        return fc_sorted.loc[j]

    for T_b, g in d.groupby("T_bucket", sort=True):
        T = float(T_b)
        if T <= 10 / 365:
            continue

        g = g.copy()
        g["atm_dist"] = (g[K_col] - S0).abs()
        g = g.sort_values("atm_dist")
        if len(g) > max_strikes_per_T:
            idx = np.unique(np.linspace(0, len(g) - 1, max_strikes_per_T).round().astype(int))
            g = g.iloc[idx]

        frow = _get_fc_row(T)
        r_eff = float(frow["r_eff"])
        carry_eff = float(frow["carry_eff"])

        for _, r in g.iterrows():
            K = float(r[K_col])
            P_mkt = float(r[mkt_col])
            P_model, se = price_localvol_mc(
                S0, K, T, interp_ty, y_grid,
                for_call=for_call, r=r_eff, carry=carry_eff,
                n_paths=n_paths, n_steps=n_steps,
                seed=int(rng.integers(0, 2 ** 31 - 1)),
                antithetic=antithetic,
            )
            rows.append({
                "T": T, "K": K, "P_mkt": P_mkt, "P_model": float(P_model),
                "err": float(P_model - P_mkt),
                "abs_err": float(abs(P_model - P_mkt)),
                "sq_err": float((P_model - P_mkt) ** 2),
                "stderr": float(se), "r_eff": r_eff, "carry_eff": carry_eff,
            })

    detailed = pd.DataFrame(rows)
    if detailed.empty:
        raise RuntimeError("No rows priced. Check filters (k_band, min T) and that df has P_MID.")

    summary = (
        detailed.groupby("T", sort=True)
        .agg(
            n=("err", "size"),
            mean_err=("err", "mean"),
            mae=("abs_err", "mean"),
            rmse=("sq_err", lambda x: float(np.sqrt(np.mean(x)))),
            mean_stderr=("stderr", "mean"),
            mkt_mean=("P_mkt", "mean"),
            model_mean=("P_model", "mean"),
        )
        .reset_index()
        .sort_values("T")
    )

    overall = {
        "n_total": int(len(detailed)),
        "mean_err": float(detailed["err"].mean()),
        "mae": float(detailed["abs_err"].mean()),
        "rmse": float(np.sqrt(detailed["sq_err"].mean())),
        "mean_stderr": float(detailed["stderr"].mean()),
    }
    return summary, overall, detailed


def evaluate_pde_error_across_maturities(
    df: pd.DataFrame,
    interp_ty,
    y_grid,
    T_grid,
    *,
    for_call: bool = False,
    S0: float | None = None,
    mkt_put_col: str = "P_MID",
    mkt_call_col: str = "C_MID",
    T_col: str = "T",
    K_col: str = "K",
    k_col: str = "k",
    k_band: float = 0.02,
    max_strikes_per_T: int = 15,
    seed: int = 123,
    nx: int = 401,
    nt: int = 800,
    compute_delta: bool = False,
    bump_rel: float = 1e-4,
    r_col: str = "r_eff",
    F_t_func=None,
    carry_col: str = "carry_eff",
    mny_mode: str = "k",
    mny_bins=None,
    mny_labels=None,
):
    """LV-PDE pricing error vs market mid, partitioned by maturity and
    moneyness bin. Returns ``(overall, by_T, by_mny, by_T_mny, detailed)``.
    """
    d = df.copy()

    mkt_col = mkt_call_col if for_call else mkt_put_col
    if mkt_col not in d.columns:
        raise KeyError(f"df missing market column '{mkt_col}'")

    if S0 is None:
        if "S" in d.columns:
            S0 = float(d["S"].median())
        else:
            raise KeyError("S0 not provided and df has no 'S' column")

    need = [T_col, K_col, mkt_col, r_col, carry_col]
    d = d.dropna(subset=[c for c in need if c in d.columns]).copy()
    for c in need:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=need).copy()

    bid_col = "C_BID" if for_call else "P_BID"
    ask_col = "C_ASK" if for_call else "P_ASK"
    has_ba = (bid_col in d.columns) and (ask_col in d.columns)

    d["T_bucket"] = d[T_col].round(8)
    if F_t_func is not None:
        d["F_T"] = d[T_col].apply(lambda t: float(F_t_func(float(t))))
    else:
        d["F_T"] = S0 * np.exp(d[carry_col].to_numpy(float) * d[T_col].to_numpy(float))

    if mny_mode == "k":
        if k_col in d.columns and np.isfinite(d[k_col]).any():
            d["mny"] = pd.to_numeric(d[k_col], errors="coerce")
        else:
            d["mny"] = np.log(d[K_col].to_numpy(float) / d["F_T"].to_numpy(float))
    elif mny_mode == "mny":
        d["mny"] = d[K_col].to_numpy(float) / d["F_T"].to_numpy(float)
    else:
        raise ValueError("mny_mode must be 'k' or 'mny'.")

    d = d[np.isfinite(d["mny"])].copy()
    d = d[d["mny"].between(-k_band, k_band)].copy()

    if mny_bins is None:
        mny_bins = np.unique(np.array([-k_band, -0.5 * k_band, 0.0, 0.5 * k_band, k_band]))
    if mny_labels is None:
        mny_labels = [f"[{mny_bins[i]:.3f},{mny_bins[i+1]:.3f})" for i in range(len(mny_bins) - 1)]
    d["mny_bin"] = pd.cut(d["mny"], bins=mny_bins, labels=mny_labels, include_lowest=True, right=False)

    rng = np.random.default_rng(seed)
    rows = []

    for T_b, g in d.groupby("T_bucket", sort=True):
        T = float(T_b)
        x_width = 1.05
        if T <= 10 / 365:
            continue
        nx_use = 801 if T < 0.5 else 501

        g = g.copy()
        F_T = float(np.median(g["F_T"]))
        g["atm_dist"] = np.abs(np.log(g[K_col] / F_T))
        g = g.sort_values("atm_dist")
        if len(g) > max_strikes_per_T:
            idx = np.unique(np.linspace(0, len(g) - 1, max_strikes_per_T).round().astype(int))
            g = g.iloc[idx]

        for _, rr in g.iterrows():
            K = float(rr[K_col])
            P_mkt = float(rr[mkt_col])
            r_eff = float(rr[r_col])
            carry_eff = float(rr[carry_col])

            if compute_delta:
                P_model, delta = price_localvol_pde(
                    S0=S0, K=K, T=T, interp_ty=interp_ty, y_grid=y_grid, T_grid=T_grid,
                    for_call=for_call, r=r_eff, carry=carry_eff,
                    nx=nx_use, nt=nt, x_width=x_width, F_t_func=F_t_func, bump_rel=bump_rel,
                )
            else:
                P_model = price_localvol_pde(
                    S0=S0, K=K, T=T, interp_ty=interp_ty, y_grid=y_grid, T_grid=T_grid,
                    for_call=for_call, r=r_eff, carry=carry_eff,
                    nx=nx_use, nt=nt, x_width=x_width, F_t_func=F_t_func,
                )
                delta = np.nan

            iv_mkt = np.sqrt(float(rr["w_svi"]) / T)
            P_BS = bs_price_fwd(F_T, K, T, iv_mkt, rr["D"], is_call=for_call)
            err = float(P_model - P_BS)
            err_BS = float(P_BS - P_mkt)
            pmkt_floor = max(abs(P_BS), 1e-4)
            err_rel = abs(err) * 100.0 / pmkt_floor
            err_rel_BS = abs(err_BS) * 100.0 / pmkt_floor

            sprd = in_ba = bid_diff = ask_diff = np.nan
            if has_ba:
                bid = rr.get(bid_col, np.nan)
                ask = rr.get(ask_col, np.nan)
                if np.isfinite(bid) and np.isfinite(ask):
                    sprd = float(ask - bid)
                    in_ba = (P_model >= float(bid)) and (P_model <= float(ask))
                    bid_diff = float(P_model - float(bid))
                    ask_diff = float(float(ask) - P_model)

            rows.append({
                "T": T, "K": K, "F_T": float(rr["F_T"]),
                "mny": float(rr["mny"]), "mny_bin": rr["mny_bin"],
                "P_mkt": P_mkt, "P_model": float(P_model),
                "err": err, "err_BS": err_BS, "err_rel_BS": err_rel_BS, "err_rel": err_rel,
                "abs_err": abs(err), "sq_err": err * err,
                "delta": float(delta) if compute_delta else np.nan,
                "r_eff": r_eff, "carry_eff": carry_eff,
                "in_bid_ask": in_ba, "sprd": sprd, "bid_diff": bid_diff, "ask_diff": ask_diff,
            })

    detailed = pd.DataFrame(rows)
    if detailed.empty:
        raise RuntimeError("No rows priced. Check filters (k_band, min T) and df columns.")

    inc = float(detailed["in_bid_ask"].mean()) if detailed["in_bid_ask"].notna().any() else np.nan

    summary_by_T = (
        detailed.groupby("T", sort=True)
        .agg(
            n=("err", "size"),
            mean_err=("err", "median"),
            mae=("abs_err", "median"),
            mae_rel=("err_rel", "median"),
            mae_rel_bs=("err_rel_BS", "median"),
            rmse=("sq_err", lambda x: float(np.sqrt(np.mean(x)))),
            max_abs=("abs_err", "max"),
            mkt_mean=("P_mkt", "median"),
            model_mean=("P_model", "median"),
            in_bid_ask=("in_bid_ask", "mean"),
            sprd=("sprd", "median"),
            bid_diff=("bid_diff", "median"),
            ask_diff=("ask_diff", "median"),
        )
        .reset_index()
        .sort_values("T")
    )

    summary_by_mny = (
        detailed.groupby("mny_bin", sort=False)
        .agg(
            n=("err", "size"),
            mean_mny=("mny", "mean"),
            mean_err=("err", "mean"),
            mae=("abs_err", "mean"),
            mae_rel=("err_rel", "mean"),
            rmse=("sq_err", lambda x: float(np.sqrt(np.mean(x)))),
            max_abs=("abs_err", "max"),
            in_bid_ask=("in_bid_ask", "mean"),
            sprd=("sprd", "mean"),
        )
        .reset_index()
    )

    summary_by_T_mny = (
        detailed.groupby(["T", "mny_bin"], sort=True)
        .agg(
            n=("err", "size"),
            mae=("abs_err", "mean"),
            mae_rel=("err_rel", "mean"),
            rmse=("sq_err", lambda x: float(np.sqrt(np.mean(x)))),
            in_bid_ask=("in_bid_ask", "mean"),
        )
        .reset_index()
        .sort_values(["T", "mny_bin"])
    )

    overall = {
        "n_total": int(len(detailed)),
        "mean_err": float(detailed["err"].mean()),
        "mae": float(detailed["abs_err"].mean()),
        "mae_rel": float(detailed["err_rel"].mean()),
        "rmse": float(np.sqrt(detailed["sq_err"].mean())),
        "max_abs": float(detailed["abs_err"].max()),
        "in_bid_ask": float(inc) if np.isfinite(inc) else np.nan,
    }
    return overall, summary_by_T, summary_by_mny, summary_by_T_mny, detailed


def step2_pricing_evaluation(
    df: pd.DataFrame,
    interp_ty,
    y_grid,
    T_grid,
    F_t_func,
    *,
    for_call: bool = True,
):
    """Driver: pricing evaluation against the PDE pricer."""
    print("\n[Step 2] Pricing evaluation (PDE)...")
    return evaluate_pde_error_across_maturities(
        df=df, interp_ty=interp_ty, y_grid=y_grid, T_grid=T_grid,
        for_call=for_call, F_t_func=F_t_func,
    )


# ---------------------------------------------------------------------------
# Stability checks (grid / bump / shape) for the greeks
# ---------------------------------------------------------------------------
def greek_shape_sanity(
    *,
    S0: float,
    T: float,
    Ks,
    interp_ty,
    T_grid,
    y_grid,
    r: float,
    q: float,
    F_t_func,
    nx: int = 601,
    nt: int = 2000,
    x_width: float = 8.0,
    dS_rel: float = 2e-3,
    dT: float = 1 / 252,
    dvol: float = 1e-3,
):
    rows = []
    F_T = float(F_t_func(T))
    for K in Ks:
        g = lv_pde_greeks_one(
            S0=S0, K=float(K), T=float(T),
            interp_ty=interp_ty, T_grid=T_grid, y_grid=y_grid,
            r=r, q=q, F_t_func=F_t_func, is_call=True,
            nx=nx, nt=nt, x_width=x_width,
            dS_rel=dS_rel, dT=dT, dvol=dvol,
        )
        g["mny"] = float(np.log(float(K) / F_T))
        rows.append(g)

    df = pd.DataFrame(rows).sort_values("K").reset_index(drop=True)

    flags = {
        "frac_vega_negative": float(np.mean(df["vega"] < -1e-8)),
        "frac_gamma_negative_atm": (
            float(np.mean(df[np.abs(df["mny"]) <= 0.10]["gamma"] < -1e-10))
            if len(df[np.abs(df["mny"]) <= 0.10])
            else np.nan
        ),
        "delta_jump_max": (
            float(np.nanmax(np.abs(np.diff(df["delta"].to_numpy(float)))))
            if len(df) > 2
            else np.nan
        ),
        "gamma_jump_max": (
            float(np.nanmax(np.abs(np.diff(df["gamma"].to_numpy(float)))))
            if len(df) > 2
            else np.nan
        ),
    }
    return df, flags


def check_grid_convergence(
    *,
    S0: float,
    T: float,
    Ks,
    interp_ty,
    T_grid,
    y_grid,
    r: float,
    q: float,
    F_t_func,
    grids=((401, 1200, 5.0), (601, 2000, 5.0), (801, 4000, 5.0)),
    dS_rel: float = 2e-3,
    dT: float = 1 / 252,
    dvol: float = 1e-3,
):
    rows = []
    for (nx, nt, xw) in grids:
        for K in Ks:
            F_T = float(F_t_func(T))
            is_call = bool(K >= F_T)
            g = lv_pde_greeks_one(
                S0=S0, K=float(K), T=float(T),
                interp_ty=interp_ty, T_grid=T_grid, y_grid=y_grid,
                r=r, q=q, F_t_func=F_t_func, is_call=is_call,
                nx=int(nx), nt=int(nt), x_width=float(xw),
                dS_rel=float(dS_rel), dT=float(dT), dvol=float(dvol),
            )
            g.update({"grid_nx": int(nx), "grid_nt": int(nt), "grid_xw": float(xw)})
            rows.append(g)

    df = pd.DataFrame(rows)
    nx_fin, nt_fin, xw_fin = grids[-1]
    df_fin = df[(df["grid_nx"] == nx_fin) & (df["grid_nt"] == nt_fin) & (df["grid_xw"] == xw_fin)].copy()

    keep_cols = ["price", "delta", "gamma", "vega", "theta"]
    df_cmp = df.merge(df_fin[["K", "type"] + keep_cols], on=["K", "type"], suffixes=("", "_fin"))
    for col in keep_cols:
        df_cmp[col + "_diff"] = df_cmp[col] - df_cmp[col + "_fin"]

    summ = []
    for (nx, nt, xw) in grids[:-1]:
        sub = df_cmp[(df_cmp["grid_nx"] == nx) & (df_cmp["grid_nt"] == nt) & (df_cmp["grid_xw"] == xw)]
        s = {"nx": nx, "nt": nt, "x_width": xw, "n": int(len(sub))}
        for col in keep_cols:
            s[col + "_mae_vs_fin"] = float(np.nanmean(np.abs(sub[col + "_diff"])))
            s[col + "_max_vs_fin"] = float(np.nanmax(np.abs(sub[col + "_diff"])))
        summ.append(s)

    return df_cmp, pd.DataFrame(summ)


def check_bump_stability(
    *,
    S0: float,
    T: float,
    Ks,
    interp_ty,
    T_grid,
    y_grid,
    r: float,
    q: float,
    F_t_func,
    nx: int = 601,
    nt: int = 2000,
    x_width: float = 8.0,
    dS_rels=(1e-3, 2e-3, 5e-3, 1e-2),
    dT: float = 1 / 252,
    dvol: float = 1e-3,
):
    rows = []
    for dS_rel in dS_rels:
        for K in Ks:
            F_T = float(F_t_func(T))
            is_call = bool(K >= F_T)
            rows.append(
                lv_pde_greeks_one(
                    S0=S0, K=float(K), T=float(T),
                    interp_ty=interp_ty, T_grid=T_grid, y_grid=y_grid,
                    r=r, q=q, F_t_func=F_t_func, is_call=is_call,
                    nx=int(nx), nt=int(nt), x_width=float(x_width),
                    dS_rel=float(dS_rel), dT=float(dT), dvol=float(dvol),
                )
            )

    df = pd.DataFrame(rows)
    ref = float(dS_rels[len(dS_rels) // 2])
    df_ref = df[df["dS_rel"] == ref][["K", "type", "delta", "gamma"]].rename(
        columns={"delta": "delta_ref", "gamma": "gamma_ref"}
    )
    out = df.merge(df_ref, on=["K", "type"])
    out["delta_diff_vs_ref"] = out["delta"] - out["delta_ref"]
    out["gamma_diff_vs_ref"] = out["gamma"] - out["gamma_ref"]

    summ = out.groupby("dS_rel").agg(
        n=("K", "count"),
        delta_mae=("delta_diff_vs_ref", lambda x: float(np.nanmean(np.abs(x)))),
        gamma_mae=("gamma_diff_vs_ref", lambda x: float(np.nanmean(np.abs(x)))),
        delta_max=("delta_diff_vs_ref", lambda x: float(np.nanmax(np.abs(x)))),
        gamma_max=("gamma_diff_vs_ref", lambda x: float(np.nanmax(np.abs(x)))),
    ).reset_index()

    return out, summ
