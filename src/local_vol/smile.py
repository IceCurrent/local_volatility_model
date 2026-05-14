"""OTM smile construction and SVI evaluation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .svi import svi_raw_w


def build_otm_smile(df: pd.DataFrame, fc, r: float = 0.0, q: float = 0.0) -> pd.DataFrame:
    """Build per-quote OTM picks ``IV_OTM, PX_OTM, …`` used by SVI calibration.

    The OTM side is the standard ``K >= F`` (call) / ``K < F`` (put) rule.
    Near-ATM (``|y| <= 0.05``) the side with the *tighter* bid/ask spread is
    preferred to reduce noise around the ATM peak.

    Expects ``df`` to already contain ``F, D, r_eff, q_eff, carry_eff`` from
    a prior merge with the forward curve (``add_implied_vols_from_mids``
    does this).
    """
    df = df.copy()

    c_iv_col = "C_IV_SOLVE" if "C_IV_SOLVE" in df.columns else "C_IV_MID"
    p_iv_col = "P_IV_SOLVE" if "P_IV_SOLVE" in df.columns else "P_IV_MID"

    df["y"] = np.log(df["K"] / df["F"])
    near = df["y"].abs() <= 0.05

    use_call = df["K"] >= df["F"]
    df["IV_OTM_SPREAD"] = np.where(use_call, df["C_IV_Spread"], df["P_IV_Spread"])
    df["IV_OTM"] = np.where(use_call, df[c_iv_col], df[p_iv_col])
    df["SPRD_OTM"] = np.where(use_call, df["C_SPRD"], df["P_SPRD"])
    df["PX_OTM"] = np.where(use_call, df["C_MID"], df["P_MID"])
    df["ASK_OTM"] = np.where(use_call, df["C_ASK"], df["P_ASK"])
    df["BID_OTM"] = np.where(use_call, df["C_BID"], df["P_BID"])
    df["PX_SPRD_OTM"] = np.where(use_call, df["C_SPRD"], df["P_SPRD"])
    df["IS_CALL_OTM"] = use_call

    df["PX_VEGA"] = (
        np.where(use_call, df["C_VEGA"], df["P_VEGA"])
        if "C_VEGA" in df.columns and "P_VEGA" in df.columns
        else 1.0
    )

    pick_call_near = df["C_SPRD"] < df["P_SPRD"]
    mask_c = near & pick_call_near
    mask_p = near & ~pick_call_near

    df.loc[mask_c, "IV_OTM_SPREAD"] = df.loc[mask_c, "C_IV_Spread"]
    df.loc[mask_c, "IV_OTM"] = df.loc[mask_c, c_iv_col]
    df.loc[mask_c, "SPRD_OTM"] = df.loc[mask_c, "C_SPRD"]
    df.loc[mask_c, "PX_OTM"] = df.loc[mask_c, "C_MID"]
    df.loc[mask_c, "PX_SPRD_OTM"] = df.loc[mask_c, "C_SPRD"]
    df.loc[mask_c, "ASK_OTM"] = df.loc[mask_c, "C_ASK"]
    df.loc[mask_c, "BID_OTM"] = df.loc[mask_c, "C_BID"]
    df.loc[mask_c, "IS_CALL_OTM"] = True

    df.loc[mask_p, "IV_OTM_SPREAD"] = df.loc[mask_p, "P_IV_Spread"]
    df.loc[mask_p, "IV_OTM"] = df.loc[mask_p, p_iv_col]
    df.loc[mask_p, "SPRD_OTM"] = df.loc[mask_p, "P_SPRD"]
    df.loc[mask_p, "PX_OTM"] = df.loc[mask_p, "P_MID"]
    df.loc[mask_p, "PX_SPRD_OTM"] = df.loc[mask_p, "P_SPRD"]
    df.loc[mask_p, "ASK_OTM"] = df.loc[mask_p, "P_ASK"]
    df.loc[mask_p, "BID_OTM"] = df.loc[mask_p, "P_BID"]
    df.loc[mask_p, "IS_CALL_OTM"] = False

    if "C_VEGA" in df.columns and "P_VEGA" in df.columns:
        df.loc[mask_c, "PX_VEGA"] = df.loc[mask_c, "C_VEGA"]
        df.loc[mask_p, "PX_VEGA"] = df.loc[mask_p, "P_VEGA"]

    df = df[np.isfinite(df["T"]) & (df["T"] > 0)]
    df = df[np.isfinite(df["IV_OTM"]) & (df["IV_OTM"] > 1e-6) & (df["IV_OTM"] < 5.0)]
    df["w"] = (df["IV_OTM"] ** 2) * df["T"]
    df = df[np.isfinite(df["w"]) & (df["w"] > 0)]

    df["wt"] = 1.0 / np.maximum(df["IV_OTM_SPREAD"], 1e-4)
    df = df[np.isfinite(df["y"])]
    return df.reset_index(drop=True)


def add_svi_iv_to_df_otm(
    df_otm: pd.DataFrame,
    svi_params: pd.DataFrame,
    T_col: str = "T",
    y_col: str = "y",
    out_col: str = "iv_svi",
    merge_tol: float = 1e-10,
) -> pd.DataFrame:
    """Match each row's ``T`` to its calibrated SVI slice and evaluate
    ``iv = sqrt(w(T, y) / T)``.
    """
    df = df_otm.copy().sort_values(T_col).reset_index(drop=True)
    p = (
        svi_params[[T_col, "a", "b", "rho", "m", "eta"]]
        .sort_values(T_col)
        .reset_index(drop=True)
    )

    merged = pd.merge_asof(df, p, on=T_col, direction="nearest", tolerance=merge_tol)

    if merged[["a", "b", "rho", "m", "eta"]].isna().any().any():
        bad = merged[["a", "b", "rho", "m", "eta"]].isna().any(axis=1).mean()
        print(f"[WARN] {bad:.2%} rows couldn't match T to an SVI slice. Increase merge_tol.")

    y = merged[y_col].to_numpy()
    w = svi_raw_w(
        y,
        merged["a"].to_numpy(),
        merged["b"].to_numpy(),
        merged["rho"].to_numpy(),
        merged["m"].to_numpy(),
        merged["eta"].to_numpy(),
    )
    w = np.maximum(w, 1e-12)

    T = np.maximum(merged[T_col].to_numpy(), 1e-12)
    merged[out_col] = np.sqrt(w / T)
    merged["w_svi"] = w
    return merged
