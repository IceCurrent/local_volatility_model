"""End-to-end local volatility pipeline.

Usage
-----
    python scripts/run_full_pipeline.py [--data PATH] [--quote-date YYYY-MM-DD]

Steps (per quote date):
  1. Load + preprocess the chain.
  2. Infer F(T), D(T), r_eff(T), q_eff(T) from put-call parity.
  3. Solve implied vols and build the OTM smile.
  4. Calibrate SVI per maturity.
  5. Compute Dupire local vol + build the LV interpolator.
  6. Run pricing-error diagnostics against the market via PDE.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python scripts/run_full_pipeline.py` without installing the package
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from local_vol import DATA_PATH
from local_vol.data_loader import load_chain, preprocess
from local_vol.evaluation import step1_surface_sanity, step2_pricing_evaluation
from local_vol.forward_curve import (
    forward_consistency_report,
    infer_forward_discount_from_parity_best,
)
from local_vol.implied_vol import add_implied_vols_from_mids
from local_vol.local_volatility import build_lv_interpolator_pde, local_vol
from local_vol.plotting import (
    plot_local_vol_surface_3d,
    plot_smile_fit,
)
from local_vol.smile import add_svi_iv_to_df_otm, build_otm_smile
from local_vol.svi import calibrate_svi_surface


def run_one_date(df_raw: pd.DataFrame, quote_date) -> None:
    df_date = df_raw[df_raw["QUOTE_DATE"] == quote_date].copy()
    if df_date.empty:
        print(f"[skip] No rows for {quote_date}")
        return

    df_date["k"] = np.log(df_date["K"] / df_date["S"])

    # 2) Forward / discount curve
    fc = infer_forward_discount_from_parity_best(df_date)
    print(f"\n[{quote_date}] Forward curve:")
    print(fc.head().to_string(index=False))

    # 3) Implied vols + OTM smile
    df_date = add_implied_vols_from_mids(df_date, fc=fc)
    df_otm = build_otm_smile(df_date, fc=fc, r=0.0, q=0.0)
    df_otm = df_otm[df_otm["T"] > 0.02].copy()
    df_otm_calib = df_otm[df_otm["k"].between(-1.0, 1.0)].copy()

    forward_consistency_report(df_otm, r_col="r_eff", q_col="q_eff", mny_band=0.01)

    # 4) SVI surface
    svi_params = calibrate_svi_surface(df_otm_calib, min_pts=20)
    plot_smile_fit(df_otm=df_otm, svi_params_df=svi_params)

    # 5) Dupire local vol
    lv_df = local_vol(svi_params, None)
    F_t_func = interp1d(fc["T"], fc["F"], kind="linear", fill_value="extrapolate")

    new_df = add_svi_iv_to_df_otm(df_otm, svi_params)
    step1_surface_sanity(final=lv_df, df_otm=new_df)

    plot_local_vol_surface_3d(lv_df)
    plot_local_vol_surface_3d(lv_df, value_col="dupire_denom")

    interp_ty, T_grid, y_grid, _ = build_lv_interpolator_pde(lv_df, y_max=1.5, ny=301)

    # 6) Pricing evaluation
    overall, by_T, by_mny, by_T_mny, _detail = step2_pricing_evaluation(
        new_df, interp_ty, y_grid, T_grid=T_grid, F_t_func=F_t_func
    )
    print(f"\n[{quote_date}] Pricing overall:", overall)
    print(by_T.head().to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_PATH,
        help="Path to the option-chain CSV (default: data/data.csv).",
    )
    parser.add_argument(
        "--quote-date",
        type=str,
        default=None,
        help="Restrict to a single QUOTE_DATE (e.g. 2023-01-04).",
    )
    args = parser.parse_args()

    df_raw = preprocess(load_chain(args.data))
    print(f"Loaded {len(df_raw)} clean quotes from {args.data}")

    quote_dates = df_raw["QUOTE_DATE"].unique()
    print(f"Available QUOTE_DATEs: {len(quote_dates)}")

    if args.quote_date is not None:
        run_one_date(df_raw, args.quote_date)
    else:
        run_one_date(df_raw, quote_dates[0])


if __name__ == "__main__":
    main()
