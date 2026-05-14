"""Plotting helpers for smiles, IV surfaces, and local-vol surfaces."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3D projection)

from .svi import svi_raw_w


def iv_from_svi(K, T, S, params_row, r: float = 0.0, q: float = 0.0):
    F = S * np.exp((r - q) * T)
    y = np.log(K / F)
    w = svi_raw_w(y, params_row.a, params_row.b, params_row.rho, params_row.m, params_row.eta)
    return np.sqrt(np.maximum(w, 1e-12) / T)


def plot_smile_fit(df_otm: pd.DataFrame, svi_params_df: pd.DataFrame, T_pick=None):
    """Overlay market total variance vs SVI fit for a handful of maturities."""
    if svi_params_df.empty:
        print("No maturities calibrated.")
        return

    if T_pick is None:
        Ts = svi_params_df["T"].to_numpy()
        T_pick = [
            float(np.min(Ts)),
            float(np.quantile(Ts, 0.25)),
            float(np.median(Ts)),
            float(np.quantile(Ts, 0.75)),
            float(np.max(Ts)),
        ]

    plt.figure(figsize=(10, 6))
    for T_target in T_pick:
        idx = (svi_params_df["T"] - T_target).abs().argsort().iloc[0]
        T0 = float(svi_params_df.iloc[idx]["T"])
        g = df_otm[df_otm["T"] == T0].sort_values("y")
        row = svi_params_df[svi_params_df["T"] == T0].iloc[0]

        y = g["y"].to_numpy()
        w = g["w"].to_numpy()
        ygrid = np.linspace(-0.5, 0.5, 1000)
        wfit = svi_raw_w(ygrid, row.a, row.b, row.rho, row.m, row.eta)

        plt.plot(y, w, "o", label=f"mkt T={T0:.3f}y")
        plt.plot(ygrid, wfit, linewidth=2, label=f"SVI T={T0:.3f}y")

    plt.title("SVI smile fits")
    plt.xlabel("y = log(K/F)")
    plt.ylabel("w = total variance")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_surface(df_otm: pd.DataFrame, svi_params: pd.DataFrame, r: float = 0.0, q: float = 0.0):
    """Heatmap of implied vol over (k, T) from the calibrated SVI surface."""
    S0 = float(df_otm["S"].median())
    Ts = np.sort(svi_params["T"].to_numpy())
    Ks = np.linspace(df_otm["K"].quantile(0.05), df_otm["K"].quantile(0.95), 60)
    df_otm = df_otm.copy()
    df_otm["Y"] = np.log(df_otm["K"] / (S0 * np.exp((r - q) * df_otm["T"])))
    Ys = np.linspace(df_otm["Y"].quantile(0.05), df_otm["Y"].quantile(0.95), 60)

    iv_grid = np.zeros((len(Ts), len(Ks)))
    for i, T in enumerate(Ts):
        row = svi_params[svi_params["T"] == T].iloc[0]
        for j, K in enumerate(Ks):
            iv_grid[i, j] = iv_from_svi(K, T, S0, row, r=r, q=q)

    plt.figure()
    plt.imshow(
        iv_grid,
        aspect="auto",
        origin="lower",
        extent=[Ys.min(), Ys.max(), Ts.min(), Ts.max()],
    )
    plt.colorbar(label="Implied vol")
    plt.xlabel("Log-moneyness y = log(K/F)")
    plt.ylabel("Maturity T (years)")
    plt.title("SVI implied-vol surface")
    plt.show()


def plot_local_vol_slice(lv_df: pd.DataFrame, df_otm: pd.DataFrame, T_pick: float | None = None):
    if lv_df.empty:
        return
    if T_pick is None:
        T_pick = float(np.median(lv_df["T"]))
    g = lv_df[np.isclose(lv_df["T"], T_pick)].sort_values("y")
    f = df_otm[np.isclose(df_otm["T"], T_pick)].sort_values("y") if df_otm is not None else None

    plt.figure(figsize=(10, 4))
    plt.plot(g["y"], g["sigma_loc"], lw=2, label="sigma_loc")
    if f is not None and "w_svi" in f.columns:
        plt.plot(f["y"], np.sqrt(f["w_svi"] / T_pick), "--", label="SVI implied vol")
    plt.title(f"Local vol slice at T={T_pick:.3f}")
    plt.xlabel("y = log(K/F)")
    plt.ylabel("sigma")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_local_vol_surface_3d(
    final: pd.DataFrame,
    value_col: str = "sigma_loc",
    *,
    elev: float = 30,
    azim: float = -135,
    figsize=(11, 7),
    stride: int = 1,
):
    """3D surface plot of any column over ``(y, T)``."""
    required_cols = {"y", "T", value_col}
    if not required_cols.issubset(final.columns):
        raise ValueError(f"DataFrame must contain {required_cols}")

    pivot = final.pivot_table(index="T", columns="y", values=value_col, aggfunc="mean")
    T_vals = pivot.index.values
    y_vals = pivot.columns.values
    Y, T = np.meshgrid(y_vals, T_vals)
    Z = pivot.values

    Y = Y[::stride, ::stride]
    T = T[::stride, ::stride]
    Z = Z[::stride, ::stride]

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(
        Y, T, Z, cmap="viridis",
        vmin=np.nanmin(Z), vmax=np.nanmax(Z),
        linewidth=0, antialiased=True,
    )
    cbar = fig.colorbar(surf, shrink=0.6, aspect=10)
    cbar.set_label(value_col)

    ax.set_xlabel("Log-moneyness (y)")
    ax.set_ylabel("Maturity (T)")
    ax.set_zlabel(value_col)
    ax.view_init(elev=elev, azim=azim)
    plt.title(f"3D Surface: {value_col}")
    plt.tight_layout()
    plt.show()
