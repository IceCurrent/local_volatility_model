"""Option-chain loading and preprocessing.

The dataset stored in ``data/data.csv`` is a daily SPX option-chain snapshot
with bid / ask / IV / greeks per (``QUOTE_DATE``, ``EXPIRE_DATE``, ``K``).
Some upstream sources wrap header names with brackets and leading spaces, so
``clean_col`` normalises them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from .config import DATA_PATH


def clean_col(c: str) -> str:
    """Strip brackets / whitespace from column headers like ``' [C_IV]'``."""
    return c.strip().strip("[]").strip()


def load_chain(path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Read the option-chain CSV and return a raw ``DataFrame``.

    Defaults to ``data/data.csv`` at the project root.
    """
    path = Path(path) if path is not None else DATA_PATH
    df = pd.read_csv(path)
    df.columns = [clean_col(c) for c in df.columns]
    return df


def _fix_iv(x: np.ndarray) -> np.ndarray:
    """Detect IVs stored as percent (median > 3) and convert to decimals."""
    med = np.nanmedian(x)
    return x / 100.0 if med > 3 else x


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardise the raw chain.

    Steps:
      1. Drop crossed / non-sensical quotes.
      2. Coerce numeric columns and normalise IV scale.
      3. Compute ``T = DTE / 365``, mids, spreads, log-moneyness ``Y``,
         and relative spreads.
      4. Drop arbitraged or absurd rows (negative time value, etc.).
    """
    df = df.copy()
    df.columns = [clean_col(c) for c in df.columns]

    df = df[df["C_BID"] > 0]
    df = df[df["P_BID"] > 0]
    df = df[df["C_ASK"] > df["C_BID"]]
    df = df[df["P_ASK"] > df["P_BID"]]
    df = df.dropna(subset=["C_BID", "P_BID", "P_ASK", "C_ASK"])

    rename_map = {
        "UNDERLYING_LAST": "S",
        "STRIKE": "K",
        "DTE": "DTE",
        "C_IV": "C_IV",
        "P_IV": "P_IV",
        "C_BID": "C_BID",
        "C_ASK": "C_ASK",
        "P_BID": "P_BID",
        "P_ASK": "P_ASK",
        "EXPIRE_DATE": "EXPIRE_DATE",
        "QUOTE_DATE": "QUOTE_DATE",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    num_cols = ["S", "K", "DTE", "C_IV", "P_IV", "C_BID", "C_ASK", "P_BID", "P_ASK"]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["T"] = df["DTE"] / 365.0

    df["C_IV"] = _fix_iv(df["C_IV"].to_numpy())
    df["P_IV"] = _fix_iv(df["P_IV"].to_numpy())

    df["C_IV_MID"] = df["C_IV"]
    df["P_IV_MID"] = df["P_IV"]
    df = df[df["C_IV_MID"] > 0]
    df = df[df["P_IV_MID"] > 0]

    df["C_MID"] = 0.5 * (df["C_BID"] + df["C_ASK"])
    df["P_MID"] = 0.5 * (df["P_BID"] + df["P_ASK"])
    df["C_SPRD"] = (df["C_ASK"] - df["C_BID"]).clip(lower=0)
    df["P_SPRD"] = (df["P_ASK"] - df["P_BID"]).clip(lower=0)

    df = df.dropna(subset=["S", "K", "T", "C_IV_MID", "P_IV_MID"])
    df = df[df["T"] > 0]
    df = df[(df["K"] > 0) & (df["S"] > 0)]
    df = df[df["C_ASK"] > df["C_BID"]]
    df = df[df["P_ASK"] > df["P_BID"]]
    df = df[df["C_SPRD"].between(0, df["C_SPRD"].quantile(0.99))]
    df = df[df["P_SPRD"].between(0, df["P_SPRD"].quantile(0.99))]

    df["Y"] = np.log(df["K"] / df["S"])
    df["C_SPRD_REL"] = df["C_SPRD"] / np.maximum(df["C_MID"], 1e-6)
    df["P_SPRD_REL"] = df["P_SPRD"] / np.maximum(df["P_MID"], 1e-6)

    # Drop quotes below intrinsic
    df = df[df["C_MID"] >= np.maximum(df["S"] - df["K"], 0)]
    df = df[df["P_MID"] >= np.maximum(df["K"] - df["S"], 0)]

    return df.reset_index(drop=True)
