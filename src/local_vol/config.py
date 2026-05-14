"""Project-wide constants and paths.

Centralises the calibration / smoothing / Dupire-floor knobs that were
previously scattered as module-level constants in a monolithic script.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_PATH: Path = DATA_DIR / "data.csv"

# ---------------------------------------------------------------------------
# Calibration domain in log-moneyness y = ln(K / F)
# ---------------------------------------------------------------------------
Y_MIN: float = -0.35
Y_MAX: float = 0.20

# SVI fit / penalty strength
LAMBDA_BFLY: float = 50.0
GRID_PENALTY_N: int = 200

# Smoothing for stable derivatives
SMOOTH_T_WIN_MAX: int = 9
SMOOTH_Y_WIN: int = 21
SMOOTH_Y_POLY: int = 3

# Dupire safety floors
EPS_W: float = 1e-12
EPS_D: float = 1e-12
EPS_DWDT: float = 1e-12
