"""Local volatility modeling pipeline for SPX options.

Subpackage layout (high level):

- ``data_loader``        : CSV ingestion + preprocessing of option chains.
- ``black_scholes``      : Vectorised BS pricer, vega, delta, full greeks.
- ``forward_curve``      : Parity-implied F(T), D(T), r_eff, q_eff.
- ``implied_vol``        : Solve implied vols from mid / bid / ask prices.
- ``smile``              : OTM smile construction.
- ``svi``                : Quasi-explicit SVI calibration with arbitrage penalties.
- ``local_volatility``   : Dupire local vol from SVI + LV interpolator.
- ``pricing``            : MC + Crank-Nicolson PDE pricers under LV.
- ``greeks``             : PDE finite-difference greeks.
- ``evaluation``         : Pricing-error diagnostics vs market.
- ``validation``         : PDE-recovers-BS unit tests.
- ``plotting``           : Smile / surface / 3D plots.
"""

from .config import DATA_PATH, PROJECT_ROOT  # re-export for convenience

__all__ = ["DATA_PATH", "PROJECT_ROOT"]
