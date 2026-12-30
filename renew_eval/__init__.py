"""Renewable energy investment evaluation toolkit (pure computation, no UI dependency)."""

from .config import (
    ASSET_BESS,
    ASSET_PV,
    DIST_NORMAL,
    DIST_TRIANGULAR,
    PRESET_BESS_BASE,
    PRESET_NAMES,
    PRESET_PV_BASE,
    PRESET_PV_STRESS,
    REPAY_ANNUITY,
    REPAY_EQUAL_PRINCIPAL,
    MonteCarloConfig,
    ProjectEvalConfig,
    default_pv_config,
    make_preset,
)
from .metrics import (
    EvalResult,
    evaluate,
    irr_bisect,
    irr_vectorized,
    lcoe,
    lcos,
    npv,
    payback_period,
)
from .montecarlo import MonteCarloResult, run_monte_carlo

__version__ = "0.2"

__all__ = [
    "__version__",
    "ProjectEvalConfig",
    "MonteCarloConfig",
    "EvalResult",
    "MonteCarloResult",
    "ASSET_PV",
    "ASSET_BESS",
    "REPAY_ANNUITY",
    "REPAY_EQUAL_PRINCIPAL",
    "DIST_TRIANGULAR",
    "DIST_NORMAL",
    "PRESET_PV_BASE",
    "PRESET_PV_STRESS",
    "PRESET_BESS_BASE",
    "PRESET_NAMES",
    "default_pv_config",
    "make_preset",
    "evaluate",
    "run_monte_carlo",
    "npv",
    "irr_bisect",
    "irr_vectorized",
    "payback_period",
    "lcoe",
    "lcos",
]
