"""Vectorized Monte Carlo risk analysis for project NPV, IRR and levelized energy cost."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cashflow import discount_factors
from .config import ASSET_PV, DIST_NORMAL, DIST_TRIANGULAR, MonteCarloConfig, ProjectEvalConfig
from .metrics import irr_vectorized


@dataclass(frozen=True)
class MonteCarloResult:
    """Monte Carlo simulation outputs (sample table + summary statistics + exact expectations)."""

    cfg: ProjectEvalConfig
    mc_cfg: MonteCarloConfig
    samples: pd.DataFrame
    summary: dict


def _draw_multiplier(
    rng: np.random.Generator, mc: MonteCarloConfig, tri: tuple[float, float, float], cv: float
) -> np.ndarray:
    """Draw multipliers from selected distribution and clip to [min_multiplier, +inf)."""
    if mc.dist_type == DIST_TRIANGULAR:
        low, mode, high = tri
        arr = rng.triangular(low, mode, high, size=mc.n_samples)
        mean_theory = (low + mode + high) / 3.0
    elif mc.dist_type == DIST_NORMAL:
        # loc = 1.0, scale = cv (standard deviation of multiplier)
        arr = rng.normal(1.0, cv, size=mc.n_samples)
        mean_theory = 1.0
    else:  # validated upstream
        raise ValueError(f"不支持的分布类型：{mc.dist_type}")
    return np.clip(arr, mc.min_multiplier, None), mean_theory


def _irr_quantiles(irr_arr: np.ndarray) -> tuple[float, float, float, float]:
    """Return (p10_pct, p50_pct, p90_pct, valid_fraction) from IRR decimals (NaN excluded)."""
    finite = irr_arr[np.isfinite(irr_arr)]
    valid_frac = float(len(finite) / len(irr_arr)) if len(irr_arr) else 0.0
    if finite.size == 0:
        return float("nan"), float("nan"), float("nan"), valid_frac
    q = np.percentile(finite, [10, 50, 90]) * 100.0
    return float(q[0]), float(q[1]), float(q[2]), valid_frac


def run_monte_carlo(cfg: ProjectEvalConfig, mc_cfg: MonteCarloConfig | None = None) -> MonteCarloResult:
    """Vectorized Monte Carlo simulation over price, output and CAPEX multipliers.

    Model rules (fully documented):
    - Multipliers drawn independently: m_price (sale/discharge price multiplier), m_gen (annual
      energy output achievement multiplier), m_capex (initial CAPEX overrun multiplier).
    - PV revenue_{i,t} = base_revenue_t * m_price_i * m_gen_i (charge cost is zero).
    - BESS discharge revenue_{i,t} = base_discharge_rev_t * m_price_i * m_gen_i;
      BESS charging cost_{i,t} = base_charge_cost_t * m_gen_i (charging volume moves with
      discharge volume; base charge price held fixed — documented simplification).
    - Salvage_{i,N} = salvage_rate * CAPEX_base * m_capex_i (equipment salvage scales with EPC).
    - NPV and IRR use project (unlevered) cash flows and `cfg.discount_rate`.
    - P(IRR < discount_rate) is evaluated via exact identity P(NPV(discount_rate) < 0) for
      single-sign-change investment cash flows, avoiding NaN ambiguity.
    - Exact expected NPV (analytic under independence) is also computed for convergence checks.
    """
    mc = mc_cfg if mc_cfg is not None else MonteCarloConfig()
    s = mc.n_samples
    n = cfg.life_years
    capex0 = cfg.initial_capex_yuan

    # Deterministic base yearly components (t = 1..N)
    t = np.arange(1, n + 1, dtype=np.float64)
    factor = np.power(1.0 - cfg.degradation_rate, t - 1.0)
    price_factor = np.power(1.0 + cfg.price_escalation, t - 1.0)
    om_factor = np.power(1.0 + cfg.om_escalation, t - 1.0)
    om_arr = cfg.om_year1_yuan * om_factor

    if cfg.asset_type == ASSET_PV:
        e_base = cfg.capacity_mw * cfg.full_load_hours * 1000.0 * factor
        rev_base = e_base * cfg.tariff_yuan_per_kwh * price_factor
        chg_cost_base = np.zeros_like(rev_base)
    else:
        chg_kwh = (
            cfg.energy_mwh
            * 1000.0
            * cfg.dod
            * cfg.cycles_per_day
            * float(cfg.operating_days_per_year)
            * factor
        )
        e_base = chg_kwh * cfg.round_trip_efficiency
        rev_base = e_base * cfg.discharge_price_yuan_per_kwh * price_factor
        chg_cost_base = chg_kwh * cfg.charge_price_yuan_per_kwh * price_factor

    # Draw multipliers independently from one seeded generator
    rng = np.random.default_rng(mc.seed)
    m_price, mu_price = _draw_multiplier(rng, mc, mc.price_tri, mc.price_cv)
    m_gen, mu_gen = _draw_multiplier(rng, mc, mc.gen_tri, mc.gen_cv)
    m_capex, mu_capex = _draw_multiplier(rng, mc, mc.capex_tri, mc.capex_cv)

    # Project free cash flow matrix shape (s, n+1)
    cfs = np.zeros((s, n + 1), dtype=np.float64)
    capex_vec = capex0 * m_capex
    cfs[:, 0] = -capex_vec
    rev_mat = rev_base[None, :] * (m_price * m_gen)[:, None]
    chg_mat = chg_cost_base[None, :] * m_gen[:, None]
    cfs[:, 1:] = rev_mat - chg_mat - om_arr[None, :]
    salvage_vec = capex_vec * cfg.salvage_rate
    cfs[:, n] += salvage_vec

    df = discount_factors(cfg.discount_rate, n)
    df_row = df[None, :]
    npv_vec = np.sum(cfs * df_row, axis=1)
    irr_vec = irr_vectorized(cfs)

    # Vectorized levelized cost per sample (元/kWh)
    pv_om = float(np.sum(om_arr * df[1:]))
    pv_chg_base = float(np.sum(chg_cost_base * df[1:]))
    pv_energy_base = float(np.sum(e_base * df[1:]))
    lc_num = capex_vec + pv_om + m_gen * pv_chg_base - salvage_vec * df[n]
    lc_den = m_gen * pv_energy_base
    lc_vec = np.divide(lc_num, lc_den, out=np.full(s, np.nan), where=lc_den > 0)

    # Exact analytic expected NPV under independence (valid when clip at min_multiplier never binds)
    pv_rev_base = float(np.sum(rev_base * df[1:]))
    pv_salv_base_factor = cfg.salvage_rate * df[n]
    exp_npv_yuan = (
        mu_price * mu_gen * pv_rev_base
        - mu_gen * pv_chg_base
        - pv_om
        + mu_capex * (-capex0 + capex0 * pv_salv_base_factor)
    )
    mc_std_yuan = float(np.std(npv_vec, ddof=1)) if s > 1 else 0.0
    mc_se_yuan = mc_std_yuan / float(np.sqrt(s))

    p5, p10, p50, p90, p95 = np.percentile(npv_vec / 1e4, [5, 10, 50, 90, 95])
    prob_neg = float(np.mean(npv_vec < 0.0))
    irr_p10, irr_p50, irr_p90, valid_irr_frac = _irr_quantiles(irr_vec)
    lc_p10, lc_p50, lc_p90 = np.nanpercentile(lc_vec, [10, 50, 90])

    corr_price = float(np.corrcoef(m_price, npv_vec)[0, 1]) if np.std(m_price) > 0 else 0.0
    corr_gen = float(np.corrcoef(m_gen, npv_vec)[0, 1]) if np.std(m_gen) > 0 else 0.0
    corr_capex = float(np.corrcoef(m_capex, npv_vec)[0, 1]) if np.std(m_capex) > 0 else 0.0

    summary = {
        "n_samples": s,
        "seed": mc.seed,
        "dist_type": mc.dist_type,
        "lc_label": cfg.levelized_cost_label,
        "npv_mean_wan": float(np.mean(npv_vec) / 1e4),
        "npv_std_wan": mc_std_yuan / 1e4,
        "npv_se_wan": mc_se_yuan / 1e4,
        "npv_p5_wan": float(p5),
        "npv_p10_wan": float(p10),
        "npv_p50_wan": float(p50),
        "npv_p90_wan": float(p90),
        "npv_p95_wan": float(p95),
        "prob_npv_negative": prob_neg,
        "prob_npv_negative_pct": prob_neg * 100.0,
        "irr_valid_fraction": valid_irr_frac,
        "irr_valid_pct": valid_irr_frac * 100.0,
        "irr_p10_pct": irr_p10,
        "irr_p50_pct": irr_p50,
        "irr_p90_pct": irr_p90,
        "lc_p10": float(lc_p10),
        "lc_p50": float(lc_p50),
        "lc_p90": float(lc_p90),
        "corr_price_npv": corr_price,
        "corr_gen_npv": corr_gen,
        "corr_capex_npv": corr_capex,
        "expected_npv_closed_form_wan": float(exp_npv_yuan / 1e4),
        "mean_minus_closed_form_wan": float(np.mean(npv_vec) / 1e4 - exp_npv_yuan / 1e4),
        "is_five_sigma_consistent": bool(
            abs(np.mean(npv_vec) - exp_npv_yuan) <= max(5.0 * mc_se_yuan, 1e-9 * max(1.0, abs(exp_npv_yuan)))
        ),
    }

    samples = pd.DataFrame(
        {
            "sample_id": np.arange(1, s + 1, dtype=int),
            "price_mult": m_price,
            "gen_mult": m_gen,
            "capex_mult": m_capex,
            "npv_wan": npv_vec / 1e4,
            "irr": irr_vec,
            "irr_pct": irr_vec * 100.0,
            "levelized_cost_yuan_per_kwh": lc_vec,
        }
    )
    return MonteCarloResult(cfg=cfg, mc_cfg=mc, samples=samples, summary=summary)
