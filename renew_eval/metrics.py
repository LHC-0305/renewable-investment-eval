"""Financial metrics (NPV, IRR, payback, LCOE/LCOS, DSCR) and full evaluation engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cashflow import build_debt_schedule, build_physical_and_operating_series, discount_factors
from .config import ASSET_PV, ProjectEvalConfig


def npv(rate: float, cashflows) -> float:
    """Net present value NPV(r) = sum_{t=0..T} CF_t / (1+r)^t with t=0 undiscounted.

    `cashflows[0]` is the cash flow at time 0 (investment start).
    """
    if rate <= -1.0:
        raise ValueError(f"折现率必须大于 -100%，当前为 {rate}")
    arr = np.asarray(cashflows, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("现金流序列必须是一维非空数组")
    t = np.arange(arr.size, dtype=np.float64)
    return float(np.sum(arr / np.power(1.0 + float(rate), t)))


def irr_bisect(cashflows, tol: float = 1e-12, max_iter: int = 200) -> float | None:
    """Internal rate of return r (>0) solving NPV(r) = 0, or None when not applicable.

    Convention (documented in README): only reported when initial outlay CF_0 < 0, undiscounted
    lifetime cash sum (NPV at 0%) > 0 (principal recovered in nominal terms), and the positive
    root bracket [0, hi] contains a single sign-crossing of NPV from positive to negative.
    Multiple-root cash flow streams with ambiguous economic IRR return None instead of a
    misleading number. Uses pure standard/numpy arithmetic (no scipy dependency needed here).
    """
    arr = np.asarray(cashflows, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):
        return None
    if arr[0] >= 0 or float(np.sum(arr)) <= 0.0 or float(np.sum(arr[1:])) <= 0.0:
        return None

    lo, hi = 0.0, 1.0
    for _ in range(14):
        if npv(hi, arr) < 0.0:
            break
        hi *= 2.0
    if npv(lo, arr) <= 0.0 or npv(hi, arr) >= 0.0:
        return None

    # Guard against multiple positive roots (non-monotone NPV crossing zero more than once)
    grid = np.concatenate(([0.0], np.geomspace(1e-6, hi, 600)))
    vals = np.array([npv(float(r), arr) for r in grid])
    crossings = int(np.sum((vals[:-1] >= 0.0) & (vals[1:] < 0.0)))
    if crossings != 1:
        return None

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        v = npv(mid, arr)
        # Pure relative bracket-width convergence avoids scale-dependent premature stops (e.g. on 100-yuan toy cash flows)
        if (hi - lo) <= tol * max(1.0, abs(mid)):
            break
        if v > 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def _npv_rows_horner(arr: np.ndarray, r_vec: np.ndarray) -> np.ndarray:
    """Evaluate NPV(r) = sum_t CF_t / (1+r)^t for each row of 2D ``arr`` via Horner recurrence.

    Uses 1D ``x = 1/(1+r)`` (elementwise shape ``(m,)``) so no outer-product broadcasting occurs;
    avoids ``T`` expensive ``np.power`` evaluations per bisection step.
    """
    x = 1.0 / (1.0 + r_vec)
    res = arr[:, -1].astype(np.float64, copy=True)
    for t_idx in range(arr.shape[1] - 2, -1, -1):
        res = res * x + arr[:, t_idx]
    return res


def _npv_grid_from_rows(cfs_2d: np.ndarray, r_grid_2d: np.ndarray) -> np.ndarray:
    """Evaluate NPV for each row of ``cfs_2d`` (m, T) on its own rate grid ``r_grid_2d`` (m, G) via Horner."""
    m_cnt, n_rates = r_grid_2d.shape
    x = 1.0 / (1.0 + r_grid_2d)
    res = np.broadcast_to(cfs_2d[:, -1:], (m_cnt, n_rates)).astype(np.float64).copy()
    for t_idx in range(cfs_2d.shape[1] - 2, -1, -1):
        res = res * x + cfs_2d[:, t_idx : t_idx + 1]
    return res


def _sign_change_count_matrix(arr: np.ndarray) -> np.ndarray:
    """Count sign changes in nonzero cashflow sequence per row (Descartes' rule of signs input)."""
    s_cnt, t_len = arr.shape
    sc = np.zeros(s_cnt, dtype=np.int64)
    prev = np.zeros(s_cnt, dtype=np.int64)
    for t_idx in range(t_len):
        col = arr[:, t_idx]
        cur = np.where(col > 0.0, 1, np.where(col < 0.0, -1, 0))
        nonzero = cur != 0
        changed = nonzero & (prev != 0) & (cur != prev)
        sc += changed.astype(np.int64)
        prev = np.where(nonzero, cur, prev)
    return sc


def irr_vectorized(cfs: np.ndarray) -> np.ndarray:
    """Vectorized IRR solver for a 2D array of cash flows with shape (n_samples, T+1).

    Fully aligned with scalar ``irr_bisect`` conventions (same preconditions, same 14-doubling
    bracket expansion up to 16384, same 600-point geometric crossing-count == 1 multi-root guard,
    same relative-width bisection stopping rule ``<= 1e-12 * max(1, |mid|)``):
    - By Descartes' rule of signs, rows with at most one nonzero cashflow sign change cannot have
      two positive roots, so conventional investment streams skip the 600-point grid guard.
      Only rows with >= 2 sign changes evaluate the exact ``np.geomspace`` crossing grid.
    - Per-row convergence masks freeze already-converged rows during bisection; NPV uses Horner
      evaluation instead of repeated ``np.power`` arrays.
    """
    arr = np.asarray(cfs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("向量化 IRR 输入必须是二维数组 (n_samples, T+1) 且 T ≥ 1")
    s_cnt = arr.shape[0]
    finite_row = np.all(np.isfinite(arr), axis=1)
    safe_arr = np.where(finite_row[:, None], arr, 0.0)

    valid = (
        finite_row
        & (safe_arr[:, 0] < 0.0)
        & (np.sum(safe_arr, axis=1) > 0.0)
        & (np.sum(safe_arr[:, 1:], axis=1) > 0.0)
    )
    lo = np.zeros(s_cnt, dtype=np.float64)
    hi = np.ones(s_cnt, dtype=np.float64)

    active_exp = valid.copy()
    for _ in range(14):
        if not np.any(active_exp):
            break
        idx_exp = np.flatnonzero(active_exp)
        vals_hi = _npv_rows_horner(safe_arr[idx_exp], hi[idx_exp])
        brk = vals_hi < 0.0
        active_exp[idx_exp[brk]] = False
        keep_going = active_exp[idx_exp]
        hi[idx_exp[keep_going]] *= 2.0

    if np.any(valid):
        t = np.arange(arr.shape[1], dtype=np.float64)[None, :]
        idx_v = np.flatnonzero(valid)
        f_lo_v = np.sum(safe_arr[idx_v] / np.power(1.0 + lo[idx_v, None], t), axis=1)
        f_hi_v = np.sum(safe_arr[idx_v] / np.power(1.0 + hi[idx_v, None], t), axis=1)
        valid[idx_v] &= (f_lo_v > 0.0) & (f_hi_v < 0.0)

    sc = _sign_change_count_matrix(safe_arr)
    multi_idx = np.flatnonzero(valid & (sc >= 2))
    if multi_idx.size:
        grids = np.empty((multi_idx.size, 601), dtype=np.float64)
        for j, row_i in enumerate(multi_idx):
            grids[j] = np.concatenate(([0.0], np.geomspace(1e-6, float(hi[row_i]), 600)))
        vals = _npv_grid_from_rows(safe_arr[multi_idx], grids)
        crossings = np.sum((vals[:, :-1] >= 0.0) & (vals[:, 1:] < 0.0), axis=1)
        valid[multi_idx] = crossings == 1

    active_bis = valid.copy()
    tol = 1e-12
    for _ in range(200):
        if not np.any(active_bis):
            break
        mid = 0.5 * (lo + hi)
        converged = (hi - lo) <= tol * np.maximum(1.0, np.abs(mid))
        active_bis = active_bis & ~converged
        if not np.any(active_bis):
            break
        idx_b = np.flatnonzero(active_bis)
        v = _npv_rows_horner(safe_arr[idx_b], mid[idx_b])
        pos = v > 0.0
        idx_pos = idx_b[pos]
        idx_neg = idx_b[~pos]
        lo[idx_pos] = mid[idx_pos]
        hi[idx_neg] = mid[idx_neg]
    return np.where(valid, 0.5 * (lo + hi), np.nan)


def payback_period(cashflows, rate: float = 0.0) -> float | None:
    """Discounted payback period (years) with intra-year linear interpolation.

    With `rate=0` this is static payback; with `rate=r` it is dynamic discounted payback.
    Formula when cumulative discounted cash flow first turns non-negative at year index k ≥ 1:
        T_pb = (k - 1) + (-CumDF_{k-1}) / DF_k,  DF_k = CF_k / (1+r)^k.
    Returns None if cumulative discounted cash flow never reaches 0 within horizon.
    """
    arr = np.asarray(cashflows, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2 or rate <= -1.0:
        raise ValueError("现金流序列长度须 ≥2，且折现率 > -100%")
    t = np.arange(arr.size, dtype=np.float64)
    disc = arr / np.power(1.0 + float(rate), t)
    cum = np.cumsum(disc)
    # Numerical tolerance absorbs IEEE-754 rounding (e.g. 110/1.1 = 99.99999999999999) for exact integer-year payback
    eps = 1e-12 * max(1.0, float(np.max(np.abs(cum))))
    if cum[0] >= -eps:
        return 0.0
    nonneg = np.nonzero(cum >= -eps)[0]
    if nonneg.size == 0:
        return None
    k = int(nonneg[0])
    if k == 0 or disc[k] <= 0.0:
        return None
    return float((k - 1) + (-cum[k - 1]) / disc[k])


def present_value(annual_series, rate: float) -> float:
    """Present value of a year 1..N series at discount rate `rate` (t=0 excluded)."""
    arr = np.asarray(annual_series, dtype=np.float64)
    t = np.arange(1, arr.size + 1, dtype=np.float64)
    return float(np.sum(arr / np.power(1.0 + float(rate), t)))


def lcoe(
    capex_yuan: float,
    om_yuan_series,
    energy_kwh_series,
    discount_rate: float,
    salvage_yuan: float = 0.0,
) -> float:
    """Levelized Cost of Electricity (元/kWh): discounted costs net of salvage / discounted energy."""
    om = np.asarray(om_yuan_series, dtype=np.float64)
    e = np.asarray(energy_kwh_series, dtype=np.float64)
    if om.shape != e.shape or om.ndim != 1 or om.size == 0:
        raise ValueError("运维费序列与发电量序列必须等长且非空")
    if np.any(e < 0):
        raise ValueError("发电量不能为负")
    t = np.arange(1, om.size + 1, dtype=np.float64)
    df = 1.0 / np.power(1.0 + float(discount_rate), t)
    num = float(capex_yuan) + float(np.sum(om * df)) - float(salvage_yuan) * float(df[-1])
    den = float(np.sum(e * df))
    if den <= 0.0:
        raise ValueError("折现上网电量必须大于 0 才能计算 LCOE")
    return float(num / den)


def lcos(
    capex_yuan: float,
    om_yuan_series,
    charge_cost_yuan_series,
    discharge_kwh_series,
    discount_rate: float,
    salvage_yuan: float = 0.0,
) -> float:
    """Levelized Cost of Storage (元/kWh discharged AC energy, charging cost included in numerator).

    LCOS = [CAPEX + PV(OM + ChargingCost) - PV(Salvage)] / PV(AC discharge energy).
    """
    om = np.asarray(om_yuan_series, dtype=np.float64)
    chg = np.asarray(charge_cost_yuan_series, dtype=np.float64)
    dis = np.asarray(discharge_kwh_series, dtype=np.float64)
    if not (om.shape == chg.shape == dis.shape) or om.ndim != 1 or om.size == 0:
        raise ValueError("运维、充电成本与放电电量序列必须等长且非空")
    t = np.arange(1, om.size + 1, dtype=np.float64)
    df = 1.0 / np.power(1.0 + float(discount_rate), t)
    num = float(capex_yuan) + float(np.sum((om + chg) * df)) - float(salvage_yuan) * float(df[-1])
    den = float(np.sum(dis * df))
    if den <= 0.0:
        raise ValueError("折现放电电量必须大于 0 才能计算 LCOS")
    return float(num / den)


@dataclass(frozen=True)
class EvalResult:
    """Complete deterministic evaluation output (annual table + reconciled scalar metrics)."""

    cfg: ProjectEvalConfig
    annual: pd.DataFrame
    metrics: dict


def evaluate(cfg: ProjectEvalConfig) -> EvalResult:
    """Run full deterministic life-cycle evaluation for a validated ProjectEvalConfig.

    Reconciliation invariants enforced numerically:
    1. equity_cf_t == project_cf_t + loan_inflow_t - principal_t - interest_t for every t;
    2. sum of principal repayments equals initial loan drawdown;
    3. NPV_project(r) == PV(revenue, r) - LCOE/LCOS(r) * PV(energy_output, r) (exact bridge identity).
    """
    n = cfg.life_years
    capex = cfg.initial_capex_yuan
    salvage_total = capex * cfg.salvage_rate

    phys = build_physical_and_operating_series(cfg)
    debt = build_debt_schedule(cfg)

    row0 = {col: 0.0 for col in phys.columns if col != "year"}
    row0["year"] = 0
    row0["capacity_retention"] = 1.0
    row0["sale_price_yuan_per_kwh"] = np.nan
    phys_full = pd.concat([pd.DataFrame([row0]), phys], ignore_index=True)
    debt_rest = debt.drop(columns=["year"])
    annual = pd.concat([phys_full, debt_rest], axis=1)
    capex_arr = np.zeros(n + 1, dtype=np.float64)
    capex_arr[0] = capex
    salvage_arr = np.zeros(n + 1, dtype=np.float64)
    salvage_arr[n] = salvage_total
    annual["capex_yuan"] = capex_arr
    annual["salvage_yuan"] = salvage_arr

    annual["project_cf_yuan"] = -annual["capex_yuan"] + annual["cfads_yuan"] + annual["salvage_yuan"]
    annual["equity_cf_yuan"] = (
        annual["project_cf_yuan"]
        + annual["loan_inflow_yuan"]
        - annual["principal_yuan"]
        - annual["interest_yuan"]
    )
    # DSCR (偿债备付率) = CFADS / debt service; only defined in repayment years with positive debt service
    ds = annual["debt_service_yuan"].to_numpy(dtype=np.float64)
    cfads = annual["cfads_yuan"].to_numpy(dtype=np.float64)
    dscr_arr = np.full(n + 1, np.nan, dtype=np.float64)
    has_ds = (np.arange(n + 1) >= 1) & (ds > 1e-9)
    dscr_arr[has_ds] = cfads[has_ds] / ds[has_ds]
    annual["dscr"] = dscr_arr

    df_p = discount_factors(cfg.discount_rate, n)
    df_e = discount_factors(cfg.equity_discount_rate, n)
    annual["project_discount_factor"] = df_p
    annual["project_pv_cf_yuan"] = annual["project_cf_yuan"] * df_p
    annual["project_cum_cf_yuan"] = annual["project_cf_yuan"].cumsum()
    annual["project_cum_pv_yuan"] = annual["project_pv_cf_yuan"].cumsum()

    annual["equity_discount_factor"] = df_e
    annual["equity_pv_cf_yuan"] = annual["equity_cf_yuan"] * df_e
    annual["equity_cum_cf_yuan"] = annual["equity_cf_yuan"].cumsum()
    annual["equity_cum_pv_yuan"] = annual["equity_pv_cf_yuan"].cumsum()

    pcf = annual["project_cf_yuan"].to_numpy(dtype=np.float64)
    ecf = annual["equity_cf_yuan"].to_numpy(dtype=np.float64)
    proj_npv = npv(cfg.discount_rate, pcf)
    proj_irr = irr_bisect(pcf)
    eq_npv = npv(cfg.equity_discount_rate, ecf)
    eq_irr = irr_bisect(ecf)

    if cfg.asset_type == ASSET_PV:
        lc_val = lcoe(capex, phys["om_yuan"], phys["energy_out_kwh"], cfg.discount_rate, salvage_total)
        lcoe_val: float | None = lc_val
        lcos_val: float | None = None
    else:
        lc_val = lcos(
            capex,
            phys["om_yuan"],
            phys["charge_cost_yuan"],
            phys["energy_out_kwh"],
            cfg.discount_rate,
            salvage_total,
        )
        lcoe_val = None
        lcos_val = lc_val

    pv_rev = present_value(phys["revenue_yuan"], cfg.discount_rate)
    pv_energy = present_value(phys["energy_out_kwh"], cfg.discount_rate)

    loan_principal = float(np.sum(debt["loan_inflow_yuan"]))
    principal_sum = float(np.sum(debt["principal_yuan"]))
    repay_resid = abs(principal_sum - loan_principal)
    cf_identity_resid = float(
        np.max(
            np.abs(
                ecf
                - (
                    pcf
                    + annual["loan_inflow_yuan"].to_numpy()
                    - annual["principal_yuan"].to_numpy()
                    - annual["interest_yuan"].to_numpy()
                )
            )
        )
    )
    bridge_resid = abs(proj_npv - (pv_rev - lc_val * pv_energy))

    metrics = {
        "asset_type": cfg.asset_type,
        "levelized_cost_label": cfg.levelized_cost_label,
        "capex_yuan": capex,
        "capex_wan": capex / 1e4,
        "loan_principal_wan": loan_principal / 1e4,
        "equity_invest_wan": (capex - loan_principal) / 1e4,
        "year1_energy_out_kwh": float(phys.loc[0, "energy_out_kwh"]),
        "year1_energy_out_wankwh": float(phys.loc[0, "energy_out_kwh"]) / 1e4,
        "year1_revenue_wan": float(phys.loc[0, "revenue_yuan"]) / 1e4,
        "year1_charge_cost_wan": float(phys.loc[0, "charge_cost_yuan"]) / 1e4,
        "year1_om_wan": float(phys.loc[0, "om_yuan"]) / 1e4,
        "year1_cfads_wan": float(phys.loc[0, "cfads_yuan"]) / 1e4,
        "project_npv_yuan": proj_npv,
        "project_npv_wan": proj_npv / 1e4,
        "project_irr": proj_irr,
        "project_irr_pct": proj_irr * 100.0 if proj_irr is not None else None,
        "project_static_payback_years": payback_period(pcf, 0.0),
        "project_dynamic_payback_years": payback_period(pcf, cfg.discount_rate),
        "equity_npv_yuan": eq_npv,
        "equity_npv_wan": eq_npv / 1e4,
        "equity_irr": eq_irr,
        "equity_irr_pct": eq_irr * 100.0 if eq_irr is not None else None,
        "equity_static_payback_years": payback_period(ecf, 0.0),
        "equity_dynamic_payback_years": payback_period(ecf, cfg.equity_discount_rate),
        "lcoe_yuan_per_kwh": lcoe_val,
        "lcos_yuan_per_kwh": lcos_val,
        "levelized_cost_yuan_per_kwh": lc_val,
        "pv_revenue_yuan": pv_rev,
        "pv_energy_kwh": pv_energy,
        "total_interest_wan": float(np.sum(debt["interest_yuan"])) / 1e4,
        "total_debt_service_wan": float(np.sum(debt["debt_service_yuan"])) / 1e4,
        "min_dscr": float(np.nanmin(dscr_arr)) if np.any(has_ds) else None,
        "avg_dscr": float(np.nanmean(dscr_arr)) if np.any(has_ds) else None,
        "salvage_yuan": salvage_total,
        "cashflow_identity_max_resid_yuan": cf_identity_resid,
        "loan_repay_resid_yuan": repay_resid,
        "terminal_loan_balance_yuan": float(debt["ending_balance_yuan"].iloc[-1]),
        "lc_bridge_resid_yuan": bridge_resid,
    }
    return EvalResult(cfg=cfg, annual=annual, metrics=metrics)
