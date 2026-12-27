"""Energy generation / charge-discharge profiles and debt repayment schedules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ASSET_BESS, ASSET_PV, REPAY_ANNUITY, REPAY_EQUAL_PRINCIPAL, ProjectEvalConfig


def discount_factors(rate: float, n_years: int) -> np.ndarray:
    """Discount factors 1/(1+rate)^t for t = 0..n_years (row 0 is investment time t=0)."""
    if rate <= -1.0:
        raise ValueError(f"折现率必须大于 -1，当前为 {rate}")
    t = np.arange(n_years + 1, dtype=np.float64)
    return 1.0 / np.power(1.0 + float(rate), t)


def annuity_payment(principal: float, annual_rate: float, loan_years: int) -> float:
    """Level annual debt service payment A = P*r/(1-(1+r)^(-n)) (or P/n when r == 0)."""
    if principal <= 0:
        return 0.0
    if loan_years < 1:
        raise ValueError("贷款年限必须 ≥1 年")
    if annual_rate == 0:
        return float(principal / loan_years)
    if annual_rate < 0:
        raise ValueError("贷款利率不能为负")
    return float(principal * annual_rate / (1.0 - (1.0 + annual_rate) ** (-loan_years)))


def build_debt_schedule(cfg: ProjectEvalConfig) -> pd.DataFrame:
    """Build full debt schedule for rows t = 0..life_years.

    Columns:
        year, loan_inflow_yuan (t=0 drawdown only), opening_balance_yuan, principal_yuan,
        interest_yuan, debt_service_yuan, ending_balance_yuan, annuity_target_payment_yuan.

    Guarantees: principal sum equals loan principal to machine precision; final ending balance
    at loan maturity is exactly 0.0 (last installment absorbs float rounding).
    """
    n = cfg.life_years
    principal_total = float(cfg.initial_capex_yuan * cfg.debt_ratio)
    r = float(cfg.loan_annual_rate)
    m = cfg.loan_years

    arr_loan_in = np.zeros(n + 1, dtype=np.float64)
    arr_open = np.zeros(n + 1, dtype=np.float64)
    arr_prin = np.zeros(n + 1, dtype=np.float64)
    arr_int = np.zeros(n + 1, dtype=np.float64)
    arr_ds = np.zeros(n + 1, dtype=np.float64)
    arr_close = np.zeros(n + 1, dtype=np.float64)
    arr_annuity_a = np.zeros(n + 1, dtype=np.float64)

    target_a = annuity_payment(principal_total, r, m) if cfg.repay_method == REPAY_ANNUITY else 0.0

    bal = principal_total
    arr_loan_in[0] = principal_total
    arr_close[0] = principal_total
    for yr in range(1, n + 1):
        arr_open[yr] = bal
        if yr <= m and principal_total > 0.0:
            interest = bal * r
            if cfg.repay_method == REPAY_ANNUITY:
                arr_annuity_a[yr] = target_a
                principal_pay = target_a - interest
            elif cfg.repay_method == REPAY_EQUAL_PRINCIPAL:
                principal_pay = principal_total / m
            else:  # config validation already guards, kept defensive
                raise ValueError(f"不支持的还款方式：{cfg.repay_method}")
            # Last loan installment repays exact remaining principal to zero out balance
            if yr == m:
                principal_pay = bal
            principal_pay = min(bal, max(0.0, principal_pay))
            arr_int[yr] = interest
            arr_prin[yr] = principal_pay
            arr_ds[yr] = principal_pay + interest
            bal = max(0.0, bal - principal_pay)
            if yr == m:
                bal = 0.0
        arr_close[yr] = bal

    return pd.DataFrame(
        {
            "year": np.arange(n + 1, dtype=int),
            "loan_inflow_yuan": arr_loan_in,
            "opening_balance_yuan": arr_open,
            "principal_yuan": arr_prin,
            "interest_yuan": arr_int,
            "debt_service_yuan": arr_ds,
            "ending_balance_yuan": arr_close,
            "annuity_target_payment_yuan": arr_annuity_a,
        }
    )


def build_physical_and_operating_series(cfg: ProjectEvalConfig) -> pd.DataFrame:
    """Annual generation (PV) or charge/discharge energy (BESS), prices and costs for t = 1..N.

    Efficiency convention: E_discharge_AC = E_charge_AC * round_trip_efficiency (applied once).
    Degradation factor in year t (1-indexed): (1 - degradation_rate)^(t-1), so year 1 = 1.0.
    """
    t = np.arange(1, cfg.life_years + 1, dtype=np.float64)
    factor = np.power(1.0 - cfg.degradation_rate, t - 1.0)
    price_factor = np.power(1.0 + cfg.price_escalation, t - 1.0)
    om_factor = np.power(1.0 + cfg.om_escalation, t - 1.0)

    if cfg.asset_type == ASSET_PV:
        gen_kwh = cfg.capacity_mw * cfg.full_load_hours * 1000.0 * factor
        charge_kwh = np.zeros_like(gen_kwh)
        discharge_kwh = gen_kwh
        sale_price = cfg.tariff_yuan_per_kwh * price_factor
        revenue_yuan = discharge_kwh * sale_price
        charge_cost_yuan = np.zeros_like(revenue_yuan)
        energy_cost_label_price = sale_price
    elif cfg.asset_type == ASSET_BESS:
        charge_kwh = (
            cfg.energy_mwh
            * 1000.0
            * cfg.dod
            * cfg.cycles_per_day
            * float(cfg.operating_days_per_year)
            * factor
        )
        discharge_kwh = charge_kwh * cfg.round_trip_efficiency
        discharge_price = cfg.discharge_price_yuan_per_kwh * price_factor
        charge_price = cfg.charge_price_yuan_per_kwh * price_factor
        revenue_yuan = discharge_kwh * discharge_price
        charge_cost_yuan = charge_kwh * charge_price
        energy_cost_label_price = discharge_price
    else:  # pragma: no cover
        raise ValueError(f"未知项目类型 {cfg.asset_type}")

    om_yuan = cfg.om_year1_yuan * om_factor
    cfads_yuan = revenue_yuan - charge_cost_yuan - om_yuan

    return pd.DataFrame(
        {
            "year": np.arange(1, cfg.life_years + 1, dtype=int),
            "capacity_retention": factor,
            "charge_kwh": charge_kwh,
            "energy_out_kwh": discharge_kwh,
            "sale_price_yuan_per_kwh": energy_cost_label_price,
            "revenue_yuan": revenue_yuan,
            "charge_cost_yuan": charge_cost_yuan,
            "om_yuan": om_yuan,
            "cfads_yuan": cfads_yuan,
        }
    )
