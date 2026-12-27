"""Unit tests for physical operating series, debt amortization schedules and input validation."""

from __future__ import annotations

import re

import numpy as np
import pytest

from renew_eval.cashflow import (
    annuity_payment,
    build_debt_schedule,
    build_physical_and_operating_series,
    discount_factors,
)
from renew_eval.config import (
    ASSET_BESS,
    REPAY_EQUAL_PRINCIPAL,
    MonteCarloConfig,
    ProjectEvalConfig,
)
from renew_eval.metrics import evaluate


def test_annuity_payment_closed_form_and_zero_rate():
    p, r, n = 112_000_000.0, 0.036, 10
    a = annuity_payment(p, r, n)
    expected = p * r / (1.0 - (1.0 + r) ** (-n))
    assert a == pytest.approx(expected, rel=1e-14, abs=1e-6)
    # Present value of level installments must equal initial loan principal P
    pv_sum = sum(a / ((1.0 + r) ** k) for k in range(1, n + 1))
    assert pv_sum == pytest.approx(p, abs=1e-4)
    # Zero interest degenerates to equal principal P/n
    assert annuity_payment(p, 0.0, n) == pytest.approx(p / n)
    assert annuity_payment(0.0, 0.05, 10) == 0.0
    with pytest.raises(ValueError):
        annuity_payment(p, 0.05, 0)


def test_discount_factors_exact_and_domain():
    df = discount_factors(0.05, 5)
    assert df.shape == (6,)
    assert df[0] == pytest.approx(1.0)
    assert df[1] == pytest.approx(1.0 / 1.05)
    assert df[5] == pytest.approx(1.0 / 1.05**5)
    with pytest.raises(ValueError):
        discount_factors(-1.0, 5)


def test_equal_annuity_schedule_totals_and_zero_terminal_balance(pv_cfg: ProjectEvalConfig):
    d = build_debt_schedule(pv_cfg)
    loan_p = pv_cfg.initial_capex_yuan * pv_cfg.debt_ratio
    m = pv_cfg.loan_years
    assert d["year"].tolist() == list(range(pv_cfg.life_years + 1))
    assert d.loc[0, "loan_inflow_yuan"] == pytest.approx(loan_p, abs=1e-6)
    assert np.all(d.loc[1:, "loan_inflow_yuan"] == 0.0)
    assert d.loc[0, "principal_yuan"] == 0.0 and d.loc[0, "interest_yuan"] == 0.0
    # Sum of principal repayments exactly repays borrowed principal
    assert float(d["principal_yuan"].sum()) == pytest.approx(loan_p, abs=1e-4)
    assert float(d.loc[m, "ending_balance_yuan"]) == 0.0
    assert float(d.loc[pv_cfg.life_years, "ending_balance_yuan"]) == 0.0
    # Post-maturity rows carry zero debt service
    assert np.all(d.loc[m + 1 :, "debt_service_yuan"].to_numpy() == 0.0)
    # Closed-form total interest = n*A - P (independent of iterative balance loop)
    a = annuity_payment(loan_p, pv_cfg.loan_annual_rate, m)
    tot_int_closed = m * a - loan_p
    assert float(d["interest_yuan"].sum()) == pytest.approx(tot_int_closed, abs=1e-4)
    assert float(d["interest_yuan"].sum() + d["principal_yuan"].sum()) == pytest.approx(
        float(d["debt_service_yuan"].sum()), abs=1e-4
    )


def test_equal_principal_schedule_closed_form_interest(pv_cfg: ProjectEvalConfig):
    from dataclasses import replace

    cfg = replace(pv_cfg, repay_method=REPAY_EQUAL_PRINCIPAL)
    d = build_debt_schedule(cfg)
    loan_p = cfg.initial_capex_yuan * cfg.debt_ratio
    r, m = cfg.loan_annual_rate, cfg.loan_years
    # Closed-form interest for equal principal: P*r*(n+1)/2
    int_closed = loan_p * r * (m + 1.0) / 2.0
    assert float(d["interest_yuan"].sum()) == pytest.approx(int_closed, abs=1e-4)
    for yr in range(1, m):
        assert d.loc[yr, "principal_yuan"] == pytest.approx(loan_p / m, abs=1e-6)
    assert d.loc[m, "ending_balance_yuan"] == 0.0
    # Interest declines year by year as balance amortizes
    ints = d.loc[1:m, "interest_yuan"].to_numpy()
    assert np.all(np.diff(ints) < 0.0)
    # Average interest principal balance cross-check via sum of arithmetic series
    sum_bal = sum(loan_p - (yr - 1) * loan_p / m for yr in range(1, m + 1))
    assert float(d["interest_yuan"].sum()) == pytest.approx(r * sum_bal, rel=1e-12, abs=1e-3)


def test_zero_loan_rate_and_zero_debt_behavior(pv_cfg: ProjectEvalConfig):
    from dataclasses import replace

    # Only when both loan rate and discount rate are 0% is equity NPV equal to project NPV
    cfg0 = replace(pv_cfg, loan_annual_rate=0.0, discount_rate=0.0, equity_discount_rate=0.0)
    res0 = evaluate(cfg0)
    m = pv_cfg.loan_years
    p = cfg0.initial_capex_yuan * cfg0.debt_ratio
    assert res0.metrics["total_interest_wan"] == pytest.approx(0.0, abs=1e-12)
    for yr in range(1, m + 1):
        assert res0.annual.loc[yr, "principal_yuan"] == pytest.approx(p / m, abs=1e-5)
        assert res0.annual.loc[yr, "debt_service_yuan"] == pytest.approx(p / m, abs=1e-5)
    assert res0.metrics["equity_npv_yuan"] == pytest.approx(res0.metrics["project_npv_yuan"], abs=1e-4)

    cfg_nd = replace(pv_cfg, debt_ratio=0.0)
    nd = evaluate(cfg_nd)
    assert nd.metrics["min_dscr"] is None and nd.metrics["avg_dscr"] is None
    assert nd.annual["dscr"].isna().all()
    assert np.allclose(nd.annual["equity_cf_yuan"], nd.annual["project_cf_yuan"], atol=1e-8)
    assert nd.metrics["project_npv_yuan"] == pytest.approx(
        evaluate(pv_cfg).metrics["project_npv_yuan"], abs=1e-6
    )
    assert nd.metrics["project_irr"] == pytest.approx(evaluate(pv_cfg).metrics["project_irr"], abs=1e-12)


def test_repay_method_does_not_change_unlevered_metrics(pv_cfg: ProjectEvalConfig):
    from dataclasses import replace

    a = evaluate(pv_cfg).metrics
    b = evaluate(replace(pv_cfg, repay_method=REPAY_EQUAL_PRINCIPAL)).metrics
    assert a["project_npv_yuan"] == pytest.approx(b["project_npv_yuan"], abs=1e-6)
    assert a["project_irr"] == pytest.approx(b["project_irr"], abs=1e-12)
    assert a["lcoe_yuan_per_kwh"] == pytest.approx(b["lcoe_yuan_per_kwh"], abs=1e-14)
    assert a["equity_npv_wan"] != pytest.approx(b["equity_npv_wan"], abs=1.0)


def test_pv_physical_series_hand_calc_and_escalation(pv_cfg: ProjectEvalConfig):
    p = build_physical_and_operating_series(pv_cfg)
    assert len(p) == pv_cfg.life_years and p.loc[0, "year"] == 1
    e1 = 50.0 * 1250.0 * 1000.0  # 62,500,000 kWh
    assert p.loc[0, "energy_out_kwh"] == pytest.approx(e1)
    assert p.loc[0, "charge_kwh"] == 0.0
    assert p.loc[0, "revenue_yuan"] == pytest.approx(e1 * 0.32)  # 20,000,000 yuan
    assert p.loc[0, "om_yuan"] == pytest.approx(40.0 * 50_000.0)  # 2,000,000 yuan
    assert p.loc[0, "cfads_yuan"] == pytest.approx(18_000_000.0)
    # Year t degradation factor = (1-d)^(t-1); year 2 = 62,500,000 * 0.995
    assert p.loc[1, "energy_out_kwh"] == pytest.approx(e1 * 0.995, abs=1e-6)

    from dataclasses import replace

    esc_cfg = replace(pv_cfg, price_escalation=0.03, om_escalation=0.02)
    pe = build_physical_and_operating_series(esc_cfg)
    ratio_rev = pe.loc[1, "revenue_yuan"] / pe.loc[0, "revenue_yuan"]
    assert ratio_rev == pytest.approx((1.0 - 0.005) * (1.0 + 0.03), rel=1e-13)
    ratio_om = pe.loc[1, "om_yuan"] / pe.loc[0, "om_yuan"]
    assert ratio_om == pytest.approx(1.02, rel=1e-13)
    assert pe.loc[24, "sale_price_yuan_per_kwh"] == pytest.approx(0.32 * 1.03**24, rel=1e-13)


def test_bess_efficiency_applied_once_and_charge_independent_of_eta(bess_cfg: ProjectEvalConfig):
    pb = build_physical_and_operating_series(bess_cfg)
    chg1 = 20.0 * 1000.0 * 0.90 * 1.0 * 330.0  # 5,940,000 kWh
    dis1 = chg1 * 0.88  # 5,227,200 kWh
    assert pb.loc[0, "charge_kwh"] == pytest.approx(chg1, abs=1e-6)
    assert pb.loc[0, "energy_out_kwh"] == pytest.approx(dis1, abs=1e-6)
    assert pb.loc[0, "charge_cost_yuan"] == pytest.approx(chg1 * 0.30, abs=1e-6)
    assert pb.loc[0, "revenue_yuan"] == pytest.approx(dis1 * 1.05, abs=1e-6)
    assert pb.loc[0, "om_yuan"] == pytest.approx(200_000.0, abs=1e-6)
    assert pb.loc[0, "cfads_yuan"] == pytest.approx(3_506_560.0, abs=1e-6)

    from dataclasses import replace

    for eta in (0.75, 0.80, 0.95):
        p_eta = build_physical_and_operating_series(replace(bess_cfg, round_trip_efficiency=eta))
        # Changing efficiency never changes meter-side AC charging energy or charge bill
        assert np.allclose(p_eta["charge_kwh"], pb["charge_kwh"], atol=1e-9)
        assert np.allclose(p_eta["charge_cost_yuan"], pb["charge_cost_yuan"], atol=1e-9)
        assert np.allclose(p_eta["energy_out_kwh"], pb["energy_out_kwh"] * (eta / 0.88), rtol=1e-13)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"asset_type": "风电"},
        {"life_years": 0},
        {"life_years": 41},
        {"life_years": 2.5},
        {"life_years": True},
        {"discount_rate": -0.06},
        {"discount_rate": 0.51},
        {"equity_discount_rate": -0.06},
        {"loan_annual_rate": -0.01},
        {"loan_annual_rate": 0.51},
        {"debt_ratio": -0.05},
        {"debt_ratio": 0.96},
        {"loan_years": 0},
        {"life_years": 20, "loan_years": 25},
        {"loan_years": True},
        {"repay_method": "先息后本"},
        {"salvage_rate": -0.01},
        {"salvage_rate": 0.6},
        {"degradation_rate": -0.01},
        {"degradation_rate": 0.15},
        {"price_escalation": -0.2},
        {"om_escalation": 0.5},
        {"capacity_mw": 0.0},
        {"full_load_hours": 0.0},
        {"full_load_hours": 3500.0},
        {"tariff_yuan_per_kwh": -0.01},
        {"unit_capex_yuan_per_w": 0.0},
        {"om_yuan_per_kw_year": -1.0},
    ],
)
def test_pv_invalid_configs_raise_chinese_value_error(kwargs: dict):
    from dataclasses import replace

    with pytest.raises(ValueError) as excinfo:
        replace(ProjectEvalConfig(), **kwargs)
    assert re.search(r"[\u4e00-\u9fff]", str(excinfo.value)), f"错误信息应为中文：{excinfo.value}"


@pytest.mark.parametrize(
    "overrides",
    [
        {"power_mw": 0.0},
        {"energy_mwh": 0.0},
        {"unit_capex_yuan_per_wh": -0.1},
        {"dod": 0.0},
        {"dod": 1.2},
        {"cycles_per_day": 0.05},
        {"cycles_per_day": 5.0},
        {"operating_days_per_year": 30},
        {"round_trip_efficiency": 0.40},
        {"round_trip_efficiency": 1.10},
        {"charge_price_yuan_per_kwh": -0.1},
        {"discharge_price_yuan_per_kwh": -0.1},
    ],
)
def test_bess_invalid_configs_raise_chinese_value_error(overrides: dict):
    cfg = ProjectEvalConfig(asset_type=ASSET_BESS)
    with pytest.raises(ValueError) as excinfo:
        cfg.with_updates(**overrides)
    assert re.search(r"[\u4e00-\u9fff]", str(excinfo.value))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_samples": 50},
        {"n_samples": 200_000},
        {"n_samples": 200.0},
        {"seed": -1},
        {"seed": 1.5},
        {"dist_type": "均匀分布"},
        {"price_tri": (1.2, 1.0, 1.3)},
        {"price_tri": (0.8, 1.0, 1.2, 1.4)},  # wrong tuple length
        {"price_cv": -0.01},
        {"gen_cv": 0.6},
        {"min_multiplier": 0.6},
    ],
)
def test_montecarlo_invalid_configs_raise(kwargs: dict):
    if "price_tri" in kwargs and len(kwargs["price_tri"]) != 3:
        with pytest.raises((ValueError, TypeError)):
            MonteCarloConfig(**kwargs)
        return
    with pytest.raises(ValueError) as excinfo:
        MonteCarloConfig(**kwargs)
    assert re.search(r"[\u4e00-\u9fff]", str(excinfo.value))


def test_negative_discount_rate_minus_five_pct_supported(pv_cfg: ProjectEvalConfig):
    res = evaluate(pv_cfg.with_updates(discount_rate=-0.05))
    cfs = res.annual["project_cf_yuan"].to_numpy()
    manual = sum(float(cfs[t]) / (0.95**t) for t in range(len(cfs)))
    assert res.metrics["project_npv_yuan"] == pytest.approx(manual, rel=1e-12)
