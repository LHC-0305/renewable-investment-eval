"""Hand-calculation tests for NPV, IRR, payback, LCOE, LCOS and exact bridge identities."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from renew_eval.config import ASSET_PV, ProjectEvalConfig
from renew_eval.metrics import (
    evaluate,
    irr_bisect,
    irr_vectorized,
    lcoe,
    lcos,
    npv,
    payback_period,
)


def _toy_cfg(**kw) -> ProjectEvalConfig:
    base = ProjectEvalConfig(
        asset_type=ASSET_PV,
        life_years=4,
        discount_rate=0.10,
        equity_discount_rate=0.10,
        salvage_rate=0.0,
        price_escalation=0.0,
        om_escalation=0.0,
        capacity_mw=10.0,
        full_load_hours=1000.0,
        tariff_yuan_per_kwh=0.60,
        unit_capex_yuan_per_w=2.0,
        om_yuan_per_kw_year=50.0,
        degradation_rate=0.0,
        debt_ratio=0.0,
        loan_years=2,
    )
    return replace(base, **kw) if kw else base


def test_toy_four_year_npv_lcoe_and_payback_40_over_11():
    """4 年手算模型：投资 2000 万、年收入 600 万、年运维 50 万、CFADS 550 万、r=10%。
    静态回收期 = 3 + 350/550 = 40/11 年（分数精确解）；4 年内动态累计折现未转正 → 动态回收期 None。
    """
    res = evaluate(_toy_cfg())
    m = res.metrics
    assert m["capex_yuan"] == pytest.approx(20_000_000.0)
    assert m["year1_revenue_wan"] == pytest.approx(600.0)
    assert m["year1_om_wan"] == pytest.approx(50.0)
    assert m["year1_cfads_wan"] == pytest.approx(550.0)

    # Independent literal discount denominators 1.1^t (not using discount_factors helper)
    denoms = [1.1, 1.21, 1.331, 1.4641]
    hand_npv = -20_000_000.0 + sum(5_500_000.0 / d for d in denoms)
    assert m["project_npv_yuan"] == pytest.approx(hand_npv, rel=1e-13, abs=1e-6)
    assert m["equity_npv_yuan"] == pytest.approx(hand_npv, rel=1e-13, abs=1e-6)

    assert m["project_static_payback_years"] == pytest.approx(40.0 / 11.0, rel=1e-13)
    assert m["project_dynamic_payback_years"] is None
    cum_pv = -20_000_000.0 + sum(5_500_000.0 / d for d in denoms)
    assert cum_pv < 0.0

    # LCOE independent formula: CAPEX / PV(E) + OM / E
    af = sum(1.0 / d for d in denoms)
    hand_lcoe = 20_000_000.0 / (10_000_000.0 * af) + 500_000.0 / 10_000_000.0
    assert m["lcoe_yuan_per_kwh"] == pytest.approx(hand_lcoe, rel=1e-13, abs=1e-15)


def test_npv_direct_values_and_domain():
    assert npv(0.0, [-100.0, 50.0, 50.0]) == pytest.approx(0.0, abs=1e-12)
    assert npv(0.10, [-100.0, 110.0]) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        npv(-1.0, [-100.0, 110.0])
    with pytest.raises(ValueError):
        npv(0.05, np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError):
        npv(0.05, np.array([]))


def test_irr_exact_closed_form_roots():
    assert irr_bisect([-100.0, 110.0]) == pytest.approx(0.10, abs=1e-11)
    assert irr_bisect([-100.0, 121.0]) == pytest.approx(0.21, abs=1e-11)
    assert irr_bisect([-100.0, 0.0, 121.0]) == pytest.approx(0.10, abs=1e-11)
    # Bracket expansion beyond 100%: [-1, 100] has exact root r = 99.0 (9900%)
    assert irr_bisect([-1.0, 100.0]) == pytest.approx(99.0, rel=1e-10)
    cfs = [-1000.0, 300.0, 420.0, 500.0]
    r_star = irr_bisect(cfs)
    assert r_star is not None and abs(npv(r_star, cfs)) < 1e-5


@pytest.mark.parametrize(
    "cfs",
    [
        [-100.0, 50.0, 50.0],  # undiscounted sum == 0 (NPV(0)=0) -> not positive investment recovery
        [-100.0, 40.0, 40.0],  # undiscounted sum < 0
        [100.0, -110.0],  # initial inflow (borrowing-like) -> excluded by convention
        [-100.0, float("nan")],
        [-100.0],
    ],
)
def test_irr_returns_none_for_nonpositive_recovery_or_invalid(cfs):
    assert irr_bisect(cfs) is None


def test_irr_rejects_multiple_positive_roots_real_example():
    """三重正根现金流 [-100, 360, -431, 171.6]：CF0<0 且未折现净回收 +0.6>0 均满足常规前提，
    但在 r=10%、20%、30% 三处 NPV 同时精确为 0！模型必须识别多根并返回 None，拒绝给出误导性单根。
    """
    cfs = [-100.0, 360.0, -431.0, 171.6]
    for r_root in (0.10, 0.20, 0.30):
        assert npv(r_root, cfs) == pytest.approx(0.0, abs=1e-10)
    assert sum(cfs) > 0.0  # passes naive positive-undiscounted-sum precondition yet has 3 positive roots!
    assert irr_bisect(cfs) is None
    # Non-conventional two-root stream with NPV(0)<0 is also honestly rejected
    assert irr_bisect([-100.0, 230.0, -132.0]) is None


def test_irr_vectorized_agrees_with_bisect_on_conventional_roots():
    rng = np.random.default_rng(123)
    capex = 100_000_000.0
    rows = rng.uniform(0.4, 1.6, size=(240, 15)) * 12_000_000.0
    cfs = np.column_stack([-np.full(240, capex), rows])
    vec = irr_vectorized(cfs)
    compared = 0
    for i in range(cfs.shape[0]):
        b = irr_bisect(cfs[i])
        if b is not None:
            assert np.isfinite(vec[i])
            assert abs(vec[i] - b) < 1e-10
            assert abs(npv(vec[i], cfs[i])) < 1e-3
            compared += 1
    assert compared > 180

    # Non-positive sum rows must be NaN in vectorized solver
    bad = np.array([[-100.0, 20.0, 20.0], [-100.0, 80.0, 90.0]])
    v_bad = irr_vectorized(bad)
    assert np.isnan(v_bad[0]) and np.isfinite(v_bad[1])
    with pytest.raises(ValueError):
        irr_vectorized(np.array([1.0, 2.0]))


def test_payback_period_hand_values_and_edge_cases():
    assert payback_period([-100.0, 50.0, 60.0]) == pytest.approx(1.0 + 50.0 / 60.0, rel=1e-14)
    assert payback_period([-100.0, 110.0], rate=0.10) == pytest.approx(
        1.0, abs=1e-12
    )  # exact integer year payback
    assert payback_period([-100.0, 50.0, 50.0]) == pytest.approx(2.0, abs=1e-12)
    assert payback_period([-100.0, 20.0, 20.0]) is None
    assert payback_period([-100.0, -10.0, 500.0]) == pytest.approx(
        1.22, abs=1e-14
    )  # (2-1) + (100+10)/500 = 1.22
    assert payback_period([100.0, -50.0]) == 0.0
    with pytest.raises(ValueError):
        payback_period([100.0])
    with pytest.raises(ValueError):
        payback_period([-100.0, 110.0], rate=-1.0)


@pytest.mark.parametrize(
    "rate",
    [0.06, 0.09],
)
@pytest.mark.parametrize("method", ["等额本息", "等额本金"])
def test_modigliani_miller_no_tax_loan_pricing_theorem(pv_cfg: ProjectEvalConfig, rate: float, method: str):
    """无税 MM 定理数值判据：当全投资与资本金折现率同为 r 时，
    1) NPV_eq = NPV_proj + PV(借款流入 − 本息合计, r)（线性可加恒等式）；
    2) 当贷款利率 == r 时，贷款本息现值恰等于本金，因此 NPV_eq == NPV_proj（平价债务无杠杆净现值溢价）；
    3) 贷款利率 < r 时 NPV_eq > NPV_proj；贷款利率 > r 时 NPV_eq < NPV_proj。
    """
    cfg_eq = pv_cfg.with_updates(discount_rate=rate, equity_discount_rate=rate, repay_method=method)
    r_disc = rate
    for lr, expected_relation in (
        (rate, "eq"),
        (max(0.01, rate - 0.03), "gt"),
        (min(0.45, rate + 0.03), "lt"),
    ):
        cfg = cfg_eq.with_updates(loan_annual_rate=lr)
        res = evaluate(cfg)
        m = res.metrics
        ann = res.annual
        # Independent discounting loop for net financing cash flows (loan inflow minus principal & interest)
        pv_fin = 0.0
        for t in range(1, len(ann)):
            net_fin_t = (
                float(ann.loc[t, "loan_inflow_yuan"])
                - float(ann.loc[t, "principal_yuan"])
                - float(ann.loc[t, "interest_yuan"])
            )
            pv_fin += net_fin_t / ((1.0 + r_disc) ** t)
        pv_fin += float(ann.loc[0, "loan_inflow_yuan"])  # t = 0 drawdown
        assert m["equity_npv_yuan"] == pytest.approx(m["project_npv_yuan"] + pv_fin, rel=1e-12, abs=1e-3)

        if expected_relation == "eq":
            assert abs(m["equity_npv_yuan"] - m["project_npv_yuan"]) < 1e-3
        elif expected_relation == "gt":
            assert m["equity_npv_yuan"] > m["project_npv_yuan"] + 1e4
        else:
            assert m["equity_npv_yuan"] < m["project_npv_yuan"] - 1e4


def test_leverage_effect_on_equity_irr(pv_cfg: ProjectEvalConfig):
    m_low_debt_cost = evaluate(pv_cfg.with_updates(loan_annual_rate=0.036)).metrics
    assert m_low_debt_cost["project_irr"] > 0.036
    assert m_low_debt_cost["equity_irr"] is not None
    assert m_low_debt_cost["equity_irr"] > m_low_debt_cost["project_irr"]  # 14.22% > 9.73%

    m_expensive_debt = evaluate(pv_cfg.with_updates(loan_annual_rate=0.12)).metrics
    if m_expensive_debt["equity_irr"] is not None:
        assert m_expensive_debt["equity_irr"] < m_expensive_debt["project_irr"]


def test_cashflow_and_bridge_identities_across_configs(
    pv_cfg: ProjectEvalConfig, bess_cfg: ProjectEvalConfig
):
    configs = [
        pv_cfg,
        pv_cfg.with_updates(
            price_escalation=0.04, om_escalation=0.02, salvage_rate=0.08, degradation_rate=0.008
        ),
        pv_cfg.with_updates(debt_ratio=0.9, loan_years=pv_cfg.life_years, repay_method="等额本金"),
        bess_cfg,
        bess_cfg.with_updates(price_escalation=0.03, om_escalation=0.015, salvage_rate=0.05, debt_ratio=0.5),
    ]
    for cfg in configs:
        res = evaluate(cfg)
        ann = res.annual
        m = res.metrics
        # Zero NaN in all monetary flow columns; capex and salvage strictly localized at t=0 and t=N
        for col in (
            "project_cf_yuan",
            "equity_cf_yuan",
            "cfads_yuan",
            "capex_yuan",
            "salvage_yuan",
            "revenue_yuan",
            "om_yuan",
        ):
            assert np.all(np.isfinite(ann[col].to_numpy())), f"Column {col} contains non-finite values"
        assert ann["capex_yuan"].iloc[0] == pytest.approx(cfg.initial_capex_yuan)
        assert np.all(ann["capex_yuan"].iloc[1:].to_numpy() == 0.0)
        assert np.all(ann["salvage_yuan"].iloc[:-1].to_numpy() == 0.0)
        assert ann["salvage_yuan"].iloc[-1] == pytest.approx(cfg.initial_capex_yuan * cfg.salvage_rate)
        assert ann["sale_price_yuan_per_kwh"].isna().iloc[0]
        assert not ann["sale_price_yuan_per_kwh"].isna().iloc[1:].any()
        # DSCR non-null iff debt service > 0
        ds_mask = ann["debt_service_yuan"].to_numpy() > 1e-9
        assert np.array_equal(np.isfinite(ann["dscr"].to_numpy()), ds_mask)

        assert m["cashflow_identity_max_resid_yuan"] < 1e-4
        assert m["loan_repay_resid_yuan"] < 1e-4
        assert m["terminal_loan_balance_yuan"] == 0.0
        assert abs(m["lc_bridge_resid_yuan"]) < 1e-3

        # Independently verify bridge identity NPV = PV(revenue) - LC * PV(energy) using metrics dict PVs
        lc_val = m["levelized_cost_yuan_per_kwh"]
        hand_bridge_npv = m["pv_revenue_yuan"] - lc_val * m["pv_energy_kwh"]
        assert m["project_npv_yuan"] == pytest.approx(hand_bridge_npv, abs=1e-3)

        # Sum of undiscounted equity CF equals sum of project CF minus total interest
        sum_p = float(ann["project_cf_yuan"].sum())
        sum_e = float(ann["equity_cf_yuan"].sum())
        tot_int = m["total_interest_wan"] * 1e4
        assert sum_e == pytest.approx(sum_p - tot_int, abs=1e-3)


def test_lcoe_independent_of_selling_price_and_lcos_independent_of_discharge_price(pv_cfg, bess_cfg):
    l_a = evaluate(pv_cfg.with_updates(tariff_yuan_per_kwh=0.20)).metrics["lcoe_yuan_per_kwh"]
    l_b = evaluate(pv_cfg.with_updates(tariff_yuan_per_kwh=0.80)).metrics["lcoe_yuan_per_kwh"]
    assert l_a == pytest.approx(l_b, rel=1e-14)  # LCOE is pure cost, never depends on tariff

    lc_a = evaluate(bess_cfg.with_updates(discharge_price_yuan_per_kwh=0.50)).metrics["lcos_yuan_per_kwh"]
    lc_b = evaluate(bess_cfg.with_updates(discharge_price_yuan_per_kwh=1.80)).metrics["lcos_yuan_per_kwh"]
    assert lc_a == pytest.approx(
        lc_b, rel=1e-14
    )  # LCOS is pure cost, never depends on discharge revenue price


def test_lcoe_zero_discount_limit_and_closed_form(pv_cfg: ProjectEvalConfig, bess_cfg: ProjectEvalConfig):
    # Flat no-degradation PV closed form + r -> 0 limit: (I/25 + 200万) / 6250万 = 0.1344 元/kWh exact!
    pv_flat = pv_cfg.with_updates(degradation_rate=0.0, om_escalation=0.0, price_escalation=0.0)
    res_flat = evaluate(pv_flat)
    r, n = pv_flat.discount_rate, pv_flat.life_years
    af = (1.0 - (1.0 + r) ** (-n)) / r
    lcoe_closed = (160_000_000.0 + 2_000_000.0 * af) / (62_500_000.0 * af)
    assert res_flat.metrics["lcoe_yuan_per_kwh"] == pytest.approx(lcoe_closed, rel=1e-13)

    res_zero_r = evaluate(pv_flat.with_updates(discount_rate=1e-10))
    lcoin_limit = (160_000_000.0 / 25.0 + 2_000_000.0) / 62_500_000.0
    assert lcoin_limit == pytest.approx(0.1344, abs=1e-15)
    assert res_zero_r.metrics["lcoe_yuan_per_kwh"] == pytest.approx(0.1344, abs=1e-9)

    # Flat BESS closed-form LCOS
    b_flat = bess_cfg.with_updates(degradation_rate=0.0, om_escalation=0.0, price_escalation=0.0)
    bf = evaluate(b_flat).metrics
    chg_yuan = 5_940_000.0 * 0.30
    afb = (1.0 - (1.0 + b_flat.discount_rate) ** (-b_flat.life_years)) / b_flat.discount_rate
    lcos_closed = (24_000_000.0 + (200_000.0 + chg_yuan) * afb) / (5_227_200.0 * afb)
    assert bf["lcos_yuan_per_kwh"] == pytest.approx(lcos_closed, rel=1e-13, abs=1e-15)


def test_salvage_value_exact_npv_and_lcoe_delta(pv_cfg: ProjectEvalConfig):
    s0 = evaluate(pv_cfg.with_updates(salvage_rate=0.0)).metrics
    s10 = evaluate(pv_cfg.with_updates(salvage_rate=0.10)).metrics
    n, r = pv_cfg.life_years, pv_cfg.discount_rate
    pv_salv = 0.10 * s0["capex_yuan"] / ((1.0 + r) ** n)
    assert s10["project_npv_yuan"] - s0["project_npv_yuan"] == pytest.approx(pv_salv, rel=1e-12, abs=1e-4)
    assert s0["lcoe_yuan_per_kwh"] - s10["lcoe_yuan_per_kwh"] == pytest.approx(
        pv_salv / s0["pv_energy_kwh"], rel=1e-12, abs=1e-15
    )


def test_lcoe_lcos_direct_function_validations():
    with pytest.raises(ValueError):
        lcoe(100.0, [10.0, 10.0], [100.0], 0.05)  # mismatched length
    with pytest.raises(ValueError):
        lcoe(100.0, [0.0, 0.0], [0.0, 0.0], 0.05)  # zero energy denominator
    with pytest.raises(ValueError):
        lcoe(100.0, [1.0], [-5.0], 0.05)  # negative energy
    with pytest.raises(ValueError):
        lcos(100.0, [10.0], [5.0, 5.0], [100.0, 100.0], 0.05)  # mismatched shape
    with pytest.raises(ValueError):
        lcos(100.0, [10.0], [5.0], [0.0], 0.05)  # zero discharge denominator
