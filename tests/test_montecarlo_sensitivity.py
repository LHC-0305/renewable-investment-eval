"""Unit tests for tornado sensitivity, 2D parameter grids and Monte Carlo simulation statistics."""

from __future__ import annotations

import numpy as np
import pytest

from renew_eval.config import DIST_NORMAL, DIST_TRIANGULAR, MonteCarloConfig, ProjectEvalConfig
from renew_eval.metrics import evaluate
from renew_eval.montecarlo import run_monte_carlo
from renew_eval.sensitivity import compute_2d_heatmap, compute_tornado


def _row(tor, field: str):
    return tor.loc[tor["field"] == field].iloc[0]


def test_tornado_pv_base_symmetry_and_exact_capex(pv_cfg: ProjectEvalConfig):
    tor = compute_tornado(pv_cfg, swing=0.20)
    assert len(tor) == 6
    spans = tor["impact_span"].to_numpy()
    assert np.all(np.diff(spans) >= -1e-12)  # ascending impact_span so barh places largest on top
    assert tor.attrs["target_metric"] == "project_npv_wan"

    # Price and full-load hours both scale revenue linearly by 1±20% -> exact symmetric ΔNPV!
    t_row = _row(tor, "tariff_yuan_per_kwh")
    h_row = _row(tor, "full_load_hours")
    assert t_row["low_delta"] < 0.0 and h_row["low_delta"] < 0.0
    assert t_row["low_delta"] == pytest.approx(h_row["low_delta"], abs=1e-6)
    assert t_row["high_delta"] == pytest.approx(h_row["high_delta"], abs=1e-6)
    # PV revenue present value = 244,444,274.34 元 -> 20% = 48,888,854.87 元 = 4,888.8855 万元
    assert t_row["high_delta"] == pytest.approx(4888.885487, abs=1e-3)
    assert round(t_row["high_delta"], 2) == pytest.approx(4888.89)
    assert t_row["low_range_text"] == "0.256 元/kWh" and t_row["high_range_text"] == "0.384 元/kWh"

    # CAPEX ±20% of 16,000 万元 = ±3,200 万元 exact; span = 6,400 万元 exact!
    c_row = _row(tor, "unit_capex_yuan_per_w")
    assert c_row["low_delta"] == pytest.approx(3200.0, abs=1e-8)
    assert c_row["high_delta"] == pytest.approx(-3200.0, abs=1e-8)
    assert c_row["impact_span"] == pytest.approx(6400.0, abs=1e-8)

    # OM ±20% symmetric around zero
    o_row = _row(tor, "om_yuan_per_kw_year")
    assert o_row["low_delta"] > 0.0 > o_row["high_delta"]
    assert abs(o_row["low_delta"] + o_row["high_delta"]) < 1e-6

    # Discount rate absolute ±1pp: convexity of PV implies rate cut gain (2183.56) > rate hike loss (1886.43)
    d_row = _row(tor, "discount_rate")
    assert d_row["low_value"] == pytest.approx(0.05, abs=1e-12)
    assert d_row["high_value"] == pytest.approx(0.07, abs=1e-12)
    assert round(d_row["low_delta"], 2) == pytest.approx(2183.56)
    assert round(d_row["high_delta"], 2) == pytest.approx(-1886.43)
    assert d_row["low_delta"] > abs(d_row["high_delta"]) > 0.0


def test_tornado_bess_lcos_cost_purity(bess_cfg: ProjectEvalConfig):
    """LCOS 是成本口径：放电收益单价 ±20% 对 LCOS 的影响必须严格为 0，而充电购电价降低使 LCOS 降低。"""
    tor = compute_tornado(bess_cfg, target_metric="levelized_cost_yuan_per_kwh")
    assert tor.attrs["target_unit"] == "元/kWh"
    dp = _row(tor, "discharge_price_yuan_per_kwh")
    assert dp["impact_span"] == pytest.approx(0.0, abs=1e-14)
    assert abs(dp["low_delta"]) < 1e-12 and abs(dp["high_delta"]) < 1e-12

    cp = _row(tor, "charge_price_yuan_per_kwh")
    assert cp["low_delta"] < 0.0 < cp["high_delta"]  # low charge price reduces LCOS
    cx = _row(tor, "unit_capex_yuan_per_wh")
    assert cx["low_delta"] < 0.0 < cx["high_delta"]  # low CAPEX reduces LCOS


@pytest.mark.parametrize("target", ["project_npv_wan", "equity_npv_wan", "levelized_cost_yuan_per_kwh"])
@pytest.mark.parametrize("asset_kind", ["pv", "bess"])
def test_tornado_all_targets_valid(pv_cfg, bess_cfg, target, asset_kind):
    cfg = pv_cfg if asset_kind == "pv" else bess_cfg
    tor = compute_tornado(cfg, target_metric=target, swing=0.15)
    assert len(tor) == 6 and tor["impact_span"].is_monotonic_increasing
    if target == "project_npv_wan":
        assert float(tor["base_target"].iloc[0]) == pytest.approx(
            evaluate(cfg).metrics["project_npv_wan"], rel=1e-12
        )


def test_tornado_and_2d_validation_errors(pv_cfg: ProjectEvalConfig):
    with pytest.raises(ValueError):
        compute_tornado(pv_cfg, swing=0.005)
    with pytest.raises(ValueError):
        compute_tornado(pv_cfg, swing=0.6)
    with pytest.raises(ValueError):
        compute_tornado(pv_cfg, target_metric="not_a_metric")
    with pytest.raises(ValueError):
        compute_2d_heatmap(pv_cfg, "tariff_yuan_per_kwh", "tariff_yuan_per_kwh")
    with pytest.raises(ValueError):
        compute_2d_heatmap(pv_cfg, "nonexistent", "tariff_yuan_per_kwh")
    with pytest.raises(ValueError):
        compute_2d_heatmap(pv_cfg, "tariff_yuan_per_kwh", "unit_capex_yuan_per_w", target_metric="bad")


def test_2d_grid_linearity_and_center_matches_base(pv_cfg: ProjectEvalConfig):
    rv = [0.256, 0.32, 0.384]
    cv = [2.6, 2.9, 3.2, 3.5, 3.8]
    df = compute_2d_heatmap(
        pv_cfg, "tariff_yuan_per_kwh", "unit_capex_yuan_per_w", row_values=rv, col_values=cv
    )
    assert df.shape == (3, 5)
    assert list(df.index) == pytest.approx(rv)
    assert list(df.columns) == pytest.approx(cv)
    vals = df.to_numpy()
    # Adjacent EPC step +0.30 元/W on 50 MW (50,000,000 W) adds exactly 15,000,000 元 = 1,500 万元 CAPEX
    for i in range(3):
        for j in range(4):
            assert vals[i, j] - vals[i, j + 1] == pytest.approx(1500.0, abs=1e-6)
    # Adjacent tariff step +0.064 元/kWh (+25% vs 0.256, +20% vs 0.32) -> constant NPV step = PV(0.064*E_t)
    assert vals[1, 2] - vals[0, 2] == pytest.approx(4888.885487, abs=1e-3)
    assert vals[2, 2] - vals[1, 2] == pytest.approx(vals[1, 2] - vals[0, 2], abs=1e-6)
    # Center cell (tariff 0.32, EPC 3.20) equals deterministic base NPV
    assert vals[1, 2] == pytest.approx(evaluate(pv_cfg).metrics["project_npv_wan"], abs=1e-6)
    assert df.attrs["row_label"] and df.attrs["col_label"]


def test_mc_reproducibility_and_quantile_consistency(mc_base):
    mc2 = run_monte_carlo(mc_base.cfg, mc_base.mc_cfg)
    assert mc2.samples.equals(mc_base.samples)  # exact frame equality with same seed & params
    assert mc2.summary == mc_base.summary

    mc_other = run_monte_carlo(mc_base.cfg, MonteCarloConfig(n_samples=2000, seed=43))
    assert not np.allclose(mc_other.samples["npv_wan"], mc_base.samples["npv_wan"])

    s = mc_base.summary
    df = mc_base.samples
    assert len(df) == 2000 and df["sample_id"].iloc[0] == 1 and df["sample_id"].iloc[-1] == 2000
    assert np.all(np.isfinite(df["npv_wan"])) and np.all(np.isfinite(df["levelized_cost_yuan_per_kwh"]))
    assert s["npv_p5_wan"] <= s["npv_p10_wan"] <= s["npv_p50_wan"] <= s["npv_p90_wan"] <= s["npv_p95_wan"]
    assert s["prob_npv_negative"] == pytest.approx(float(np.mean(df["npv_wan"].to_numpy() < 0.0)), abs=1e-15)
    assert s["prob_npv_negative_pct"] == pytest.approx(s["prob_npv_negative"] * 100.0, abs=1e-12)
    assert s["irr_valid_pct"] == pytest.approx(float(df["irr"].notna().mean() * 100.0), abs=1e-12)
    finite_irr = df.loc[df["irr"].notna(), "irr_pct"].to_numpy()
    if finite_irr.size:
        assert s["irr_p10_pct"] <= s["irr_p50_pct"] <= s["irr_p90_pct"]
        assert min(finite_irr) <= s["irr_p10_pct"] <= s["irr_p90_pct"] <= max(finite_irr)


def test_mc_empirical_multipliers_match_theoretical_means(mc_base):
    s = mc_base.mc_cfg
    df = mc_base.samples
    for col, tri in (("price_mult", s.price_tri), ("gen_mult", s.gen_tri), ("capex_mult", s.capex_tri)):
        arr = df[col].to_numpy()
        mu_theory = (tri[0] + tri[1] + tri[2]) / 3.0
        se = float(np.std(arr, ddof=1)) / np.sqrt(len(arr))
        assert (
            abs(float(np.mean(arr)) - mu_theory) < 4.0 * se
        )  # within 4 standard errors (fixed seed deterministic)
        assert np.min(arr) >= s.min_multiplier
        assert np.min(arr) >= tri[0] - 1e-12 and np.max(arr) <= tri[2] + 1e-12  # triangular support respected


def test_mc_closed_form_analytic_expectation_and_mode_bias(mc_base, pv_cfg: ProjectEvalConfig):
    """独立闭式复核 E[NPV]：不使用 montecarlo.py 的折现代码，直接用纯 Python 几何折现循环独立计算。
    同时验证默认造价三角分布 (0.90,1.00,1.12) 均值 1.006667 带来的 E[NPV] 相对基准 NPV 的精确下移 106.6667 万元。
    """
    m = evaluate(pv_cfg).metrics
    r, n = pv_cfg.discount_rate, pv_cfg.life_years
    # Base series hand reconstruction from metrics' PV ratio
    pv_rev_base = m["pv_revenue_yuan"]
    om1 = 2_000_000.0
    pv_om = sum(om1 / ((1.0 + r) ** t) for t in range(1, n + 1))
    capex0 = 160_000_000.0
    mu_p = (0.85 + 1.0 + 1.15) / 3.0
    mu_g = (0.90 + 1.0 + 1.10) / 3.0
    mu_c = (0.90 + 1.0 + 1.12) / 3.0
    hand_exp_yuan = mu_p * mu_g * pv_rev_base - pv_om - mu_c * capex0
    s = mc_base.summary
    assert s["expected_npv_closed_form_wan"] * 1e4 == pytest.approx(hand_exp_yuan, rel=1e-12, abs=1e-3)

    # Shift from deterministic NPV is purely (mu_c - 1)*CAPEX discounted difference
    expected_shift_wan = (mu_c - 1.0) * 16_000.0
    shift_actual = m["project_npv_wan"] - s["expected_npv_closed_form_wan"]
    assert shift_actual == pytest.approx(expected_shift_wan, abs=1e-6)
    assert round(expected_shift_wan, 2) == pytest.approx(106.67)
    assert s["is_five_sigma_consistent"] is True
    # Sample mean differs from analytic expectation by ~0.64 SE (well within 5 sigma)
    z_score = abs(s["mean_minus_closed_form_wan"]) / s["npv_se_wan"]
    assert 0.0 <= z_score < 5.0


def test_mc_symmetric_means_make_expected_npv_equal_deterministic(pv_cfg: ProjectEvalConfig):
    """当三个乘数的期望都为 1 时，线性 NPV 模型的期望 E[NPV] 必须精确等于确定性基准 NPV（数学恒等）。"""
    mc = run_monte_carlo(
        pv_cfg,
        MonteCarloConfig(
            n_samples=1500,
            seed=7,
            dist_type=DIST_TRIANGULAR,
            price_tri=(0.85, 1.0, 1.15),
            gen_tri=(0.90, 1.0, 1.10),
            capex_tri=(0.90, 1.0, 1.10),  # symmetric now -> mean 1.000000
        ),
    )
    det_npv_wan = evaluate(pv_cfg).metrics["project_npv_wan"]
    assert mc.summary["expected_npv_closed_form_wan"] == pytest.approx(det_npv_wan, abs=1e-8)
    assert mc.summary["is_five_sigma_consistent"] is True


@pytest.mark.parametrize("fixture_name", ["pv_cfg", "stress_cfg"])
def test_mc_normal_cv_zero_reduces_to_deterministic(request, fixture_name):
    cfg: ProjectEvalConfig = request.getfixturevalue(fixture_name)
    mc = run_monte_carlo(
        cfg,
        MonteCarloConfig(
            n_samples=300, seed=99, dist_type=DIST_NORMAL, price_cv=0.0, gen_cv=0.0, capex_cv=0.0
        ),
    )
    det = evaluate(cfg).metrics
    assert np.all(mc.samples["price_mult"].to_numpy() == 1.0)
    assert np.all(mc.samples["gen_mult"].to_numpy() == 1.0)
    assert np.all(mc.samples["capex_mult"].to_numpy() == 1.0)
    assert np.max(np.abs(mc.samples["npv_wan"].to_numpy() - det["project_npv_wan"])) < 1e-8
    assert (
        np.max(
            np.abs(mc.samples["levelized_cost_yuan_per_kwh"].to_numpy() - det["levelized_cost_yuan_per_kwh"])
        )
        < 1e-12
    )
    assert mc.summary["is_five_sigma_consistent"] is True
    expected_prob_neg = 1.0 if det["project_npv_yuan"] < 0 else 0.0
    assert mc.summary["prob_npv_negative"] == expected_prob_neg
    assert mc.summary["corr_price_npv"] == 0.0  # constant multiplier has zero correlation by guard


def test_mc_normal_high_n_samples_converges(pv_cfg: ProjectEvalConfig):
    mc = run_monte_carlo(
        pv_cfg,
        MonteCarloConfig(
            n_samples=20000, seed=123, dist_type=DIST_NORMAL, price_cv=0.08, gen_cv=0.05, capex_cv=0.04
        ),
    )
    s = mc.summary
    assert s["is_five_sigma_consistent"] is True
    assert abs(s["mean_minus_closed_form_wan"]) < 4.0 * s["npv_se_wan"]
    # Correlations have expected economic signs
    assert s["corr_price_npv"] > 0.5
    assert s["corr_gen_npv"] > 0.2
    assert s["corr_capex_npv"] < -0.2
    assert abs(s["corr_price_npv"]) <= 1.0 and abs(s["corr_capex_npv"]) <= 1.0


def test_bess_lcos_utilization_dilution_deterministic_and_mc(bess_cfg: ProjectEvalConfig):
    """利用率提升摊薄单位放电固定成本（CAPEX 与 OM），充电单位成本项不变 → LCOS 随循环次数单调下降。"""
    l_half = evaluate(bess_cfg.with_updates(cycles_per_day=0.5)).metrics["lcos_yuan_per_kwh"]
    l_one = evaluate(bess_cfg.with_updates(cycles_per_day=1.0)).metrics["lcos_yuan_per_kwh"]
    l_onehalf = evaluate(bess_cfg.with_updates(cycles_per_day=1.5)).metrics["lcos_yuan_per_kwh"]
    assert l_half > l_one > l_onehalf

    mc_h = run_monte_carlo(
        bess_cfg.with_updates(cycles_per_day=0.5), MonteCarloConfig(n_samples=1500, seed=42)
    )
    mc_l = run_monte_carlo(
        bess_cfg.with_updates(cycles_per_day=1.5), MonteCarloConfig(n_samples=1500, seed=42)
    )
    assert mc_h.summary["lc_p10"] > mc_l.summary["lc_p10"]
    assert mc_h.summary["lc_p50"] > mc_l.summary["lc_p50"]
    assert mc_h.summary["lc_p90"] > mc_l.summary["lc_p90"]
    assert mc_l.summary["lc_label"] == "LCOS"


def test_mc_price_and_capex_correlations_for_base(mc_base):
    s = mc_base.summary
    assert round(s["corr_price_npv"], 4) == pytest.approx(0.7813, abs=1e-4)
    assert round(s["corr_gen_npv"], 4) == pytest.approx(0.5026, abs=1e-4)
    assert round(s["corr_capex_npv"], 4) == pytest.approx(-0.3741, abs=1e-4)


def test_tornado_display_order_and_pair_geometry(pv_cfg: ProjectEvalConfig):
    """表图行序严格一致 + 组内条紧贴/组间留白几何断言（防龙卷风图再次出现标签串行）。"""
    import matplotlib.pyplot as plt

    from renew_eval.plots import fig_sensitivity_tornado
    from renew_eval.sensitivity import sort_tornado_for_display

    tor = compute_tornado(pv_cfg, swing=0.20)
    disp = sort_tornado_for_display(tor)
    assert disp.iloc[0]["field"] == "tariff_yuan_per_kwh"
    assert disp.iloc[1]["field"] == "full_load_hours"
    assert disp["impact_span"].is_monotonic_decreasing

    fig = fig_sensitivity_tornado(tor)
    try:
        ax = fig.axes[0]
        yticks = list(ax.get_yticks())
        labels = [t.get_text().splitlines()[0] for t in ax.get_yticklabels()]
        pairs = sorted(zip(yticks, labels, strict=True), key=lambda p: -p[0])
        assert [p[1] for p in pairs] == disp["label"].tolist()

        centers = sorted([b.get_y() + b.get_height() / 2.0 for b in ax.patches], reverse=True)
        assert len(centers) == 2 * len(disp)
        gaps = [centers[i] - centers[i + 1] for i in range(len(centers) - 1)]
        assert all(0.35 < g < 0.45 for g in gaps[0::2]), f"组内间距异常：{gaps}"
        assert all(0.80 < g < 0.90 for g in gaps[1::2]), f"组间间距异常：{gaps}"
    finally:
        plt.close(fig)
