"""税后与期权深化深化模块单元测试：税后现金流/亏损结转手算、Copula 闭式矩与相关方向、LSM/CRR 交叉验证。"""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from renew_eval.config import (
    DIST_NORMAL,
    PRESET_BESS_BASE,
    PRESET_PV_BASE,
    PRESET_PV_STRESS,
    MonteCarloConfig,
    make_preset,
)
from renew_eval.metrics import evaluate
from renew_eval.tax_copula_realoption import (
    RealOptionConfig,
    TaxPolicyConfig,
    _tax_with_loss_carryforward,
    build_correlation_matrix,
    build_operating_value_from_eval,
    build_tax_copula_excel_bytes,
    build_tax_copula_markdown_report,
    copula_monte_carlo,
    crr_deferral_option_value,
    cvar_lower_tail,
    evaluate_after_tax,
    laguerre_basis,
    lsm_deferral_option,
    normal_cdf,
    normal_ppf,
    triangular_ppf,
)

ROOT = Path(__file__).resolve().parents[1]


def test_special_functions_accuracy_and_inverse_identities():
    """正态 CDF 对拍 math.erf、正态逆 CDF 往返误差界、三角逆 CDF 手算点全部命中。"""
    xs = np.linspace(-4.0, 4.0, 801)
    cdf_vals = normal_cdf(xs)
    exact = np.array([0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0))) for x in xs])
    assert float(np.max(np.abs(cdf_vals - exact))) < 1.5e-7

    us = np.linspace(1e-4, 1.0 - 1e-4, 500)
    rt_err = float(np.max(np.abs(normal_cdf(normal_ppf(us)) - us)))
    assert rt_err < 1e-6

    # 三角分布 low=1, mode=3, high=5：中点 fc=(3-1)/(5-1)=0.5；u=0.5 返回 mode=3；u=0 返回 low=1；u=1 返回 high=5
    tri = triangular_ppf(np.array([0.0, 0.125, 0.5, 1.0]), 1.0, 3.0, 5.0)
    # u=0.125 < fc=0.5：x = 1 + sqrt(0.125*4*2) = 1 + 1 = 2
    assert np.allclose(tri, [1.0, 2.0, 3.0, 5.0], atol=1e-12)
    with pytest.raises(ValueError, match="正态逆 CDF"):
        normal_ppf(np.array([0.0, 0.5]))
    with pytest.raises(ValueError, match="三角分布参数"):
        triangular_ppf(np.array([0.5]), 5.0, 3.0, 2.0)


def test_zero_income_tax_strictly_reproduces_pretax_npv_and_irr():
    """税率=0（无优惠）时税后现金流、NPV、IRR 与原税前 evaluate 严格一致。"""
    for preset in (PRESET_PV_BASE, PRESET_BESS_BASE, PRESET_PV_STRESS):
        cfg = make_preset(preset)
        base = evaluate(cfg)
        out = evaluate_after_tax(cfg, TaxPolicyConfig(income_tax_rate=0.0, three_free_three_half=False))
        s = out["summary"]
        ann = out["annual"]
        assert np.allclose(ann["income_tax_unlev_yuan"], 0.0, atol=0.0)
        assert np.allclose(ann["income_tax_equity_yuan"], 0.0, atol=0.0)
        assert np.max(np.abs(ann["project_cf_after_tax_yuan"] - base.annual["project_cf_yuan"])) < 1e-6
        assert abs(s["after_tax_project_npv_wan"] - base.metrics["project_npv_wan"]) < 1e-9
        assert abs(s["after_tax_project_irr_pct"] - base.metrics["project_irr_pct"]) < 1e-8
        assert s["equity_after_tax_identity_max_resid_yuan"] < 1e-5


def test_constant_annuity_tax_handcalc_and_equity_bridge():
    """无衰减/无递增/全资本金/零残值玩具项目逐年税额手算与现金流闭合对拍。"""
    cfg = make_preset(PRESET_PV_BASE).with_updates(
        life_years=5,
        degradation_rate=0.0,
        price_escalation=0.0,
        om_escalation=0.0,
        salvage_rate=0.0,
        debt_ratio=0.0,
        loan_years=2,
    )
    pol = TaxPolicyConfig(income_tax_rate=0.25, depreciation_years=5, depreciation_residual_rate=0.0)
    out = evaluate_after_tax(cfg, pol)
    ann = out["annual"]
    dep_expected = cfg.initial_capex_yuan / 5.0
    for t in range(1, 6):
        assert math.isclose(float(ann.loc[t, "depreciation_yuan"]), dep_expected, rel_tol=1e-12)
        ebit_hand = float(ann.loc[t, "cfads_yuan"]) - dep_expected
        tax_hand = max(0.0, ebit_hand) * 0.25
        assert math.isclose(float(ann.loc[t, "income_tax_unlev_yuan"]), tax_hand, rel_tol=1e-12, abs_tol=1e-6)
        cf_at_hand = float(ann.loc[t, "cfads_yuan"]) - tax_hand
        assert math.isclose(
            float(ann.loc[t, "project_cf_after_tax_yuan"]), cf_at_hand, rel_tol=1e-12, abs_tol=1e-6
        )

    # 原玩具配置 5 年折旧 3200 万 > CFADS 1800 万导致 EBIT 年年为负：亏损不退税，两口径当年所得税差严格为 0
    cfg_loss = cfg.with_updates(debt_ratio=0.5, loan_annual_rate=0.04)
    out_loss = evaluate_after_tax(cfg_loss, pol)
    assert np.all(out_loss["annual"]["loss_pool_unlev_end_yuan"].to_numpy()[1:] > 0.0)
    assert np.allclose(out_loss["annual"]["interest_tax_shield_yuan"], 0.0, atol=1e-6)

    # 构造真实盈利充足且无亏损分支：CAPEX 5000 万、年折旧 500 万、年 CFADS≈1850 万 → EBIT、EBT 均正且税盾当期兑现
    cfg_d = cfg.with_updates(
        life_years=10,
        unit_capex_yuan_per_w=1.0,
        om_yuan_per_kw_year=30.0,
        debt_ratio=0.5,
        loan_years=3,
        loan_annual_rate=0.04,
    )
    pol_d = TaxPolicyConfig(income_tax_rate=0.25, depreciation_years=10, depreciation_residual_rate=0.0)
    out_d = evaluate_after_tax(cfg_d, pol_d)
    annd = out_d["annual"]
    assert np.all(annd["ebit_yuan"].to_numpy()[1:] > 0.0) and np.all(annd["ebt_yuan"].to_numpy()[1:] > 0.0)
    assert np.allclose(annd["loss_pool_eq_end_yuan"], 0.0, atol=1e-6)
    shield = annd["interest_tax_shield_yuan"].to_numpy()[1:]
    interest_hand = annd["interest_yuan"].to_numpy()[1:] * 0.25
    assert np.allclose(shield, interest_hand, rtol=1e-10, atol=1e-5)
    assert out_d["summary"]["equity_after_tax_identity_max_resid_yuan"] < 1e-5


def test_loss_carryforward_fifo_and_expiry_exact_handcalc():
    """亏损池 FIFO 抵扣与 5 年弥补窗口到期失效：精确手算每一分钱的应税所得与税额。"""
    # 税基序列长度 6（t=0..5），r=0.25，弥补期 2 年 → 第 1 年亏损 100 可弥补窗口为 t=2、3（最后可弥补年 = 1+2=3）
    taxable = np.array([0.0, -100.0, 30.0, 0.0, 40.0, 50.0])
    rates = np.full(6, 0.25)
    rates[0] = 0.0
    taxes, after, pool = _tax_with_loss_carryforward(taxable, rates, max_carry_years=2)
    # t=1 亏 100 → pool=100；t=2 盈 30 抵扣后 pool=70；t=3 盈 0 池不变 pool=70；t=4 亏损池 exp=3 < 4 过期清零，40 全额纳税 10
    assert np.allclose(after, [0.0, 0.0, 0.0, 0.0, 40.0, 50.0])
    assert np.allclose(taxes, [0.0, 0.0, 0.0, 0.0, 10.0, 12.5])
    assert np.allclose(pool, [0.0, 100.0, 70.0, 70.0, 0.0, 0.0])

    # 同样序列但弥补期 5 年：t=4 未过期，40 仍由剩余 70 抵扣 → 税额为 0、池余 30
    _, after5, pool5 = _tax_with_loss_carryforward(taxable, rates, max_carry_years=5)
    taxes5, _, _ = _tax_with_loss_carryforward(taxable, rates, max_carry_years=5)
    assert after5[4] == 0.0 and taxes5[4] == 0.0 and math.isclose(pool5[4], 30.0)


def test_three_free_three_half_schedule_and_depreciation_time_value():
    """三免三减半税率节奏精确为 0,0,0,0.5r,0.5r,0.5r,r；加速折旧提升税后 NPV。"""
    cfg = make_preset(PRESET_PV_BASE)
    hol = evaluate_after_tax(cfg, TaxPolicyConfig(income_tax_rate=0.25, three_free_three_half=True))
    rates = hol["annual"]["effective_tax_rate"].to_numpy()
    assert np.allclose(rates[1:10], [0.0, 0.0, 0.0, 0.125, 0.125, 0.125, 0.25, 0.25, 0.25])

    base25 = evaluate_after_tax(
        cfg, TaxPolicyConfig(income_tax_rate=0.25, depreciation_years=20, depreciation_residual_rate=0.0)
    )
    assert hol["summary"]["after_tax_project_npv_wan"] > base25["summary"]["after_tax_project_npv_wan"]

    npvs = []
    for dep_y in (10, 20, 30):
        r = evaluate_after_tax(
            cfg,
            TaxPolicyConfig(income_tax_rate=0.25, depreciation_years=dep_y, depreciation_residual_rate=0.0),
        )
        # 残值率=0 时三种折旧年限的总折旧额严格相等（30 年折旧落在 25 年寿命外未折旧部分？dep_y=30 时只折 25 年！）
        npvs.append(r["summary"]["after_tax_project_npv_wan"])
    # 注意 dep_y=30 > life_years=25 时第 25 年末账面净值仍>0（5 年未提折旧），期末处置税按 (残值0 − BV_25) 处理形成亏损/抵减——测试严格核对模块口径
    r30 = evaluate_after_tax(
        cfg, TaxPolicyConfig(income_tax_rate=0.25, depreciation_years=30, depreciation_residual_rate=0.0)
    )["annual"]
    assert math.isclose(
        float(r30["depreciation_yuan"].sum()), cfg.initial_capex_yuan * 25.0 / 30.0, rel_tol=1e-12
    )
    assert math.isclose(
        float(r30["book_value_end_yuan"].iloc[-1]), cfg.initial_capex_yuan * 5.0 / 30.0, rel_tol=1e-12
    )
    # dep 10 vs dep 20 均在寿命内折旧完毕且总额严格相等 → 前置折旧严格提升 NPV（税收递延价值）
    assert npvs[0] > npvs[1]


def test_copula_normal_closed_form_moments_and_zero_rho_identity():
    """正态边际无截断下 Copula 闭式均值与方差通过 5σ 对账，ρ=0 与独立模拟逐值一致。"""
    cfg = make_preset(PRESET_PV_BASE)
    mc = MonteCarloConfig(
        n_samples=30000, seed=42, dist_type=DIST_NORMAL, price_cv=0.08, gen_cv=0.06, capex_cv=0.05
    )
    res = copula_monte_carlo(cfg, mc, rho_price_gen=-0.5, cvar_alpha=0.05)
    s = res["summary"]
    assert s["analytic_check_available"] is True
    assert s["mean_within_5se"] is True and s["std_within_5se"] is True
    assert s["copula"]["clip_fraction"] == 0.0
    assert abs(s["copula"]["emp_corr_price_gen"] - (-0.5)) < 0.02

    zero = copula_monte_carlo(cfg, mc, rho_price_gen=0.0)["summary"]
    assert zero["copula"]["npv_std_wan"] == zero["independent"]["npv_std_wan"]
    assert zero["copula"]["npv_mean_wan"] == zero["independent"]["npv_mean_wan"]
    assert zero["delta_std_wan"] == 0.0


def test_copula_mean_cannibalization_vs_variance_hedge_direction_and_guards():
    """量价负相关同时压低期望收入（均值蚕食）并压低 NPV 方差（对冲）；正相关放大左尾 CVaR 风险。"""
    cfg = make_preset(PRESET_PV_BASE)
    mc = MonteCarloConfig(
        n_samples=30000, seed=42, dist_type=DIST_NORMAL, price_cv=0.08, gen_cv=0.06, capex_cv=0.05
    )
    neg = copula_monte_carlo(cfg, mc, rho_price_gen=-0.6)["summary"]
    pos = copula_monte_carlo(cfg, mc, rho_price_gen=0.6)["summary"]

    assert neg["copula"]["npv_mean_wan"] < neg["independent"]["npv_mean_wan"]
    assert neg["copula"]["npv_std_wan"] < neg["independent"]["npv_std_wan"]
    assert pos["copula"]["npv_std_wan"] > pos["independent"]["npv_std_wan"]
    assert pos["copula"]["cvar_wan"] < neg["copula"]["cvar_wan"]
    assert pos["copula"]["prob_npv_negative"] > neg["copula"]["prob_npv_negative"]

    assert math.isclose(cvar_lower_tail(np.arange(1.0, 11.0), alpha=0.2), 1.5)
    with pytest.raises(ValueError, match="非正定"):
        build_correlation_matrix(0.9, 0.9, -0.9)
    with pytest.raises(ValueError, match="相关系数绝对值"):
        build_correlation_matrix(1.2)
    with pytest.raises(ValueError, match="alpha"):
        cvar_lower_tail(np.array([1.0, 2.0]), alpha=0.0)


def test_operating_value_bridge_matches_static_dcf_npv():
    """实物期权标的价值锚定：S_0 − K 与税前全投资 NPV 一致到 1e-4 元以内（光伏与储能）。"""
    for preset in (PRESET_PV_BASE, PRESET_BESS_BASE, PRESET_PV_STRESS):
        cfg = make_preset(preset)
        s0, k = build_operating_value_from_eval(cfg)
        npv_yuan = evaluate(cfg).metrics["project_npv_yuan"]
        assert abs((s0 - k) - npv_yuan) < 1e-4


def test_lsm_sigma_zero_machine_precision_and_laguerre_recurrence():
    """σ=0 时 LSM 样本外 Bermudan 价值与穷举精确解析值在机器精度内一致（跨尺度绝对误差 <1e-8 元）。"""
    s0, strike, r, q, k_years = 100.0, 95.0, 0.05, 0.02, 4
    oc = RealOptionConfig(
        deferral_years=k_years,
        volatility=0.0,
        cash_yield_rate=q,
        n_basis=4,
        n_train=2000,
        n_test=2000,
        seed=7,
    )
    s = lsm_deferral_option(s0, strike, r, oc)["summary"]
    exact_berm = max(
        math.exp(-r * k) * max(s0 * math.exp((r - q) * k) - strike, 0.0) for k in range(1, k_years + 1)
    )
    assert abs(s["lsm_bermudan_value_wan"] * 1e4 - exact_berm) < 1e-8
    assert abs(s["lsm_bermudan_se_wan"]) < 1e-12

    # Laguerre 递推精确性：L_3(x) = 1 − 3x + 1.5x² − x³/6，加权基满足 φ_j = exp(−x/2)L_j
    x = np.array([0.0, 1.0, 2.5])
    basis = laguerre_basis(x, n_basis=4)
    l3_hand = np.exp(-0.5 * x) * (1.0 - 3.0 * x + 1.5 * x * x - x**3 / 6.0)
    assert np.allclose(basis[:, 3], l3_hand, atol=1e-14)


def test_lsm_matches_fine_grid_crr_bermudan_benchmark():
    """默认基准参数下，样本外 LSM 策略价值与每年 100 步精确 CRR Bermudan 价值在统计与基偏差容差内吻合。"""
    cfg = make_preset(PRESET_PV_BASE)
    s0, k = build_operating_value_from_eval(cfg)
    oc = RealOptionConfig(
        deferral_years=4,
        volatility=0.25,
        cash_yield_rate=0.05,
        n_basis=4,
        n_train=60000,
        n_test=60000,
        seed=42,
    )
    res = lsm_deferral_option(s0, k, 0.03, oc)
    s = res["summary"]
    # 样本外 LSM 是最优停时的策略下界估计，允许 |差| 不超过 max(4·SE, 造价现值的 1.2%) 且不低于精确值太多
    tol = max(4.0 * s["lsm_bermudan_se_wan"], 0.012 * s["strike_wan"])
    assert abs(s["lsm_minus_crr_bermudan_wan"]) <= tol
    assert s["lsm_bermudan_value_wan"] <= s["crr_bermudan_value_wan"] + 4.0 * s["lsm_bermudan_se_wan"]
    assert s["lsm_total_value_with_immediate_wan"] >= s["immediate_option_value_wan"] - 1e-12
    assert s["real_option_premium_over_static_npv_wan"] >= 0.0
    assert math.isclose(s["exercise_probability"] + s["never_exercise_probability"], 1.0, abs_tol=1e-12)
    assert math.isclose(float(res["exercise_distribution"]["probability"].sum()), 1.0, abs_tol=1e-12)


def test_crr_exact_monotonicity_in_volatility_and_horizon_and_tree_convergence():
    """精确 CRR 二叉树性质：期权总价值对波动率非降、可行权窗口越长价值越高、网格细化收敛。"""
    s0, k, r, q = 1000.0, 1100.0, 0.03, 0.05
    vals = [
        crr_deferral_option_value(s0, k, r, q, sig, 4, steps_per_year=100)["bermudan_deferral_value"]
        for sig in (0.10, 0.20, 0.35)
    ]
    assert vals[0] < vals[1] < vals[2]

    v2 = crr_deferral_option_value(s0, k, r, q, 0.25, 2, steps_per_year=100)["total_value_with_immediate"]
    v5 = crr_deferral_option_value(s0, k, r, q, 0.25, 5, steps_per_year=100)["total_value_with_immediate"]
    assert v5 >= v2 - 1e-9  # 5 年窗口包含 2 年内所有停时策略，可行集嵌套

    g10 = crr_deferral_option_value(s0, k, r, q, 0.25, 4, steps_per_year=10)["bermudan_deferral_value"]
    g400 = crr_deferral_option_value(s0, k, r, q, 0.25, 4, steps_per_year=400)["bermudan_deferral_value"]
    assert abs(g10 - g400) / max(g400, 1e-9) < 0.02  # 10 步/年粗网格与 400 步/年细网格偏差在 2% 内

    # 深虚值且高持有收益率时立即不行权且延期价值趋近 0（非负性）
    otm = crr_deferral_option_value(100.0, 5000.0, 0.03, 0.05, 0.1, 3, steps_per_year=50)
    assert otm["bermudan_deferral_value"] >= 0.0


def test_excel_and_markdown_exports_and_tax_copula_offline_check():
    """内存 Excel/Markdown 报告非空可解析且不落盘；导出脚本 --check 纯标准库退出码 0 且 JSON/README/PNG 一致。"""
    import openpyxl

    cfg = make_preset(PRESET_PV_BASE)
    tax = evaluate_after_tax(cfg, TaxPolicyConfig())
    cop = copula_monte_carlo(
        cfg, MonteCarloConfig(n_samples=1000, seed=1, dist_type=DIST_NORMAL), rho_price_gen=-0.4
    )
    oc = RealOptionConfig(deferral_years=3, volatility=0.25, n_train=2000, n_test=2000, seed=5)
    s0, k = build_operating_value_from_eval(cfg)
    opt = lsm_deferral_option(s0, k, 0.03, oc)

    xbytes = build_tax_copula_excel_bytes(
        tax["annual"],
        cop["curve"],
        opt["exercise_distribution"],
        [
            {
                "category": "测试",
                "metric": "税后NPV(万元)",
                "value": tax["summary"]["after_tax_project_npv_wan"],
            }
        ],
    )
    wb = openpyxl.load_workbook(io.BytesIO(xbytes), data_only=True)
    assert set(wb.sheetnames) == {"深化汇总指标", "税后年度现金流", "Copula相关曲线", "实物期权行权分布"}
    ws = wb["税后年度现金流"]
    assert ws.max_row == cfg.life_years + 2  # 含表头 + t=0..life_years
    assert math.isclose(
        wb["深化汇总指标"]["C2"].value, tax["summary"]["after_tax_project_npv_wan"], rel_tol=1e-12
    )

    md = build_tax_copula_markdown_report(tax["summary"], cop["summary"], opt["summary"], "演示数据声明")
    assert "\n" in md and "| 指标 |" in md and "演示数据声明" in md
    assert tax["summary"]["after_tax_project_npv_wan"] is not None

    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_tax_copula_deepening.py"), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"--check 失败：{res.stdout}\n{res.stderr}"
    assert "[OK]" in res.stdout

    doc = json.loads((ROOT / "docs" / "tax_copula_deepening_results.json").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "演示数据" in doc["data_disclaimer"]
    for s in doc["check_strings"]:
        assert s in readme
    for fn in doc["png_files"]:
        p = ROOT / "docs" / "images" / fn
        assert p.exists() and p.stat().st_size > 30_000 and f"docs/images/{fn}" in readme
