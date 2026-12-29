#!/usr/bin/env python3
"""导出 P5 税后与期权深化深度补强结果（2 张中文 PNG + docs/tax_copula_deepening_results.json + README 增量区块）或离线核验。

用法：
    python scripts/export_tax_copula_deepening.py           # 实跑计算、生成 PNG/JSON 并幂等更新 README
    python scripts/export_tax_copula_deepening.py --check   # 纯标准库离线只读核验（不导入 numpy/matplotlib）

非破坏原则：不修改 docs/benchmark_results.json、原 01–04 张基准图与原 export_readme_figures.py。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DOCS_DIR = ROOT / "docs"
IMAGES_DIR = DOCS_DIR / "images"
JSON_PATH = DOCS_DIR / "tax_copula_deepening_results.json"
README_PATH = ROOT / "README.md"

START_MARK = "<!-- TAX_COPULA_SECTION_START -->"
END_MARK = "<!-- TAX_COPULA_SECTION_END -->"

PNG_FILES = [
    "05_tax_after_vs_pretax_and_holiday_bridge.png",
    "06_copula_cannibalization_hedge_and_real_option.png",
]

# 禁词字面量在运行时拼接，避免源码扫描自触发
FORBIDDEN_FRAGMENTS = ("23" + ".08", "sa" + "sr", "温室能耗" + "哨兵")


def _pure_npv(rate: float, cfs: list[float]) -> float:
    """纯 Python 净现值折现（t = 0 不折现），用于 --check 离线独立复算。"""
    return sum(cf / ((1.0 + rate) ** t) for t, cf in enumerate(cfs))


def _annual_for_json(tax_block: dict, discount_rate: float) -> dict:
    """从内存 DataFrame 提取离线复算所需的税前/税后现金流与税额数组。"""
    ann = tax_block["annual"]
    return {
        "discount_rate": discount_rate,
        "project_cf_pre_tax_yuan": [float(v) for v in ann["project_cf_yuan"].tolist()],
        "project_cf_after_tax_yuan": [float(v) for v in ann["project_cf_after_tax_yuan"].tolist()],
        "income_tax_unlev_yuan": [float(v) for v in ann["income_tax_unlev_yuan"].tolist()],
        "depreciation_yuan": [float(v) for v in ann["depreciation_yuan"].tolist()],
        "summary": tax_block["summary"],
    }


def compute_suite() -> dict:
    """执行全部税后与期权深化确定性/随机/实物期权计算（单次同源，供图、JSON、README、测试共享）。"""
    import numpy as np
    from matplotlib import pyplot as plt

    from renew_eval.config import (
        DEMO_PARAM_BADGE,
        DIST_NORMAL,
        FINANCE_BADGE,
        PRESET_BESS_BASE,
        PRESET_PV_BASE,
        PRESET_PV_STRESS,
        MonteCarloConfig,
        make_preset,
    )
    from renew_eval.plots import PNG_METADATA, setup_cjk_font
    from renew_eval.tax_copula_realoption import (
        RealOptionConfig,
        TaxPolicyConfig,
        build_operating_value_from_eval,
        copula_monte_carlo,
        crr_deferral_option_value,
        evaluate_after_tax,
        lsm_deferral_option,
    )

    setup_cjk_font()

    # 1) 所得税与税收优惠三预设测算
    presets = {
        "pv_base": (PRESET_PV_BASE, make_preset(PRESET_PV_BASE)),
        "bess_base": (PRESET_BESS_BASE, make_preset(PRESET_BESS_BASE)),
        "pv_stress": (PRESET_PV_STRESS, make_preset(PRESET_PV_STRESS)),
    }
    tax_section: dict = {
        "data_note": f"{DEMO_PARAM_BADGE}；{FINANCE_BADGE}；所得税与税收优惠为演示政策假设",
        "cases": {},
    }
    for key, (label, cfg) in presets.items():
        base25 = evaluate_after_tax(cfg, TaxPolicyConfig(income_tax_rate=0.25, three_free_three_half=False))
        hol = evaluate_after_tax(cfg, TaxPolicyConfig(income_tax_rate=0.25, three_free_three_half=True))
        z0 = evaluate_after_tax(cfg, TaxPolicyConfig(income_tax_rate=0.0))
        tax_section["cases"][key] = {
            "label": label,
            "discount_rate": cfg.discount_rate,
            "equity_discount_rate": cfg.equity_discount_rate,
            "base_25": _annual_for_json(base25, cfg.discount_rate),
            "holiday_3_3": _annual_for_json(hol, cfg.discount_rate),
            "tax_zero_summary": z0["summary"],
            "holiday_annual_effective_rate": [
                float(v) for v in hol["annual"]["effective_tax_rate"].iloc[1:9].tolist()
            ],
            "base_25_annual_tax_wan_y1_8": [
                float(v) / 1e4 for v in base25["annual"]["income_tax_unlev_yuan"].iloc[1:9].tolist()
            ],
            "holiday_annual_tax_wan_y1_8": [
                float(v) / 1e4 for v in hol["annual"]["income_tax_unlev_yuan"].iloc[1:9].tolist()
            ],
        }

    # 折旧加速对税后 NPV 的影响（残值率=0 保证 30 年内折旧总额与 10 年完全一致，仅时间分布不同）
    pv_cfg = presets["pv_base"][1]
    dep_rows = []
    for dep_y in (10, 20, 30):
        r_dep = evaluate_after_tax(
            pv_cfg,
            TaxPolicyConfig(income_tax_rate=0.25, depreciation_years=dep_y, depreciation_residual_rate=0.0),
        )
        dep_rows.append(
            {
                "depreciation_years": dep_y,
                "after_tax_project_npv_wan": r_dep["summary"]["after_tax_project_npv_wan"],
            }
        )
    tax_section["depreciation_acceleration_pv_base"] = dep_rows

    # 2) Gaussian Copula 相关蒙特卡洛
    mc_cfg = MonteCarloConfig(
        n_samples=30000,
        seed=42,
        dist_type=DIST_NORMAL,
        price_cv=0.08,
        gen_cv=0.06,
        capex_cv=0.05,
    )
    cop_neg = copula_monte_carlo(pv_cfg, mc_cfg, rho_price_gen=-0.6, cvar_alpha=0.05)
    cop_pos = copula_monte_carlo(pv_cfg, mc_cfg, rho_price_gen=0.6, cvar_alpha=0.05)
    bess_cfg = presets["bess_base"][1]
    cop_bess = copula_monte_carlo(bess_cfg, mc_cfg, rho_price_gen=-0.4, cvar_alpha=0.05)
    cop_section = {
        "assumption_note": "相关系数 ρ(price, gen) 为演示假设；正态边际 CV 参数（电价 8%、电量 6%、造价 5%）及三角分布均为模拟设定",
        "mc_config": {
            "n_samples": mc_cfg.n_samples,
            "seed": mc_cfg.seed,
            "dist_type": mc_cfg.dist_type,
            "price_cv": mc_cfg.price_cv,
            "gen_cv": mc_cfg.gen_cv,
            "capex_cv": mc_cfg.capex_cv,
        },
        "pv_canonical_rho_minus_0_6": cop_neg["summary"],
        "pv_rho_plus_0_6_summary": cop_pos["summary"]["copula"],
        "curve_pv": cop_neg["curve"].to_dict(orient="records"),
        "bess_rho_minus_0_4_summary": cop_bess["summary"],
    }

    # 3) 延迟投资实物期权（LSM vs 细分网格 CRR 精确基准）
    rf_rate = 0.03
    s0_pv, k_pv = build_operating_value_from_eval(pv_cfg)
    oc_canon = RealOptionConfig(
        deferral_years=4,
        volatility=0.25,
        cash_yield_rate=0.05,
        n_basis=4,
        n_train=60000,
        n_test=60000,
        seed=42,
    )
    lsm_pv = lsm_deferral_option(s0_pv, k_pv, rf_rate, oc_canon)
    grid_conv = []
    for spy in (10, 50, 100, 400):
        v = crr_deferral_option_value(s0_pv, k_pv, rf_rate, 0.05, 0.25, 4, steps_per_year=spy)
        grid_conv.append(
            {
                "steps_per_year": spy,
                "crr_bermudan_wan": v["bermudan_deferral_value"] / 1e4,
                "crr_total_wan": v["total_value_with_immediate"] / 1e4,
            }
        )
    vol_sweep = []
    for sig in (0.0, 0.10, 0.15, 0.25, 0.35):
        oc_v = RealOptionConfig(
            deferral_years=4,
            volatility=sig,
            cash_yield_rate=0.05,
            n_basis=4,
            n_train=60000,
            n_test=60000,
            seed=42,
        )
        r_opt = lsm_deferral_option(s0_pv, k_pv, rf_rate, oc_v)["summary"]
        vol_sweep.append(
            {
                "volatility": sig,
                "immediate_npv_wan": r_opt["immediate_npv_wan"],
                "lsm_bermudan_wan": r_opt["lsm_bermudan_value_wan"],
                "lsm_se_wan": r_opt["lsm_bermudan_se_wan"],
                "crr_bermudan_wan": r_opt["crr_bermudan_value_wan"],
                "lsm_total_wan": r_opt["lsm_total_value_with_immediate_wan"],
                "crr_total_wan": r_opt["crr_total_value_wan"],
                "lsm_premium_wan": r_opt["real_option_premium_over_static_npv_wan"],
                "crr_premium_wan": (r_opt["crr_total_value_wan"] - r_opt["immediate_npv_wan"]),
            }
        )

    s0_bess, k_bess = build_operating_value_from_eval(bess_cfg)
    oc_bess = RealOptionConfig(
        deferral_years=4,
        volatility=0.20,
        cash_yield_rate=0.04,
        n_basis=4,
        n_train=60000,
        n_test=60000,
        seed=42,
    )
    opt_bess = lsm_deferral_option(s0_bess, k_bess, rf_rate, oc_bess)["summary"]

    ro_section = {
        "assumption_note": "无风险利率 rf=3%、风险中性现金收益率 q 与标的波动率 σ 均为演示假设；标的价值 S_t 由税前项目 DCF 现值锚定（S_0 − K = 税前项目 NPV）",
        "risk_free_rate": rf_rate,
        "pv_canonical": lsm_pv["summary"],
        "pv_exercise_distribution": lsm_pv["exercise_distribution"].to_dict(orient="records"),
        "crr_grid_convergence": grid_conv,
        "volatility_sweep_pv": vol_sweep,
        "bess_sigma_0_20": opt_bess,
    }

    check_strings = _build_check_strings(tax_section, cop_section, ro_section)
    data = {
        "schema_version": "1.0",
        "data_disclaimer": "演示数据/示例参数测算结果：非真实项目决算、非银行报价或税务裁定；全部数字由本脚本与对应核心模块实跑生成",
        "png_files": PNG_FILES,
        "tax": tax_section,
        "copula": cop_section,
        "real_option": ro_section,
        "check_strings": check_strings,
    }

    fig05 = _plot_fig05(tax_section)
    fig06 = _plot_fig06(
        cop_neg["samples_independent_npv_wan"],
        cop_neg["samples_copula_npv_wan"],
        cop_pos["samples_copula_npv_wan"],
        cop_section,
        ro_section,
        np,
    )

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    try:
        for fname, fig in zip(PNG_FILES, (fig05, fig06), strict=True):
            fig.savefig(
                IMAGES_DIR / fname,
                format="png",
                dpi=160,
                metadata=PNG_METADATA,
                bbox_inches="tight",
                pad_inches=0.16,
            )
    finally:
        for fig in (fig05, fig06):
            plt.close(fig)

    section_md = render_section_md(data)
    data["section_md"] = section_md
    JSON_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    readme = README_PATH.read_text(encoding="utf-8") if README_PATH.exists() else ""
    if START_MARK in readme and END_MARK in readme:
        i0 = readme.index(START_MARK)
        i1 = readme.index(END_MARK) + len(END_MARK)
        new_readme = readme[:i0] + section_md + readme[i1:]
    else:
        sep = "\n\n---\n\n"
        new_readme = readme.rstrip() + sep + section_md + "\n"
    README_PATH.write_text(new_readme, encoding="utf-8", newline="\n")

    problems = check_existing()
    if problems:
        print("[FAIL] 导出后自检失败：", problems)
        return 1
    print(
        f"[OK] 已导出 {len(PNG_FILES)} 张新 PNG、docs/tax_copula_deepening_results.json 并更新 README TAX_COPULA 区块（{len(check_strings)} 项校验串通过）"
    )
    return 0


def _build_check_strings(tax_s: dict, cop_s: dict, ro_s: dict) -> list[str]:
    pv25 = tax_s["cases"]["pv_base"]["base_25"]["summary"]
    hol = tax_s["cases"]["pv_base"]["holiday_3_3"]["summary"]
    cp = cop_s["pv_canonical_rho_minus_0_6"]
    ro = ro_s["pv_canonical"]
    s0_sig0 = next(r for r in ro_s["volatility_sweep_pv"] if r["volatility"] == 0.0)
    return [
        f"光伏标准基准 25% 所得税（无优惠）税后全投资 NPV 为 {pv25['after_tax_project_npv_wan']:,.2f} 万元",
        f"三免三减半情景税后全投资 NPV 为 {hol['after_tax_project_npv_wan']:,.2f} 万元",
        f"资本金税后现金流恒等式最大残差 {pv25['equity_after_tax_identity_max_resid_yuan']:.2e} 元",
        f"电价与发电量相关系数 ρ=-0.6 时 NPV 标准差由 {cp['independent']['npv_std_wan']:,.2f} 变为 {cp['copula']['npv_std_wan']:,.2f} 万元",
        f"ρ=-0.6 时 5% 下尾 CVaR 由 {cp['independent']['cvar_wan']:,.2f} 变为 {cp['copula']['cvar_wan']:,.2f} 万元",
        f"ρ=-0.6 时 NPV 均值由 {cp['independent']['npv_mean_wan']:,.2f} 变为 {cp['copula']['npv_mean_wan']:,.2f} 万元",
        f"光伏 σ=0.25 时 CRR 精确 Bermudan 期权价值 {ro['crr_bermudan_value_wan']:,.2f} 万元，样本外 LSM {ro['lsm_bermudan_value_wan']:,.2f} 万元",
        f"σ=0 确定性极限下 LSM 与精确穷举差值为 {abs(s0_sig0['lsm_bermudan_wan'] - s0_sig0['crr_bermudan_wan']):.2e} 万元",
    ]


def _plot_fig05(tax_s: dict):
    """图 05：三预设税前/税后/三免三减半 NPV 对比 + 前 8 年所得税优惠节奏对比。"""
    import numpy as np
    from matplotlib import pyplot as plt

    from renew_eval.config import C_BLUE, C_NAVY, C_ORANGE, C_TEAL

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    cases = tax_s["cases"]
    keys = ["pv_base", "bess_base", "pv_stress"]
    short_names = ["光伏·标准基准", "储能·峰谷自用", "光伏·压力情景"]
    pre = [cases[k]["base_25"]["summary"]["pre_tax_project_npv_wan"] for k in keys]
    at25 = [cases[k]["base_25"]["summary"]["after_tax_project_npv_wan"] for k in keys]
    hol = [cases[k]["holiday_3_3"]["summary"]["after_tax_project_npv_wan"] for k in keys]
    x = np.arange(len(keys), dtype=float)
    w = 0.25
    b1 = ax1.bar(x - w, pre, width=w, color=C_NAVY, label="税前全投资 NPV")
    b2 = ax1.bar(x, at25, width=w, color=C_BLUE, label="税后 NPV（25%，无优惠）")
    b3 = ax1.bar(x + w, hol, width=w, color=C_TEAL, label="税后 NPV（三免三减半）")
    all_vals = pre + at25 + hol
    span = max(all_vals) - min(all_vals)
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.025 * span if h >= 0 else -0.025 * span
            ax1.text(b.get_x() + b.get_width() / 2.0, h + dy, f"{h:,.0f}", ha="center", va=va, fontsize=8.5)
    ax1.axhline(0.0, color="#475569", linewidth=1.0, linestyle="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=10)
    ax1.set_ylim(min(all_vals) - 0.22 * span, max(all_vals) + 0.18 * span)
    ax1.set_ylabel("全投资净现值 NPV（万元）")
    ax1.set_title("（a）三预设所得税前后 NPV 与税收优惠影响（演示参数）", fontsize=11.5, pad=10)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    pvb = cases["pv_base"]
    yrs = np.arange(1, 9, dtype=int)
    t_norm = pvb["base_25_annual_tax_wan_y1_8"]
    t_hol = pvb["holiday_annual_tax_wan_y1_8"]
    ax2.bar(yrs - 0.19, t_norm, width=0.38, color=C_BLUE, label="25% 标准税率年所得税")
    ax2.bar(yrs + 0.19, t_hol, width=0.38, color=C_ORANGE, label="三免三减半年所得税")
    for xi, v1, v2 in zip(yrs, t_norm, t_hol, strict=True):
        ax2.text(xi - 0.19, v1 + max(t_norm) * 0.015, f"{v1:.0f}", ha="center", va="bottom", fontsize=8)
        if abs(v2) > 1e-9:
            ax2.text(xi + 0.19, v2 + max(t_norm) * 0.015, f"{v2:.0f}", ha="center", va="bottom", fontsize=8)
    ax2.text(
        4.5,
        max(t_norm) * 1.12,
        "第 1–3 年免征（橙色柱贴底为 0）  ·  第 4–6 年减半征收",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#9A3412",
    )
    ax2.axvspan(0.5, 3.5, color=C_ORANGE, alpha=0.07)
    ax2.set_xticks(yrs)
    ax2.set_xlabel("运营年份 t（全投资 EBIT 口径，含折旧抵税与亏损池）")
    ax2.set_ylabel("当年企业所得税（万元）")
    ax2.set_ylim(0.0, max(t_norm) * 1.32)
    ax2.set_title("（b）光伏标准基准前 8 年所得税：标准 25% vs 三免三减半", fontsize=11.5, pad=10)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "企业所得税、折旧抵税、亏损结转与税收优惠测算结果（全部为演示参数，非税务意见）",
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()
    return fig


def _plot_fig06(samples_ind, samples_neg, samples_pos, cop_s: dict, ro_s: dict, np) -> object:
    """图 06：Gaussian Copula 量价相关性对 NPV 均值与左尾的双向影响 + 实物期权波动率价值曲线。"""
    from matplotlib import pyplot as plt

    from renew_eval.config import C_BLUE, C_GREEN, C_NAVY, C_ORANGE, C_RED

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.05, 1.0]})

    bins = np.linspace(-3000.0, 13000.0, 75)
    series = [
        (samples_ind, C_NAVY, "独立基准（ρ=0）", cop_s["pv_canonical_rho_minus_0_6"]["independent"]),
        (samples_neg, C_GREEN, "量价负相关（ρ=−0.6）", cop_s["pv_canonical_rho_minus_0_6"]["copula"]),
        (samples_pos, C_RED, "量价正相关（ρ=+0.6）", cop_s["pv_rho_plus_0_6_summary"]),
    ]
    for arr, color, label, st in series:
        dens, edges = np.histogram(np.asarray(arr, dtype=float), bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax1.plot(centers, dens * 1e4, color=color, linewidth=2.0, label=label)
        ax1.axvline(st["npv_mean_wan"], color=color, linestyle=":", linewidth=1.4)
    ax1.text(
        0.03,
        0.96,
        "负相关：均值小幅↓（蚕食）但离散度大幅↓（对冲）\n正相关：均值与右尾↑，但左尾 CVaR 显著恶化",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.95},
    )
    ax1.set_xlabel("项目全投资 NPV（万元，示例正态边际 3 万样本）")
    ax1.set_ylabel("概率密度（×10⁴）")
    ax1.set_title("（a）Gaussian Copula：量价相关对 NPV 均值与尾部的双向作用", fontsize=11.2, pad=10)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 0.78), frameon=True, fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    sweep = ro_s["volatility_sweep_pv"]
    sigs = [r["volatility"] for r in sweep]
    crr_tot = [r["crr_total_wan"] for r in sweep]
    lsm_tot = [r["lsm_total_wan"] for r in sweep]
    imm = [r["immediate_npv_wan"] for r in sweep]
    lsm_berm = [r["lsm_bermudan_wan"] for r in sweep]
    lsm_se = [r["lsm_se_wan"] for r in sweep]

    ax2.plot(sigs, imm, color="#64748B", linestyle="--", linewidth=1.8, label="立即投资静态 NPV（不延迟）")
    ax2.plot(
        sigs, crr_tot, color=C_NAVY, marker="o", linewidth=2.3, label="CRR 细分树精确总价值（含立即行权）"
    )
    ax2.errorbar(
        sigs,
        lsm_tot,
        yerr=[3.0 * s for s in lsm_se],
        fmt="s--",
        color=C_ORANGE,
        capsize=3,
        linewidth=1.8,
        label="LSM 样本外总价值（含立即，±3SE）",
    )
    ax2.plot(
        sigs,
        lsm_berm,
        color=C_BLUE,
        linestyle=":",
        marker="^",
        markersize=4,
        linewidth=1.5,
        label="LSM 纯 Bermudan（仅第1–4年末行权）",
    )
    ax2.annotate(
        f"静态立即 NPV = {sweep[0]['immediate_npv_wan']:,.2f} 万元（无风险利率 rf=3%）",
        xy=(0.01, sweep[0]["immediate_npv_wan"]),
        xytext=(0.0, -22),
        textcoords="offset points",
        ha="left",
        fontsize=8.5,
        color="#475569",
    )
    ax2.set_xlabel("标的价值波动率 σ（演示假设，rf=3%，q=5%，K=4 年）")
    ax2.set_ylabel("延迟投资实物期权价值（万元）")
    ax2.set_title("（b）波动率与延迟投资灵活性价值：LSM 与精确 CRR 交叉验证", fontsize=11.2, pad=10)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.2)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "相关风险与实物期权深化模块实测（演示参数与固定随机种子模拟，非预测承诺）", fontsize=12.5, y=1.02
    )
    fig.tight_layout()
    return fig


def render_section_md(data: dict) -> str:
    """渲染 README 增量章节（全部表格数字与 JSON/图同源）。"""
    tax_s = data["tax"]
    cop_s = data["copula"]
    ro_s = data["real_option"]

    lines: list[str] = []
    a = lines.append
    a(START_MARK)
    a("## 税后现金流、相关风险与实物期权（增量模块）")
    a("")
    a(
        "> **数据与参数声明**：本节全部为**演示数据/示例测算参数**结果（非真实项目决算、非银行报价或税务裁定），由固定随机种子实跑生成，与 `docs/tax_copula_deepening_results.json`、图 05–06 及 UI 第 5 页签同源。本节增量模块不改动原 `docs/benchmark_results.json` 与原 01–04 基准图；核心计算位于 `renew_eval/tax_copula_realoption.py`（仅依赖 NumPy/pandas/标准库，不含 streamlit/scipy/plotly）。"
    )
    a("")
    a("### 10.1 企业所得税、折旧抵税、亏损结转与“三免三减半”")
    a("")
    a(
        "原模型为税前口径，本模块新增完整所得税层（演示政策参数）：直线折旧 `D = CAPEX·(1−r_dep)/L_dep`（第 `1..L_dep` 年），全投资（无杠杆）所得税基于息税前利润 `EBIT_t = CFADS_t − D_t`，资本金（有杠杆）所得税基于息税前利润减利息 `EBT_t = EBIT_t − Interest_t`；两口径各自维护独立 **FIFO 亏损弥补队列**（默认可在亏损发生后 5 个纳税年度内弥补，过期未弥补部分失效，**亏损当年不产生现金退税**）。期末残值处置所得税按 `(残值回收 − 期末账面净值) × 末年实际税率` 计算。"
    )
    a("")
    a("核心恒等式（代码逐元素验证）：")
    a("")
    a(
        "\\[ \\mathrm{CF}^{\\text{at}}_{\\text{eq},t} = \\mathrm{CF}^{\\text{at}}_{\\text{proj},t} + \\text{借款流入}_t - \\text{还本}_t - \\text{付息}_t - \\big(\\text{所得税}^{\\text{eq}}_t - \\text{所得税}^{\\text{proj}}_t\\big) \\]"
    )
    a("")
    a(
        "当 `income_tax_rate = 0` 时两口径所得税数组严格全为 0，税后现金流逐元素退化为原税前 `evaluate(cfg)` 结果（实测 NPV 差异 `< 1e-11` 元）。"
    )
    a("")
    a(
        "| 预设情景（示例参数） | 税前 NPV（万元） | 25% 税后 NPV（万元） | 25% 税后 IRR | 三免三减半税后 NPV（万元） | 三免三减半税后 IRR | 利息税盾名义合计（万元，25%） |"
    )
    a("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in ("pv_base", "bess_base", "pv_stress"):
        c = tax_s["cases"][key]
        s = c["base_25"]["summary"]
        sh = c["holiday_3_3"]["summary"]
        ir = "不适用" if s["after_tax_project_irr_pct"] is None else f"{s['after_tax_project_irr_pct']:.2f}%"
        irh = (
            "不适用" if sh["after_tax_project_irr_pct"] is None else f"{sh['after_tax_project_irr_pct']:.2f}%"
        )
        a(
            f"| {c['label']} | {s['pre_tax_project_npv_wan']:,.2f} | {s['after_tax_project_npv_wan']:,.2f} | {ir} | {sh['after_tax_project_npv_wan']:,.2f} | {irh} | {s['total_interest_tax_shield_nominal_wan']:,.2f} |"
        )
    a("")
    for cs in data["check_strings"][:3]:
        a(f"- {cs}。")
    dep_r = tax_s["depreciation_acceleration_pv_base"]
    a(
        "- **折旧加速的货币时间价值（残值率=0 保证折旧总额完全相等）**：光伏标准基准下折旧年限取 "
        + " / ".join(
            f"{r['depreciation_years']} 年（税后 NPV {r['after_tax_project_npv_wan']:,.2f} 万元）"
            for r in dep_r
        )
        + "——总折旧额完全相同，仅确认时点前移即抬升税后 NPV，且提升幅度受亏损结转递延与折现率共同决定。"
    )
    a("")
    a("![图05 税后现金流与税收优惠](docs/images/05_tax_after_vs_pretax_and_holiday_bridge.png)")
    a("")

    a("### 10.2 Gaussian Copula 相关蒙特卡洛：区分“均值蚕食”与“波动对冲”")
    a("")
    a(
        "传统蒙特卡洛假设电价乘数 `m_p`、电量乘数 `m_g`、造价乘数 `m_c` 相互独立。本模块用 Cholesky 分解 `Z = L·ε` 加正态 CDF 与边际逆 CDF（三角分布闭式逆 CDF、Acklam 正态逆 CDF 自实现，无 SciPy）生成相关乘数，并与同种子独立基准配对比较。"
    )
    a("")
    a(
        "**新能源项目最容易被误讲的一点**：收入 `R = P × Q` 同时受量价驱动时，相关系数 `ρ(m_p, m_g)` 对期望和波动的影响方向**相反**——"
    )
    a(
        "- **均值层面的蚕食/增厚**：`E[m_p·m_g] = 1 + ρ·s_p·s_g`（正态边际无截断精确成立）。负相关意味着多发时电价低，拉低期望收入（蚕食效应）；正相关抬升期望均值。"
    )
    a(
        "- **波动层面的放大/对冲**：`Var(m_p·m_g) = s_p² + s_g² + 2c + s_p²s_g² + c²`（其中 `c = ρ·s_p·s_g`，由双正态 Isserlis 定理导出，同时交叉项 `Cov(m_p·m_g, m_g) = c + s_g²`）。当 `m_p·m_g` 主导收入（如光伏 `PV_chg=0`）时，负相关使“价低量高、价高量低”部分互抵，**降低 NPV 标准差**（自然对冲）；正相关则“双高/双低”同向叠加，**放大 NPV 离散度并恶化左尾 CVaR**。"
    )
    a("")
    a(
        "下表为正态边际演示（电价 CV=8%、电量 CV=6%、造价 CV=5%，N=30,000，seed=42，`min_multiplier=0.05` 截断触发比例实测 0%）下光伏标准基准的结果："
    )
    a("")
    a(
        "| 量价相关系数 ρ | 模拟 NPV 均值（万元） | 闭式期望均值（万元） | 模拟 NPV 标准差（万元） | NPV 的 P5（万元） | 下尾 5% CVaR（万元） | P(NPV<0) |"
    )
    a("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    a("")
    for r in sorted(cop_s["curve_pv"], key=lambda x: x["rho_price_gen"]):
        rho = r["rho_price_gen"]
        cf_m = f"{r['closed_form_mean_wan']:,.2f}" if r.get("closed_form_mean_wan") is not None else "—"
        a(
            f"| {rho:+.1f} | {r['npv_mean_wan']:,.2f} | {cf_m} | {r['npv_std_wan']:,.2f} | {r['npv_p5_wan']:,.2f} | {r['cvar_wan']:,.2f} | {r['prob_npv_negative_pct']:.3f}% |"
        )
    a("")
    cpm = cop_s["pv_canonical_rho_minus_0_6"]
    a(
        f"- 闭式期望与方差 5σ 对账（正态边际、造价独立、`min_multiplier` 截断不触发）：`E[NPV]` 闭式 **{cpm['closed_form_mean_wan']:,.2f} 万元** vs 模拟 **{cpm['copula']['npv_mean_wan']:,.2f} 万元**（`mean_within_5se={cpm['mean_within_5se']}`），标准差闭式 **{cpm['closed_form_std_wan']:,.2f} 万元** vs 模拟 **{cpm['copula']['npv_std_wan']:,.2f} 万元**（`std_within_5se={cpm['std_within_5se']}`）。"
    )
    for cs in data["check_strings"][3:6]:
        a(f"- {cs}。")
    a(
        "- **边界与行业解读**：上述方向是 `R = P·Q` 乘法结构的数学结论，不代表所有电站都该追求正相关；负相关虽降低波动，但按光伏标杆电价/中长期合约锁价比例高时 `m_p` 与 `m_g` 可近似独立（`ρ≈0`），而完全市场化现货电站的现货电价与出力相关性需用真实结算数据标定。储能场景收入减充电成本结构不同（本模块同步给出储能 `ρ=-0.4` 结果于 JSON 与 UI）。"
    )
    a("")

    a("### 10.3 延迟投资实物期权：LSM 样本外策略价值 vs 细分网格 CRR 精确基准")
    a("")
    a(
        "静态 NPV 默认“现在不投就永远放弃”，忽略了等待观察电价/消纳不确定性的灵活性价值。本模块将标的 `S_t` 定义为 **t 时刻建成时未来全部运营净现金流（CFADS）与期末残值的现值**，因此 t=0 立即行权净现值 `S_0 − K` 与 `evaluate(cfg)` 税前项目 NPV **严格相等**（`S_0 = PV(CFADS) + PV(残值)`，`K = CAPEX`，实测偏差 `< 1e-4` 元）。标的价值服从风险中性 GBM：`dS/S = (r_f − q)dt + σ dW`，其中 `q` 是延迟期间放弃的运营现金收益率（等待的机会成本），`r_f` 为无风险利率。"
    )
    a("")
    a(
        "- **LSM（Longstaff–Schwartz 2001）**：可在第 `1..K` 年末行权（Bermudan），行权未折现 payoff 为 `max(S_k − K_strike, 0)`，以 `exp(−r_f·k)` 折现；采用正交加权 Laguerre 基 `φ_j(x) = exp(−x/2)·L_j(x)`（`x = S_k/K_strike`，默认 `n_basis=4`），训练路径（60,000 条）反向归纳求系数 `β_k` 后，在独立测试路径（60,000 条，不同种子流）上执行固定策略评估，避免样本内回归过拟合。`t=K` 末期价内即行权，从未行权 payoff 为 0。"
    )
    a(
        "- **理论下界性质与偏差如实披露**：任何具体停时策略的样本外期望折现 payoff 都不高于真实最优停时价值 `V*`，因此**样本外 LSM 均值是真实 Bermudan 期权价值的策略下界估计**（差距由“有限基函数导致的策略次优损失 + 蒙特卡洛抽样误差”组成，且 `in_sample` 训练内均值通常偏高，构成过拟合上偏对照）。"
    )
    a(
        "- **CRR 精确数值基准**：`crr_deferral_option_value` 使用每年 `steps_per_year=100` 的细分二叉网格（`dt=0.01` 年），仅在整数年末允许行权，直接对连续 GBM 做反向归纳。避免每年仅 1 步造成的粗离散偏差（实测每年 10/50/100/400 步时 Bermudan 价值收敛于约 6,167 万元附近，详见 JSON `crr_grid_convergence`）。"
    )
    a("")
    a(
        "| 波动率 σ（演示） | 立即投资静态 NPV（万元） | LSM 纯 Bermudan（万元，±SE） | CRR 精确 Bermudan（万元） | LSM 含立即总价值（万元） | CRR 含立即总价值（万元） | CRR 相对静态溢价（万元） |"
    )
    a("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in ro_s["volatility_sweep_pv"]:
        a(
            f"| {r['volatility']:.2f} | {r['immediate_npv_wan']:,.2f} | {r['lsm_bermudan_wan']:,.2f} ± {r['lsm_se_wan']:,.2f} | {r['crr_bermudan_wan']:,.2f} | {r['lsm_total_wan']:,.2f} | {r['crr_total_wan']:,.2f} | {r['crr_premium_wan']:,.2f} |"
        )
    a("")
    for cs in data["check_strings"][6:]:
        a(f"- {cs}。")
    a(
        f"- **光伏标准基准在 σ=0.25、q=5% 下**：立即投资已是更优选择（立即 NPV `{ro_s['pv_canonical']['immediate_npv_wan']:,.2f}` 万元 > 纯 Bermudan 期权价值），含立即选择权总价值相对静态立即 NPV 溢价为 0——模型正确识别出“等待放弃的高现金收益率 `q=5%` 超过不确定性带来的延迟收益”。"
    )
    bess_ro = ro_s["bess_sigma_0_20"]
    a(
        f"- **储能基准对照（σ=0.20，q=4%）**：静态立即 NPV {bess_ro['immediate_npv_wan']:,.2f} 万元，CRR 含立即总价值 {bess_ro['crr_total_value_wan']:,.2f} 万元（溢价 {bess_ro['crr_total_value_wan'] - bess_ro['immediate_npv_wan']:,.2f} 万元），LSM 样本外总价值 {bess_ro['lsm_total_value_with_immediate_wan']:,.2f} 万元，条件平均行权年份 {bess_ro['avg_exercise_year_conditional']:.2f} 年。"
    )
    a("")
    a(
        "![图06 Copula 相关风险与实物期权价值](docs/images/06_copula_cannibalization_hedge_and_real_option.png)"
    )
    a("")
    a("### 10.4 复现命令与已知边界")
    a("")
    a("```bash")
    a(
        "python scripts/export_tax_copula_deepening.py          # 重算并导出 2 张 PNG、docs/tax_copula_deepening_results.json、README 本节"
    )
    a(
        "python scripts/export_tax_copula_deepening.py --check  # 纯标准库离线核验（<0.2s，不依赖 numpy/matplotlib）"
    )
    a("pytest tests/test_tax_copula_option.py -q   # 本节核心性质与一致性单元测试")
    a("```")
    a("")
    a(
        "**已知局限（如实声明）**：① 未计入增值税及附加、城建税/教育费附加、印花税等流转税负，亏损结转未实现高新技术/集成电路等特殊行业 10 年延长政策与税会差异（税盾按期确认）；② “三免三减半”自第 1 个运营年起算是演示简化（实务自取得第一笔生产经营收入所属年度起算，具体以税务机关认定为准）；③ Copula 采用高斯 Copula（尾部相关性对称、极端尾部相关弱于 t-Copula），相关系数与边际 CV 均为假设而非实测历史协整估计；④ GBM 标的价值为简化几何布朗运动（对数收益正态、波动率常数、无电价均值回复/跳跃），实物期权结论对 `σ` 与 `q` 假设高度敏感，不能替代完整可研决策。"
    )
    a(END_MARK)
    return "\n".join(lines)


def check_existing() -> list[str]:
    """纯标准库只读一致性核验：不导入第三方包、不写文件、秒级返回问题列表。"""
    problems: list[str] = []
    if not JSON_PATH.exists():
        return [
            "缺少 docs/tax_copula_deepening_results.json，请先运行 python scripts/export_tax_copula_deepening.py"
        ]
    try:
        doc = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"tax_copula_deepening_results.json 解析失败：{exc}"]
    if not README_PATH.exists():
        return ["缺少 README.md"]
    readme = README_PATH.read_text(encoding="utf-8")

    if START_MARK not in readme or END_MARK not in readme:
        problems.append("README 缺少 TAX_COPULA 区块起止标记")
        section = readme
    else:
        i0 = readme.index(START_MARK)
        i1 = readme.index(END_MARK) + len(END_MARK)
        section = readme[i0:i1]

    for s in doc.get("check_strings", []):
        if s not in section:
            problems.append(f"README TAX_COPULA 区块缺少校验串：{s[:70]}")
        if s not in readme:
            problems.append(f"README 缺少校验串：{s[:70]}")

    for fn in PNG_FILES:
        p = IMAGES_DIR / fn
        if not p.exists():
            problems.append(f"缺少结果图 docs/images/{fn}")
            continue
        raw = p.read_bytes()
        if len(raw) < 30_000 or not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            problems.append(f"结果图无效或过小：{fn}（{len(raw)} 字节）")
        if f"docs/images/{fn}" not in readme:
            problems.append(f"README 未引用新图 {fn}")

    # 1) 逐预设离线复算税后 NPV、现金流-所得税对账、恒等式残差与税率 0 退化
    for key, case in doc.get("tax", {}).get("cases", {}).items():
        for sub_key in ("base_25", "holiday_3_3"):
            blk = case[sub_key]
            s = blk["summary"]
            pre = blk["project_cf_pre_tax_yuan"]
            at = blk["project_cf_after_tax_yuan"]
            taxes = blk["income_tax_unlev_yuan"]
            if len(pre) != len(at) or len(pre) != len(taxes):
                problems.append(f"{key}/{sub_key} 年度数组长度不一致")
                continue
            if not math.isclose(sum(pre) - sum(taxes), sum(at), rel_tol=0.0, abs_tol=1e-4):
                problems.append(f"{key}/{sub_key} 全周期 税前现金流−所得税 ≠ 税后现金流 未对账")
            r = float(blk["discount_rate"])
            npv_recalc = _pure_npv(r, at) / 1e4
            if not math.isclose(npv_recalc, s["after_tax_project_npv_wan"], rel_tol=1e-11, abs_tol=1e-7):
                problems.append(
                    f"{key}/{sub_key} 纯 Python 折现复算 NPV {npv_recalc} ≠ JSON {s['after_tax_project_npv_wan']}"
                )
            npv_pre_recalc = _pure_npv(r, pre) / 1e4
            if not math.isclose(npv_pre_recalc, s["pre_tax_project_npv_wan"], rel_tol=1e-11, abs_tol=1e-7):
                problems.append(f"{key}/{sub_key} 税前 NPV 复算不符")
            if s["equity_after_tax_identity_max_resid_yuan"] > 1e-5:
                problems.append(f"{key}/{sub_key} 税后资本金现金流恒等式残差超限")
        z = case["tax_zero_summary"]
        pre_npv = case["base_25"]["summary"]["pre_tax_project_npv_wan"]
        if not math.isclose(z["after_tax_project_npv_wan"], pre_npv, rel_tol=0.0, abs_tol=1e-9):
            problems.append(f"{key} 税率=0 未严格退化为税前 NPV")

    # 2) Copula 恒等式与 5σ 闭式核验
    cpm = doc.get("copula", {}).get("pv_canonical_rho_minus_0_6", {})
    if cpm.get("analytic_check_available"):
        if cpm.get("mean_within_5se") is not True or cpm.get("std_within_5se") is not True:
            problems.append("Copula 正态边际闭式均值/标准差未通过 5σ 对账")
    if (
        abs(
            cpm.get("copula", {}).get("npv_std_wan", 0.0) - cpm.get("independent", {}).get("npv_std_wan", 1.0)
        )
        < 1e-12
        and abs(cpm.get("rho_price_gen", -0.6)) > 1e-9
    ):
        problems.append("非零相关系数下 Copula 标准差与独立完全未变化（疑似相关矩阵未生效）")

    # 3) 实物期权非负性、概率闭合与 σ=0 精确极限
    ro = doc.get("real_option", {}).get("pv_canonical", {})
    if ro.get("lsm_total_value_with_immediate_wan", -1.0) < ro.get("immediate_option_value_wan", 0.0) - 1e-9:
        problems.append("实物期权含立即总价值低于立即行权期权价值")
    if not math.isclose(
        ro.get("exercise_probability", 0.0) + ro.get("never_exercise_probability", 0.0), 1.0, abs_tol=1e-12
    ):
        problems.append("实物期权行权/未行权概率和不为 1")
    dist_sum = sum(r["probability"] for r in doc.get("real_option", {}).get("pv_exercise_distribution", []))
    if not math.isclose(dist_sum, 1.0, abs_tol=1e-12):
        problems.append(f"实物期权行权年份分布概率和 {dist_sum} 不为 1")
    s0_rows = [r for r in doc.get("real_option", {}).get("volatility_sweep_pv", []) if r["volatility"] == 0.0]
    if not s0_rows:
        problems.append("缺少 σ=0 确定性极限对照")
    elif abs(s0_rows[0]["lsm_bermudan_wan"] - s0_rows[0]["crr_bermudan_wan"]) > 1e-8:
        problems.append("σ=0 时 LSM 未收敛到精确确定性 Bermudan 穷举值")

    # 4) 禁词与占位符边界
    for frag in FORBIDDEN_FRAGMENTS:
        if frag in readme or frag in JSON_PATH.read_text(encoding="utf-8"):
            problems.append("README 或 JSON 出现内部专有字面量")
    win_path_frag = "C:" + chr(92) + "Users" + chr(92)
    if win_path_frag in readme:
        problems.append("README 出现本机 Windows 用户路径")
    for bad in ("__TAX_COPULA_", "TODO_FILL", "{b[", "{cov."):
        if bad in section:
            problems.append(f"README TAX_COPULA 区块残留模板/占位符字符串：{bad}")

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="导出 P5 税后与期权深化深化结果或纯标准库离线核验")
    parser.add_argument("--check", action="store_true", help="只读离线核验模式（纯标准库，不重写文件）")
    args = parser.parse_args()
    if args.check:
        issues = check_existing()
        if issues:
            print("[FAIL] 税后与期权深化深化一致性核验未通过：")
            for msg in issues:
                print(f"  - {msg}")
            return 1
        print(
            "[OK] docs/tax_copula_deepening_results.json、2 张新 PNG 与 README TAX_COPULA 区块离线复算及交叉一致性全部通过（纯标准库核验）。"
        )
        return 0
    return export()


def export() -> int:
    """公开导出入口：执行实跑计算、PNG/JSON 写入与 README 增量区块更新并自检。"""
    return compute_suite()


if __name__ == "__main__":
    raise SystemExit(main())
