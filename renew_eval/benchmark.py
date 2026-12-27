"""Single source of truth for benchmark tables, hand-check strings and reference results."""

from __future__ import annotations

from dataclasses import replace

from .config import (
    DEMO_PARAM_BADGE,
    FINANCE_BADGE,
    PRESET_NAMES,
    PRESET_PV_BASE,
    REPAY_ANNUITY,
    REPAY_EQUAL_PRINCIPAL,
    MonteCarloConfig,
    make_preset,
)
from .metrics import evaluate
from .montecarlo import run_monte_carlo
from .reporting import build_reconciliation_lines
from .sensitivity import compute_tornado, sort_tornado_for_display

PNG_FILES = [
    "01_cashflow_overview.png",
    "02_financing_dscr.png",
    "03_sensitivity_tornado.png",
    "04_monte_carlo_distribution.png",
]

PRESET_HEADER = (
    "| 预设情景（示例参数） | 初始投资(万元) | 首年收入(万元) | 首年净经营CFADS(万元) | 全投资NPV(万元) | 全投资IRR | 静态回收期(年) | 动态回收期(年) | 资本金IRR | LCOE/LCOS(元/kWh) |\n"
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
)

REPAY_HEADER = "| 指标 | 等额本息 | 等额本金 | 差额（等额本金 − 等额本息） |\n|---|---:|---:|---:|"

TORNADO_HEADER = "| 参数（按影响幅度从大到小） | 参数低值 | 参数高值 | 低值 ΔNPV (万元) | 高值 ΔNPV (万元) |\n|---|---|---|---:|---:|"

MC_COMPARE_HEADER = (
    "| 预设情景（示例） | 分布假设 | MC 样本数 | NPV 均值(万元) | NPV P10(万元) | NPV P50(万元) | NPV P90(万元) | P(NPV<0) |\n"
    "|---|---|---:|---:|---:|---:|---:|---:|"
)

MC_SUMMARY_HEADER = "| 统计指标（光伏基准，三角分布，N=2000，seed=42） | 实跑数值 | 说明 |\n|---|---:|---|"


def _pct(val: float | None, dec: int = 2) -> str:
    return "无解" if val is None else f"{val * 100.0:.{dec}f}%"


def _yr(val: float | None) -> str:
    return "未收回" if val is None else f"{val:.2f}"


def _num(val: float | None, dec: int = 2, sign: bool = False) -> str:
    if val is None:
        return "—"
    fmt = f"{{:{'+' if sign else ''},.{dec}f}}"
    return fmt.format(val)


def _diff_cell(a: float | None, b: float | None, unit: str, dec: int = 2) -> str:
    if a is None or b is None:
        return "—"
    return f"{b - a:+,.{dec}f} {unit}" if unit else f"{b - a:+,.{dec}f}"


def run_full_benchmark(n_samples: int = 2000, seed: int = 42) -> dict:
    """Execute all benchmark calculations live and format consistent tables and check strings."""
    preset_metrics: dict[str, dict] = {}
    preset_rows: list[str] = []
    preset_summaries_raw: list[dict] = []
    mc_compare_rows: list[str] = []

    mc_cfg = MonteCarloConfig(n_samples=n_samples, seed=seed)

    base_eval = evaluate(make_preset(PRESET_PV_BASE))
    base_tornado = compute_tornado(base_eval.cfg, target_metric="project_npv_wan", swing=0.20)
    base_mc = run_monte_carlo(base_eval.cfg, mc_cfg)

    for name in PRESET_NAMES:
        cfg = make_preset(name)
        res = evaluate(cfg)
        mc = run_monte_carlo(cfg, mc_cfg)
        m = res.metrics
        s = mc.summary
        preset_metrics[name] = m
        preset_summaries_raw.append(
            {
                "name": name,
                "asset_type": cfg.asset_type,
                "metrics": {k: v for k, v in m.items() if not isinstance(v, (dict, list))},
                "mc": {
                    "npv_mean_wan": s["npv_mean_wan"],
                    "npv_p10_wan": s["npv_p10_wan"],
                    "npv_p50_wan": s["npv_p50_wan"],
                    "npv_p90_wan": s["npv_p90_wan"],
                    "prob_npv_negative": s["prob_npv_negative"],
                    "lc_p10": s["lc_p10"],
                    "lc_p50": s["lc_p50"],
                    "lc_p90": s["lc_p90"],
                },
            }
        )
        preset_rows.append(
            f"| {name} | {m['capex_wan']:,.2f} | {m['year1_revenue_wan']:,.2f} | {m['year1_cfads_wan']:,.2f} "
            f"| {m['project_npv_wan']:,.2f} | {_pct(m['project_irr'])} | {_yr(m['project_static_payback_years'])} "
            f"| {_yr(m['project_dynamic_payback_years'])} | {_pct(m['equity_irr'])} | {m['levelized_cost_yuan_per_kwh']:.4f} |"
        )
        mc_compare_rows.append(
            f"| {name} | {mc_cfg.dist_type} | {s['n_samples']} | {s['npv_mean_wan']:,.2f} | {s['npv_p10_wan']:,.2f} "
            f"| {s['npv_p50_wan']:,.2f} | {s['npv_p90_wan']:,.2f} | {s['prob_npv_negative_pct']:.2f}% |"
        )

    # Equal installment vs equal principal comparison on PV baseline
    annuity_res = evaluate(replace(make_preset(PRESET_PV_BASE), repay_method=REPAY_ANNUITY))
    principal_res = evaluate(replace(make_preset(PRESET_PV_BASE), repay_method=REPAY_EQUAL_PRINCIPAL))
    a, b = annuity_res.annual, principal_res.annual
    ma, mb = annuity_res.metrics, principal_res.metrics

    a1_ds, b1_ds = float(a.loc[1, "debt_service_yuan"] / 1e4), float(b.loc[1, "debt_service_yuan"] / 1e4)
    a1_pr, b1_pr = float(a.loc[1, "principal_yuan"] / 1e4), float(b.loc[1, "principal_yuan"] / 1e4)
    a1_in, b1_in = float(a.loc[1, "interest_yuan"] / 1e4), float(b.loc[1, "interest_yuan"] / 1e4)

    repay_rows = [
        f"| 第 1 年还本付息合计 (万元) | {a1_ds:,.4f} | {b1_ds:,.4f} | {_diff_cell(a1_ds, b1_ds, '万元', 4)} |",
        f"| 第 1 年偿还本金 (万元) | {a1_pr:,.2f} | {b1_pr:,.2f} | {_diff_cell(a1_pr, b1_pr, '万元', 2)} |",
        f"| 第 1 年支付利息 (万元) | {a1_in:,.2f} | {b1_in:,.2f} | {_diff_cell(a1_in, b1_in, '万元', 2)} |",
        f"| 贷款期累计利息总额 (万元) | {ma['total_interest_wan']:,.2f} | {mb['total_interest_wan']:,.2f} | {_diff_cell(ma['total_interest_wan'], mb['total_interest_wan'], '万元', 2)} |",
        f"| 最小 DSCR (倍) | {ma['min_dscr']:.4f} | {mb['min_dscr']:.4f} | {_diff_cell(ma['min_dscr'], mb['min_dscr'], '', 4)} |",
        f"| 平均 DSCR (倍) | {ma['avg_dscr']:.4f} | {mb['avg_dscr']:.4f} | {_diff_cell(ma['avg_dscr'], mb['avg_dscr'], '', 4)} |",
        f"| 资本金 NPV（万元） | {ma['equity_npv_wan']:,.2f} | {mb['equity_npv_wan']:,.2f} | {_diff_cell(ma['equity_npv_wan'], mb['equity_npv_wan'], '万元', 2)} |",
        f"| 资本金 IRR | {_pct(ma['equity_irr'])} | {_pct(mb['equity_irr'])} | {_diff_cell(ma['equity_irr_pct'], mb['equity_irr_pct'], '个百分点', 2)} |",
        f"| 资本金静态回收期（年） | {_yr(ma['equity_static_payback_years'])} | {_yr(mb['equity_static_payback_years'])} | {_diff_cell(ma['equity_static_payback_years'], mb['equity_static_payback_years'], '年', 2)} |",
    ]

    # Tornado table ordered from largest to smallest impact (top-to-bottom)
    t_sorted = sort_tornado_for_display(base_tornado)
    tornado_rows = [
        f"| {r['label']} | {r['low_range_text']} | {r['high_range_text']} | {r['low_delta']:+,.2f} | {r['high_delta']:+,.2f} |"
        for _, r in t_sorted.iterrows()
    ]

    # 2D heatmap: PV price multiplier x PV EPC unit price (clean step 0.30 元/W -> exact 1500 万元 CAPEX step)
    epc_cols = [2.60, 2.90, 3.20, 3.50, 3.80]
    price_mults = [0.80, 0.90, 1.00, 1.10, 1.20]
    base_p = base_eval.cfg.tariff_yuan_per_kwh
    hm_vals: list[list[float]] = []
    hm_rows = []
    for mult in price_mults:
        row_vals = []
        for ep in epc_cols:
            r_cfg = replace(
                base_eval.cfg, tariff_yuan_per_kwh=round(base_p * mult, 10), unit_capex_yuan_per_w=ep
            )
            row_vals.append(evaluate(r_cfg).metrics["project_npv_wan"])
        hm_vals.append(row_vals)
        hm_rows.append(f"| {mult:.2f}× | " + " | ".join(f"{v:.2f}" for v in row_vals) + " |")
    hm_header = (
        "| 电价乘数（基准 0.32 元/kWh） / 光伏单位造价（元/W） | "
        + " | ".join(f"{ep:.2f}" for ep in epc_cols)
        + " |\n|---|"
        + "---:|" * len(epc_cols)
    )

    # Monte Carlo summary table on PV base
    s = base_mc.summary
    mc_summary_rows = [
        f"| 全投资 NPV 均值 | {s['npv_mean_wan']:,.2f} | 万元（标准差 {s['npv_std_wan']:,.2f} 万元） |",
        f"| NPV 5% 分位数（P5，保守尾部） | {s['npv_p5_wan']:,.2f} | 万元 |",
        f"| NPV 10% 分位数（P10） | {s['npv_p10_wan']:,.2f} | 万元 |",
        f"| NPV 50% 分位数（P50，中位数） | {s['npv_p50_wan']:,.2f} | 万元 |",
        f"| NPV 90% 分位数（P90） | {s['npv_p90_wan']:,.2f} | 万元 |",
        f"| NPV 95% 分位数（P95，乐观尾部） | {s['npv_p95_wan']:,.2f} | 万元 |",
        f"| 亏损概率 P(NPV < 0) | {s['prob_npv_negative_pct']:.2f}% | 全投资折现率 {base_eval.cfg.discount_rate * 100:.1f}% 下 NPV<0 的样本占比 |",
        f"| IRR 10% / 50% / 90% 分位数 | {s['irr_p10_pct']:.2f}% / {s['irr_p50_pct']:.2f}% / {s['irr_p90_pct']:.2f}% | 在可解出正 IRR 的样本（占比 {s['irr_valid_pct']:.2f}%）中统计 |",
        f"| LCOE 10% / 50% / 90% 分位数 | {s['lc_p10']:.4f} / {s['lc_p50']:.4f} / {s['lc_p90']:.4f} | 元/kWh（LCOE 本身的不确定区间） |",
        f"| 电价 / 电量 / 造价乘数与 NPV 的相关系数 | {s['corr_price_npv']:.4f} / {s['corr_gen_npv']:.4f} / {s['corr_capex_npv']:.4f} | Pearson 线性相关系数 |",
        f"| 独立抽样解析期望 E[NPV] | {s['expected_npv_closed_form_wan']:,.2f} | 万元（闭式公式计算，标准误 {s['npv_se_wan']:.4f} 万元，5σ 检验通过={s['is_five_sigma_consistent']}） |",
    ]

    rec_lines = build_reconciliation_lines(base_eval, base_mc)

    benchmarks_md = (
        "\n\n".join(
            [
                "# 基准实跑结果快照（由 scripts/export_readme_figures.py 自动生成）",
                f"> 数据声明：{DEMO_PARAM_BADGE}；{FINANCE_BADGE}。全部为实跑值。",
                "## 1. 三套预设核心指标对比",
                PRESET_HEADER + "\n" + "\n".join(preset_rows),
                "## 2. 等额本息 vs 等额本金（光伏基准）",
                REPAY_HEADER + "\n" + "\n".join(repay_rows),
                "## 3. 全投资 NPV 敏感性龙卷风（光伏基准）",
                TORNADO_HEADER + "\n" + "\n".join(tornado_rows),
                "## 4. 电价乘数 × 光伏单位造价 全投资 NPV 矩阵（万元）",
                hm_header + "\n" + "\n".join(hm_rows),
                "## 5. 三预设蒙特卡洛风险对比",
                MC_COMPARE_HEADER + "\n" + "\n".join(mc_compare_rows),
                "## 6. 光伏基准蒙特卡洛详细统计",
                MC_SUMMARY_HEADER + "\n" + "\n".join(mc_summary_rows),
                "## 7. 手算与恒等式对账",
                "\n".join(f"- {v}" for v in rec_lines.values()),
            ]
        )
        + "\n"
    )

    check_strings: list[str] = []
    for h in (PRESET_HEADER, REPAY_HEADER, TORNADO_HEADER, hm_header, MC_COMPARE_HEADER, MC_SUMMARY_HEADER):
        check_strings.append(h)
    for block in (preset_rows, repay_rows, tornado_rows, hm_rows, mc_compare_rows, mc_summary_rows):
        check_strings.extend(block)
    check_strings.extend(rec_lines.values())
    check_strings.extend(f"docs/images/{fn}" for fn in PNG_FILES)

    return {
        "raw": {
            "presets": preset_summaries_raw,
            "repay_annuity_metrics": ma,
            "repay_principal_metrics": mb,
            "tornado": [
                {
                    "label": r["label"],
                    "low_range_text": r["low_range_text"],
                    "high_range_text": r["high_range_text"],
                    "low_delta": float(r["low_delta"]),
                    "high_delta": float(r["high_delta"]),
                }
                for _, r in t_sorted.iterrows()
            ],
            "hm_epc_cols": epc_cols,
            "hm_price_mults": price_mults,
            "hm_npv_wan": hm_vals,
            "base_mc_summary": s,
        },
        "formatted": rec_lines,
        "check_strings": check_strings,
        "png_files": PNG_FILES,
        "benchmarks_md": benchmarks_md,
        "tables": {
            "preset": PRESET_HEADER + "\n" + "\n".join(preset_rows),
            "repay": REPAY_HEADER + "\n" + "\n".join(repay_rows),
            "tornado": TORNADO_HEADER + "\n" + "\n".join(tornado_rows),
            "hm": hm_header + "\n" + "\n".join(hm_rows),
            "mc_compare": MC_COMPARE_HEADER + "\n" + "\n".join(mc_compare_rows),
            "mc_summary": MC_SUMMARY_HEADER + "\n" + "\n".join(mc_summary_rows),
        },
        "artifacts": (base_eval, base_tornado, base_mc),
    }
