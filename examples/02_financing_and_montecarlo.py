"""示例 2：等额本息 vs 等额本金偿债对比、DSCR 结构与蒙特卡洛不确定性评估（纯控制台输出）。"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from renew_eval.cashflow import annuity_payment
from renew_eval.config import PRESET_PV_BASE, MonteCarloConfig, make_preset
from renew_eval.metrics import evaluate
from renew_eval.montecarlo import run_monte_carlo
from renew_eval.reporting import build_reconciliation_lines


def main() -> int:
    """对比两种还款方式并用总利息闭式公式核验，再运行固定种子蒙特卡洛仿真。"""
    cfg = make_preset(PRESET_PV_BASE)
    a_ann = evaluate(replace(cfg, repay_method="等额本息"))
    a_prin = evaluate(replace(cfg, repay_method="等额本金"))

    p, r, n = a_ann.metrics["loan_principal_wan"] * 1e4, cfg.loan_annual_rate, cfg.loan_years
    tot_int_ann_closed = n * annuity_payment(p, r, n) - p
    tot_int_prin_closed = p * r * (n + 1.0) / 2.0
    print("=== 1. 还款方式对比与总利息独立闭式核验（光伏基准示例） ===")
    print(
        f"  等额本息：总利息 {a_ann.metrics['total_interest_wan']:,.2f} 万（闭式 {tot_int_ann_closed / 1e4:,.2f} 万），最小 DSCR {a_ann.metrics['min_dscr']:.4f}，资本金 IRR {a_ann.metrics['equity_irr_pct']:.2f}%"
    )
    print(
        f"  等额本金：总利息 {a_prin.metrics['total_interest_wan']:,.2f} 万（闭式 {tot_int_prin_closed / 1e4:,.2f} 万），最小 DSCR {a_prin.metrics['min_dscr']:.4f}，资本金 IRR {a_prin.metrics['equity_irr_pct']:.2f}%"
    )
    assert abs(a_ann.metrics["total_interest_wan"] * 1e4 - tot_int_ann_closed) < 1e-3
    assert abs(a_prin.metrics["total_interest_wan"] * 1e4 - tot_int_prin_closed) < 1e-3
    print(
        "  解释：等额本金前期还本多、第 1 年本息高 169.70 万，因此最小 DSCR 反而更低（1.18 < 1.26），但全期利息更少。"
    )

    print("\n=== 2. 蒙特卡洛不确定性评估（三角分布，N=5000，seed=2026，固定种子可复现） ===")
    mc = run_monte_carlo(cfg, MonteCarloConfig(n_samples=5000, seed=2026, dist_type="三角分布"))
    s = mc.summary
    print(
        f"  全投资 NPV：均值 {s['npv_mean_wan']:,.2f} 万，P10/P50/P90 = {s['npv_p10_wan']:,.2f} / {s['npv_p50_wan']:,.2f} / {s['npv_p90_wan']:,.2f} 万元"
    )
    print(
        f"  亏损概率 P(NPV<0) = {s['prob_npv_negative'] * 100:.2f}%（负值样本 {int((mc.samples['npv_wan'] < 0).sum())}/{s['n_samples']}）"
    )
    print(f"  IRR P10/P50/P90 = {s['irr_p10_pct']:.2f}% / {s['irr_p50_pct']:.2f}% / {s['irr_p90_pct']:.2f}%")
    print(f"  LCOE P10/P50/P90 = {s['lc_p10']:.4f} / {s['lc_p50']:.4f} / {s['lc_p90']:.4f} 元/kWh")
    print(
        f"  独立解析期望 E[NPV] = {s['expected_npv_closed_form_wan']:,.2f} 万元，样本均值偏离 {s['mean_minus_closed_form_wan']:+.2f} 万元，标准误 {s['npv_se_wan']:.2f} 万元，5σ 一致 = {s['is_five_sigma_consistent']}"
    )
    assert s["is_five_sigma_consistent"], "固定种子下样本均值与解析期望超出 5 倍标准误，请检查抽样逻辑"

    print("\n=== 3. 同源手算对账字符串（与 README / Excel / HTML 完全一致） ===")
    for line in build_reconciliation_lines(a_ann, mc).values():
        print("  -", line)
    print("\n示例 2 全部断言通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
