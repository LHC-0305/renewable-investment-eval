"""示例 1：光伏与储能全投资/资本金核心评价 + 独立闭式公式对账（纯控制台输出，不写磁盘）。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from renew_eval.config import (
    PRESET_BESS_BASE,
    PRESET_PV_BASE,
    PRESET_PV_STRESS,
    make_preset,
)
from renew_eval.metrics import evaluate


def _fmt_opt(val: float | None, digits: int = 2) -> str:
    return "未收回" if val is None else f"{val:.{digits}f}"


def main() -> int:
    """运行三套预设，并用几何级数闭式公式独立复核光伏收入现值与 LCOE。"""
    print("=" * 78)
    print("新能源项目投资评价 · 三套预设核心指标（示例测算参数，非特定项目可研或官方电价文件）")
    print("=" * 78)
    for name in (PRESET_PV_BASE, PRESET_PV_STRESS, PRESET_BESS_BASE):
        cfg = make_preset(name)
        res = evaluate(cfg)
        m = res.metrics
        irr_p = "无解（本金未收回）" if m["project_irr_pct"] is None else f"{m['project_irr_pct']:.2f}%"
        irr_e = "无解" if m["equity_irr_pct"] is None else f"{m['equity_irr_pct']:.2f}%"
        print(f"\n【{name}】（{cfg.asset_type}，寿命 {cfg.life_years} 年）")
        print(
            f"  初始投资 CAPEX = {m['capex_wan']:,.2f} 万元（资本金 {m['equity_invest_wan']:,.2f} 万 + 贷款 {m['loan_principal_wan']:,.2f} 万）"
        )
        print(
            f"  首年{cfg.energy_output_label} = {m['year1_energy_out_wankwh']:,.2f} 万kWh；首年收入 {m['year1_revenue_wan']:,.2f} 万 - 充电成本 {m['year1_charge_cost_wan']:,.2f} 万 - 运维 {m['year1_om_wan']:,.2f} 万 = CFADS {m['year1_cfads_wan']:,.2f} 万元"
        )
        print(
            f"  全投资：NPV = {m['project_npv_wan']:+,.2f} 万元 | IRR = {irr_p} | 静态/动态回收 = {_fmt_opt(m['project_static_payback_years'])} / {_fmt_opt(m['project_dynamic_payback_years'])} 年"
        )
        print(
            f"  资本金：NPV = {m['equity_npv_wan']:+,.2f} 万元 | IRR = {irr_e} | 最小 DSCR = {m['min_dscr']:.2f} 倍"
            if m["min_dscr"] is not None
            else "  全资本金模式（无 DSCR）"
        )
        print(f"  {m['levelized_cost_label']} = {m['levelized_cost_yuan_per_kwh']:.4f} 元/kWh")

    # Independent closed-form cross-check on PV base
    cfg = make_preset(PRESET_PV_BASE)
    res = evaluate(cfg)
    n, r, d = cfg.life_years, cfg.discount_rate, cfg.degradation_rate
    rev1 = 62_500_000 * 0.32
    q = (1.0 - d) / (1.0 + r)
    pv_rev_closed = rev1 * (1.0 - q**n) / (r + d)
    pv_om_closed = 2_000_000 * (1.0 - (1.0 + r) ** (-n)) / r
    pv_e_closed = sum(62_500_000 * (1.0 - d) ** (t - 1) / (1.0 + r) ** t for t in range(1, n + 1))
    lcoe_closed = (160_000_000 + pv_om_closed) / pv_e_closed
    print("\n【独立闭式公式交叉对账（光伏基准）】")
    print(
        f"  折现收入现值：引擎 {res.metrics['pv_revenue_yuan']:,.2f} 元 vs 闭式 {pv_rev_closed:,.2f} 元，残差 {abs(res.metrics['pv_revenue_yuan'] - pv_rev_closed):.2e} 元"
    )
    print(
        f"  LCOE：引擎 {res.metrics['lcoe_yuan_per_kwh']:.10f} vs 闭式 {lcoe_closed:.10f} 元/kWh，残差 {abs(res.metrics['lcoe_yuan_per_kwh'] - lcoe_closed):.2e}"
    )
    assert abs(res.metrics["pv_revenue_yuan"] - pv_rev_closed) < 1e-3
    assert abs(res.metrics["lcoe_yuan_per_kwh"] - lcoe_closed) < 1e-12
    print("\n全部手算与闭式对账通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
