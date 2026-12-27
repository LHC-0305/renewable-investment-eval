"""Safe export builders (CSV, multi-sheet Excel, self-contained HTML) and reconciliation texts."""

from __future__ import annotations

import base64
import html
import io
import re

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from .config import DEMO_PARAM_BADGE, FIELD_META, FINANCE_BADGE, MonteCarloConfig
from .metrics import EvalResult
from .montecarlo import MonteCarloResult
from .plots import PNG_METADATA, render_all_figures, setup_cjk_font

ANNUAL_COL_ZH = {
    "year": "年份t(年)",
    "capacity_retention": "容量保持比例",
    "charge_kwh": "充电电量(kWh)",
    "energy_out_kwh": "上网或放电电量(kWh)",
    "sale_price_yuan_per_kwh": "售电单价(元/kWh)",
    "revenue_yuan": "营业收入(元)",
    "charge_cost_yuan": "充电成本(元)",
    "om_yuan": "运维费用(元)",
    "cfads_yuan": "净经营现金流CFADS(元)",
    "salvage_yuan": "期末残值(元)",
    "capex_yuan": "初始投资CAPEX(元)",
    "loan_inflow_yuan": "借款流入(元)",
    "opening_balance_yuan": "期初贷款余额(元)",
    "principal_yuan": "偿还本金(元)",
    "interest_yuan": "支付利息(元)",
    "debt_service_yuan": "还本付息合计(元)",
    "ending_balance_yuan": "期末贷款余额(元)",
    "annuity_target_payment_yuan": "等额本息目标年供(元)",
    "project_cf_yuan": "全投资净现金流(元)",
    "equity_cf_yuan": "资本金净现金流(元)",
    "dscr": "偿债备付率DSCR(倍)",
    "project_discount_factor": "全投资折现系数",
    "project_pv_cf_yuan": "全投资折现净现金流(元)",
    "project_cum_cf_yuan": "全投资累计未折现现金流(元)",
    "project_cum_pv_yuan": "全投资累计折现现金流(元)",
    "equity_discount_factor": "资本金折现系数",
    "equity_pv_cf_yuan": "资本金折现净现金流(元)",
    "equity_cum_cf_yuan": "资本金累计未折现现金流(元)",
    "equity_cum_pv_yuan": "资本金累计折现现金流(元)",
}


def _safe_float(value, decimals: int = 6) -> float:
    return round(float(value), decimals)


def _pct_str(val: float | None, decimals: int = 2) -> str:
    return "无解" if val is None else f"{val * 100.0:.{decimals}f}%"


def _years_str(val: float | None) -> str:
    return "未收回" if val is None else f"{val:.2f}"


def build_reconciliation_lines(res: EvalResult, mc_res: MonteCarloResult) -> dict[str, str]:
    """Build machine-generated reconciliation strings shared by README, Excel and HTML.

    Generating strings from live float results guarantees exact consistency with code output.
    """
    cfg = res.cfg
    m = res.metrics
    s = mc_res.summary

    if cfg.asset_type == "光伏":
        capex_line = (
            f"初始投资手算：{cfg.unit_capex_yuan_per_w:.2f} 元/W × {cfg.capacity_mw:.2f} MW"
            f" = {cfg.unit_capex_yuan_per_w:.2f} 元/W × {cfg.capacity_mw * 1e6:,.0f} W"
            f" = {m['capex_yuan']:,.2f} 元 = {m['capex_wan']:,.2f} 万元"
        )
        year1_line = (
            f"首年电量与净经营现金流手算：{cfg.capacity_mw:.0f} MW × {cfg.full_load_hours:.0f} h"
            f" = {m['year1_energy_out_kwh']:,.0f} kWh（{m['year1_energy_out_wankwh']:,.2f} 万kWh）；"
            f"收入 = 电量 × {cfg.tariff_yuan_per_kwh:.2f} 元/kWh = {m['year1_revenue_wan']:,.2f} 万元，"
            f"减年运维费 {m['year1_om_wan']:,.2f} 万元 = 首年 CFADS {m['year1_cfads_wan']:,.2f} 万元"
        )
    else:
        capex_line = (
            f"初始投资手算：{cfg.unit_capex_yuan_per_wh:.2f} 元/Wh × {cfg.energy_mwh:.2f} MWh"
            f" = {cfg.unit_capex_yuan_per_wh:.2f} 元/Wh × {cfg.energy_mwh * 1e6:,.0f} Wh"
            f" = {m['capex_yuan']:,.2f} 元 = {m['capex_wan']:,.2f} 万元"
        )
        year1_line = (
            f"首年充放电与毛套利手算：年充电 = {cfg.energy_mwh * 1000:.0f} kWh × DoD {cfg.dod:.2f} × 循环 {cfg.cycles_per_day:.2f} × {cfg.operating_days_per_year} 天"
            f" = {res.annual.loc[1, 'charge_kwh']:,.0f} kWh，年放电 = 充电 × 效率 {cfg.round_trip_efficiency:.2f} = {m['year1_energy_out_kwh']:,.0f} kWh；"
            f"放电收入 {m['year1_revenue_wan']:,.2f} 万元 − 充电成本 {m['year1_charge_cost_wan']:,.2f} 万元 − 运维 {m['year1_om_wan']:,.2f} 万元 = 首年 CFADS {m['year1_cfads_wan']:,.2f} 万元"
        )

    a0 = res.annual.iloc[0]
    a1 = res.annual.iloc[1]
    loan_line = (
        f"融资手算（{cfg.repay_method}）：贷款本金 = {m['capex_wan']:,.2f} 万元 × {cfg.debt_ratio * 100:.0f}% = {m['loan_principal_wan']:,.2f} 万元，"
        f"资本金投入 = {m['equity_invest_wan']:,.2f} 万元；第 1 年利息 = 期初贷款余额 × {cfg.loan_annual_rate * 100:.2f}%"
        f" = {a1['interest_yuan'] / 1e4:,.2f} 万元，第 1 年还本 = {a1['principal_yuan'] / 1e4:,.2f} 万元，"
        f"第 1 年本息 = {a1['debt_service_yuan'] / 1e4:,.2f} 万元，首年 DSCR = {m['year1_cfads_wan']:,.2f} ÷ {a1['debt_service_yuan'] / 1e4:,.4f} = "
        + (
            "无贷款不适用"
            if m["min_dscr"] is None
            else f"{m['year1_cfads_wan'] / (a1['debt_service_yuan'] / 1e4):.4f}"
        )
        + f"（第 0 年资本金现金流 = 全投资现金流 {-m['capex_wan']:,.2f} + 借款流入 {a0['loan_inflow_yuan'] / 1e4:,.2f} = {res.annual.loc[0, 'equity_cf_yuan'] / 1e4:,.2f} 万元）"
    )

    bridge_line = (
        f"{m['levelized_cost_label']} 与 NPV 桥接恒等式对账：NPV(全投资) = PV(售电/放电收入序列) − {m['levelized_cost_label']}"
        f" × PV(折现上网或放电电量) → 实跑残差 {m['lc_bridge_resid_yuan']:.3e} 元"
    )
    cf_id_line = (
        f"口径与还本恒等式：全周期 max|资本金CF − (全投资CF + 借款流入 − 还本 − 付息)| = {m['cashflow_identity_max_resid_yuan']:.3e} 元；"
        f"累计还本 − 贷款本金残差 = {m['loan_repay_resid_yuan']:.3e} 元；期末贷款余额 = {m['terminal_loan_balance_yuan']:.3e} 元"
    )
    irr_line = (
        f"基准实跑（全投资口径，折现率 {cfg.discount_rate * 100:.2f}%）：NPV = {m['project_npv_wan']:,.4f} 万元，"
        f"IRR = {_pct_str(m['project_irr'], 4)}，静态回收期 = {_years_str(m['project_static_payback_years'])} 年，"
        f"动态回收期 = {_years_str(m['project_dynamic_payback_years'])} 年；"
        f"{m['levelized_cost_label']} = {m['levelized_cost_yuan_per_kwh']:.4f} 元/kWh"
    )
    mc_line = (
        f"蒙特卡洛实跑（{s['dist_type']}，N={s['n_samples']}，seed={s['seed']}）：全投资 NPV 均值 {s['npv_mean_wan']:,.2f} 万元、"
        f"P10 {s['npv_p10_wan']:,.2f}、P50 {s['npv_p50_wan']:,.2f}、P90 {s['npv_p90_wan']:,.2f} 万元，"
        f"P(NPV<0) = {s['prob_npv_negative_pct']:.2f}%；独立抽样解析期望 {s['expected_npv_closed_form_wan']:,.2f} 万元，"
        f"标准误 {s['npv_se_wan']:.4f} 万元，5σ 检验通过 = {s['is_five_sigma_consistent']}"
    )

    return {
        "capex_line": capex_line,
        "year1_line": year1_line,
        "loan_line": loan_line,
        "bridge_line": bridge_line,
        "cf_id_line": cf_id_line,
        "irr_line": irr_line,
        "mc_line": mc_line,
    }


def build_metrics_rows(res: EvalResult) -> list[dict]:
    """Human-readable Chinese KPI rows with explicit units (numeric values stay numeric in Excel)."""
    m = res.metrics
    lc_label = m["levelized_cost_label"]
    lc_unit_note = (
        "元/kWh（LCOE：含运维，残值抵减成本）"
        if lc_label == "LCOE"
        else "元/kWh（LCOS：含充电购电成本与运维，按放电量计）"
    )
    irr_p = m["project_irr_pct"]
    eq_irr_p = m["equity_irr_pct"]
    rows = [
        ("项目类型", m["asset_type"], "—"),
        ("初始总投资 CAPEX", _safe_float(m["capex_wan"], 4), "万元"),
        ("其中：贷款本金", _safe_float(m["loan_principal_wan"], 4), "万元"),
        ("其中：自有资本金", _safe_float(m["equity_invest_wan"], 4), "万元"),
        ("首年上网或放电电量", _safe_float(m["year1_energy_out_kwh"], 2), "kWh"),
        ("首年营业收入（售电/放电）", _safe_float(m["year1_revenue_wan"], 4), "万元"),
        ("首年充电购电成本", _safe_float(m["year1_charge_cost_wan"], 4), "万元（光伏为 0）"),
        ("首年运维费用", _safe_float(m["year1_om_wan"], 4), "万元"),
        ("首年净经营现金流 CFADS", _safe_float(m["year1_cfads_wan"], 4), "万元（收入−充电成本−运维）"),
        (
            "全投资 NPV",
            _safe_float(m["project_npv_wan"], 4),
            f"万元（按全投资折现率 {res.cfg.discount_rate * 100:.2f}%）",
        ),
        ("全投资 IRR", "无解/未收回" if irr_p is None else _safe_float(irr_p, 4), "%（正投资回收口径）"),
        ("全投资静态回收期", _years_str(m["project_static_payback_years"]), "年（线性插值）"),
        (
            "全投资动态回收期",
            _years_str(m["project_dynamic_payback_years"]),
            f"年（按 {res.cfg.discount_rate * 100:.2f}% 折现）",
        ),
        (
            "资本金 NPV",
            _safe_float(m["equity_npv_wan"], 4),
            f"万元（按资本金折现率 {res.cfg.equity_discount_rate * 100:.2f}%）",
        ),
        (
            "资本金 IRR",
            "无解/未收回" if eq_irr_p is None else _safe_float(eq_irr_p, 4),
            "%（含还本付息后股东现金流）",
        ),
        ("资本金静态回收期", _years_str(m["equity_static_payback_years"]), "年"),
        ("资本金动态回收期", _years_str(m["equity_dynamic_payback_years"]), "年"),
        (lc_label, _safe_float(m["levelized_cost_yuan_per_kwh"], 6), lc_unit_note),
        ("折现收入现值 PV(收入)", _safe_float(m["pv_revenue_yuan"] / 1e4, 4), "万元（按全投资折现率）"),
        (
            "折现上网或放电电量现值 PV(电量)",
            _safe_float(m["pv_energy_kwh"] / 1e4, 4),
            "万kWh（按全投资折现率）",
        ),
        ("累计支付利息总额", _safe_float(m["total_interest_wan"], 4), "万元"),
        (
            "最小 DSCR（还本年份）",
            "不适用（无贷款）" if m["min_dscr"] is None else _safe_float(m["min_dscr"], 4),
            "倍（CFADS ÷ 还本付息）",
        ),
        (
            "平均 DSCR（还本年份）",
            "不适用（无贷款）" if m["avg_dscr"] is None else _safe_float(m["avg_dscr"], 4),
            "倍",
        ),
        ("期末残值", _safe_float(m["salvage_yuan"] / 1e4, 4), "万元（计入末年现金流）"),
    ]
    return [{"指标": k, "数值": v, "单位与口径": u} for k, v, u in rows]


def build_mc_summary_rows(mc_res: MonteCarloResult) -> list[dict]:
    """Structured Chinese summary rows for Monte Carlo statistics."""
    s = mc_res.summary
    rows = [
        ("抽样次数 N", s["n_samples"], "次（独立抽样）"),
        ("随机种子 seed", s["seed"], "固定种子保证结果可复现"),
        ("乘数分布类型", s["dist_type"], "各风险因子均值为基准乘数 1 附近（三角分布为 (低+众数+高)/3）"),
        ("全投资 NPV 均值", _safe_float(s["npv_mean_wan"], 4), "万元"),
        ("全投资 NPV 标准差", _safe_float(s["npv_std_wan"], 4), "万元"),
        ("全投资 NPV 标准误（SE）", _safe_float(s["npv_se_wan"], 4), "万元 = 标准差 / √N"),
        ("全投资 NPV P5（保守尾部）", _safe_float(s["npv_p5_wan"], 4), "万元"),
        ("全投资 NPV P10", _safe_float(s["npv_p10_wan"], 4), "万元"),
        ("全投资 NPV P50（中位数）", _safe_float(s["npv_p50_wan"], 4), "万元"),
        ("全投资 NPV P90", _safe_float(s["npv_p90_wan"], 4), "万元"),
        ("全投资 NPV P95（乐观尾部）", _safe_float(s["npv_p95_wan"], 4), "万元"),
        (
            "亏损概率 P(NPV<0)",
            _safe_float(s["prob_npv_negative_pct"], 4),
            "%（全投资折现率下 NPV<0 概率；单根现金流下等同 IRR 低于基准收益率概率）",
        ),
        ("有效正 IRR 样本占比", _safe_float(s["irr_valid_pct"], 4), "%"),
        ("IRR P10（有效样本）", _safe_float(s["irr_p10_pct"], 4), "%"),
        ("IRR P50（有效样本）", _safe_float(s["irr_p50_pct"], 4), "%"),
        ("IRR P90（有效样本）", _safe_float(s["irr_p90_pct"], 4), "%"),
        (f"{s['lc_label']} P10", _safe_float(s["lc_p10"], 6), f"元/kWh（{s['lc_label']} 分布）"),
        (f"{s['lc_label']} P50", _safe_float(s["lc_p50"], 6), "元/kWh"),
        (f"{s['lc_label']} P90（保守成本分位）", _safe_float(s["lc_p90"], 6), "元/kWh"),
        (
            "电价乘数与 NPV 相关系数",
            _safe_float(s["corr_price_npv"], 4),
            "Pearson 相关系数（线性相关近似指标）",
        ),
        ("电量乘数与 NPV 相关系数", _safe_float(s["corr_gen_npv"], 4), "Pearson 相关系数"),
        ("造价乘数与 NPV 相关系数", _safe_float(s["corr_capex_npv"], 4), "Pearson 相关系数"),
        (
            "独立抽样解析期望 E[NPV]",
            _safe_float(s["expected_npv_closed_form_wan"], 4),
            "万元（闭式公式精确期望）",
        ),
        ("MC均值 − 解析期望偏差", _safe_float(s["mean_minus_closed_form_wan"], 4), "万元"),
        (
            "5σ 收敛一致性",
            "一致" if s["is_five_sigma_consistent"] else "超出5σ",
            "|MC均值−解析期望| ≤ 5×标准误",
        ),
    ]
    return [{"统计项": k, "数值": v, "单位与说明": u} for k, v, u in rows]


def _escape_csv_formula(df: pd.DataFrame) -> pd.DataFrame:
    """Prefix leading formula trigger characters in text cells to prevent spreadsheet injection."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col].dtype) or pd.api.types.is_string_dtype(out[col].dtype):
            out[col] = out[col].map(
                lambda v: "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") else v
            )
    return out


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Export DataFrame to UTF-8 with BOM (Excel-friendly Chinese) and formula-injection escaping."""
    safe = _escape_csv_formula(df)
    text = safe.to_csv(index=False, lineterminator="\n")
    return b"\xef\xbb\xbf" + text.encode("utf-8")


def _cjk_display_width(text: str) -> int:
    return sum(2 if ord(ch) > 127 else 1 for ch in text)


def _style_worksheet(ws) -> None:
    from openpyxl.utils import get_column_letter

    ws.freeze_panes = "A2"
    for col_idx, cells in enumerate(ws.iter_cols(values_only=True), start=1):
        widths = []
        for v in cells:
            if v is None:
                continue
            if isinstance(v, float) and np.isnan(v):
                continue
            s = f"{v:.4f}" if isinstance(v, float) else str(v)
            widths.append(_cjk_display_width(s))
        w = min(max(max(widths, default=8) + 3, 11), 56)
        ws.column_dimensions[get_column_letter(col_idx)].width = w


def build_excel_export(
    res: EvalResult,
    tornado_df: pd.DataFrame,
    mc_res: MonteCarloResult,
    project_title: str = "",
) -> bytes:
    """Build 6-sheet Excel workbook (all numeric cells stay numeric, frozen header rows)."""
    cfg = res.cfg
    t_unit = str(tornado_df.attrs.get("target_unit", "万元"))
    t_label = str(tornado_df.attrs.get("target_label", "全投资 NPV"))

    t_out = pd.DataFrame(
        {
            "参数": tornado_df["label"],
            "参数低值": tornado_df["low_range_text"],
            "参数高值": tornado_df["high_range_text"],
            f"低值{t_label}({t_unit})": tornado_df["low_target"],
            f"高值{t_label}({t_unit})": tornado_df["high_target"],
            f"基准{t_label}({t_unit})": tornado_df["base_target"],
            f"低值Δ({t_unit})": tornado_df["low_delta"],
            f"高值Δ({t_unit})": tornado_df["high_delta"],
            f"影响跨度({t_unit})": tornado_df["impact_span"],
        }
    )

    mc_sample_out = mc_res.samples.rename(
        columns={
            "sample_id": "样本序号",
            "price_mult": "电价乘数",
            "gen_mult": "电量达成乘数",
            "capex_mult": "初始造价乘数",
            "npv_wan": "全投资NPV(万元)",
            "irr": "IRR(小数)",
            "irr_pct": "IRR(%)",
            "levelized_cost_yuan_per_kwh": f"{res.metrics['levelized_cost_label']}(元/kWh)",
        }
    )

    param_rows: list[dict] = []
    for field, (zh, unit, group) in FIELD_META.items():
        val = getattr(cfg, field)
        unit_disp = unit
        val_disp = val
        if unit == "%":
            val_disp = _safe_float(val * 100.0, 6)
            unit_disp = "%（数值为百分数，如 6 表示 6%）"
        param_rows.append(
            {"分组": group, "字段名": field, "参数中文名": zh, "当前值": val_disp, "单位与说明": unit_disp}
        )

    mc_cfg: MonteCarloConfig = mc_res.mc_cfg
    mc_meta_rows = [
        {
            "分组": "蒙特卡洛",
            "字段名": "dist_type",
            "参数中文名": "乘数分布类型",
            "当前值": mc_cfg.dist_type,
            "单位与说明": "三角分布或正态分布（均值乘数 1.0）",
        },
        {
            "分组": "蒙特卡洛",
            "字段名": "n_samples",
            "参数中文名": "抽样次数",
            "当前值": mc_cfg.n_samples,
            "单位与说明": "次",
        },
        {
            "分组": "蒙特卡洛",
            "字段名": "seed",
            "参数中文名": "随机种子",
            "当前值": mc_cfg.seed,
            "单位与说明": "固定种子可复现",
        },
        {
            "分组": "蒙特卡洛",
            "字段名": "price_tri",
            "参数中文名": "电价乘数三角参数(低,众数,高)",
            "当前值": str(mc_cfg.price_tri),
            "单位与说明": "倍数（1 为基准电价）",
        },
        {
            "分组": "蒙特卡洛",
            "字段名": "gen_tri",
            "参数中文名": "电量乘数三角参数(低,众数,高)",
            "当前值": str(mc_cfg.gen_tri),
            "单位与说明": "倍数（1 为基准电量）",
        },
        {
            "分组": "蒙特卡洛",
            "字段名": "capex_tri",
            "参数中文名": "造价乘数三角参数(低,众数,高)",
            "当前值": str(mc_cfg.capex_tri),
            "单位与说明": "倍数（1 为基准造价）",
        },
        {
            "分组": "蒙特卡洛",
            "字段名": "price/gen/capex_cv",
            "参数中文名": "正态分布变异系数(电价/电量/造价)",
            "当前值": f"{mc_cfg.price_cv}/{mc_cfg.gen_cv}/{mc_cfg.capex_cv}",
            "单位与说明": "标准差（均值=1.0）",
        },
        {
            "分组": "口径声明",
            "字段名": "DEMO_PARAM_BADGE",
            "参数中文名": "测算参数性质",
            "当前值": DEMO_PARAM_BADGE,
            "单位与说明": "非真实项目收益承诺",
        },
        {
            "分组": "口径声明",
            "字段名": "FINANCE_BADGE",
            "参数中文名": "融资参数性质",
            "当前值": FINANCE_BADGE,
            "单位与说明": "示例融资条件",
        },
        {
            "分组": "口径声明",
            "字段名": "TaxBasis",
            "参数中文名": "税费与价格口径",
            "当前值": "所得税前、全投资与资本金双口径、名义人民币",
            "单位与说明": "不计增值税、所得税及附加；可调电价/运维年变化率",
        },
        {
            "分组": "口径声明",
            "字段名": "Title",
            "参数中文名": "报告标题备注",
            "当前值": str(project_title) or "（未填写）",
            "单位与说明": "用户自定义备注（纯文本）",
        },
    ]

    rec_lines = build_reconciliation_lines(res, mc_res)

    param_df = pd.DataFrame(
        [
            *[
                {
                    "分组": r["分组"],
                    "项目": f"{r['参数中文名']} ({r['字段名']})",
                    "数值": r["当前值"],
                    "单位与口径说明": r["单位与说明"],
                }
                for r in param_rows + mc_meta_rows
            ],
            *[{"分组": "手算对账", "项目": k, "数值": "", "单位与口径说明": v} for k, v in rec_lines.items()],
        ]
    )

    sheets = [
        ("核心评价指标", pd.DataFrame(build_metrics_rows(res))),
        ("现金流与融资计划表", res.annual.rename(columns=ANNUAL_COL_ZH)),
        ("敏感性分析", t_out),
        ("蒙特卡洛统计摘要", pd.DataFrame(build_mc_summary_rows(mc_res))),
        ("蒙特卡洛样本明细", mc_sample_out),
        ("参数与口径说明", param_df),
    ]

    buf = io.BytesIO()
    used_names: set[str] = set()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for raw_name, df in sheets:
            clean = re.sub(r"[\[\]:*?/\\]", "_", raw_name).strip()[:31] or "Sheet"
            name = clean
            k = 2
            while name in used_names:
                suffix = f"_{k}"
                name = clean[: 31 - len(suffix)] + suffix
                k += 1
            used_names.add(name)
            df.to_excel(writer, sheet_name=name, index=False)
            _style_worksheet(writer.sheets[name])
    buf.seek(0)
    return buf.getvalue()


def _fmt_table_rows_for_html(res: EvalResult) -> str:
    rows = build_metrics_rows(res)
    out = []
    for r in rows:
        val = r["数值"]
        val_str = f"{val:,.4f}".rstrip("0").rstrip(".") if isinstance(val, float) else str(val)
        out.append(
            "<tr>"
            f"<td>{html.escape(str(r['指标']))}</td>"
            f"<td style='text-align:right'>{html.escape(val_str)}</td>"
            f"<td>{html.escape(str(r['单位与口径']))}</td>"
            "</tr>"
        )
    return "\n".join(out)


def _tornado_html_rows(tornado_df: pd.DataFrame) -> str:
    out = []
    for _, r in tornado_df.iloc[::-1].iterrows():
        out.append(
            "<tr>"
            f"<td>{html.escape(str(r['label']))}</td>"
            f"<td>{html.escape(str(r['low_range_text']))}</td>"
            f"<td>{html.escape(str(r['high_range_text']))}</td>"
            f"<td style='text-align:right'>{r['low_delta']:,.2f}</td>"
            f"<td style='text-align:right'>{r['high_delta']:,.2f}</td>"
            "</tr>"
        )
    return "\n".join(out)


def build_html_report(
    res: EvalResult,
    tornado_df: pd.DataFrame,
    mc_res: MonteCarloResult,
    project_title: str = "",
) -> bytes:
    """Build deterministic, self-contained offline HTML report (embedded base64 PNGs, XSS-escaped).

    No timestamps or random runtime metadata are embedded; identical inputs produce byte-identical
    output. Figures are rendered in Agg mode and always closed via try/finally.
    """
    setup_cjk_font()
    figs = render_all_figures(res, tornado_df, mc_res)
    images_html: list[str] = []
    captions = {
        "01_cashflow_overview.png": "图 1 典型年份收入与净经营现金流、全投资与资本金累计回收曲线",
        "02_financing_dscr.png": "图 2 还本付息计划、贷款余额与偿债备付率 DSCR",
        "03_sensitivity_tornado.png": "图 3 全投资 NPV 单因素敏感性龙卷风图",
        "04_monte_carlo_distribution.png": "图 4 蒙特卡洛全投资 NPV 概率分布与累计概率曲线",
    }
    try:
        for name, fig in figs.items():
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, metadata=PNG_METADATA)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            cap = html.escape(captions.get(name, name))
            images_html.append(
                f'<figure><img src="data:image/png;base64,{b64}" alt="{cap}"/><figcaption>{cap}</figcaption></figure>'
            )
    finally:
        for fig in figs.values():
            plt.close(fig)

    title = html.escape(
        project_title.strip()
        if project_title and project_title.strip()
        else f"{res.cfg.asset_type}项目投资评价报告（演示参数测算）"
    )
    m = res.metrics
    rec = build_reconciliation_lines(res, mc_res)
    rec_html = "\n".join(f"<li>{html.escape(v)}</li>" for v in rec.values())

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title}</title>
<style>
body {{ font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; color: #0F172A; margin: 0; background: #F8FAFC; line-height: 1.6; }}
.container {{ max-width: 1180px; margin: 0 auto; padding: 28px 22px 56px; background: #FFFFFF; }}
h1 {{ font-size: 24px; color: #1E3A5F; margin-top: 0; }}
h2 {{ font-size: 18px; color: #1E3A5F; border-left: 4px solid #2563EB; padding-left: 10px; margin-top: 30px; }}
.banner {{ background: #FFFBEB; border: 1px solid #F59E0B; color: #92400E; padding: 12px 14px; border-radius: 6px; font-weight: 600; margin: 16px 0; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin: 18px 0; }}
.kpi {{ background: #F1F5F9; border-radius: 8px; padding: 12px 14px; }}
.kpi .label {{ font-size: 13px; color: #475569; }}
.kpi .val {{ font-size: 20px; font-weight: 700; color: #1E3A5F; margin-top: 4px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 8px; }}
th, td {{ border: 1px solid #E2E8F0; padding: 7px 9px; text-align: left; }}
th {{ background: #F1F5F9; font-weight: 600; }}
figure {{ margin: 18px 0; text-align: center; }}
figure img {{ max-width: 100%; height: auto; border: 1px solid #E2E8F0; border-radius: 6px; }}
figcaption {{ font-size: 13px; color: #475569; margin-top: 6px; }}
code {{ background: #F1F5F9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
</style>
</head>
<body>
<div class="container">
<h1>{title}</h1>
<div class="banner">数据性质声明：{html.escape(DEMO_PARAM_BADGE)}；{html.escape(FINANCE_BADGE)}。本报告所有收益指标均为模型仿真输出，不构成任何投资收益承诺。</div>

<div class="kpis">
  <div class="kpi"><div class="label">初始投资 CAPEX</div><div class="val">{m["capex_wan"]:,.2f} 万元</div></div>
  <div class="kpi"><div class="label">全投资 NPV（r={res.cfg.discount_rate * 100:.2f}%）</div><div class="val">{m["project_npv_wan"]:,.2f} 万元</div></div>
  <div class="kpi"><div class="label">全投资 IRR</div><div class="val">{_pct_str(m["project_irr"])}</div></div>
  <div class="kpi"><div class="label">{html.escape(m["levelized_cost_label"])}</div><div class="val">{m["levelized_cost_yuan_per_kwh"]:.4f} 元/kWh</div></div>
  <div class="kpi"><div class="label">资本金 IRR（折现率 {res.cfg.equity_discount_rate * 100:.2f}%）</div><div class="val">{_pct_str(m["equity_irr"])}</div></div>
  <div class="kpi"><div class="label">全投资静态 / 动态回收期</div><div class="val">{_years_str(m["project_static_payback_years"])} / {_years_str(m["project_dynamic_payback_years"])} 年</div></div>
</div>

<h2>一、核心评价指标明细</h2>
<table><thead><tr><th>指标</th><th>数值</th><th>单位与口径</th></tr></thead><tbody>
{_fmt_table_rows_for_html(res)}
</tbody></table>

<h2>二、方法公式与口径</h2>
<ul>
<li>全投资净现金流：第 0 年 = −CAPEX；第 t 年（1..N）= 营业收入 − 充电成本 − 运维费 + 期末残值（末年）。</li>
<li>资本金净现金流恒等式：<code>CF_资本金,t = CF_全投资,t + 借款流入_t − 偿还本金_t − 支付利息_t</code>，其中第 0 年借款流入为贷款本金、其余年为 0。</li>
<li>LCOE（光伏）= [CAPEX + PV(运维费) − PV(残值)] ÷ PV(上网电量)；LCOS（储能）= [CAPEX + PV(运维费 + 充电成本) − PV(残值)] ÷ PV(交流放电电量)。储能往返效率只通过 <code>放电电量 = 充电电量 × η_rt</code> 扣减一次。</li>
<li>IRR 采用正投资回收口径：仅当初始投入为负、未折现总净现金流为正（NPV(0)&gt;0）且正利率区间单根存在时二分求解，否则如实显示“无解”。</li>
<li>偿债备付率 DSCR = 当年净经营现金流 CFADS ÷ 当年还本付息合计；1.2 为经验参考线（非统一监管阈值）。</li>
<li>蒙特卡洛：独立抽取电价、电量达成率、初始造价 3 个乘数（{html.escape(mc_res.mc_cfg.dist_type)}，N={mc_res.mc_cfg.n_samples}，seed={mc_res.mc_cfg.seed}），向量化计算全投资 NPV、IRR 与度电成本，亏损概率取 NPV&lt;0 样本占比。</li>
</ul>

<h2>三、手算与恒等式对账（程序实跑生成）</h2>
<ul>
{rec_html}
</ul>

<h2>四、敏感性分析（龙卷风）</h2>
<table><thead><tr><th>参数（按影响从大到小）</th><th>参数低值</th><th>参数高值</th><th>低值 Δ</th><th>高值 Δ</th></tr></thead><tbody>
{_tornado_html_rows(tornado_df)}
</tbody></table>

<h2>五、结果图表</h2>
{"".join(images_html)}
</div>
</body>
</html>
"""
    return doc.encode("utf-8")
