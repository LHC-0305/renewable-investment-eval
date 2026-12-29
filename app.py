"""新能源项目投资评价模型 Streamlit 交互界面（仅调用 renew_eval 纯函数核心包，不在界面内做财务计算）。"""

from __future__ import annotations

import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from renew_eval.config import (
    ASSET_BESS,
    ASSET_PV,
    DEMO_PARAM_BADGE,
    DIST_NORMAL,
    DIST_TRIANGULAR,
    FINANCE_BADGE,
    PRESET_NAMES,
    REPAY_ANNUITY,
    REPAY_EQUAL_PRINCIPAL,
    MonteCarloConfig,
    ProjectEvalConfig,
    make_preset,
)
from renew_eval.metrics import evaluate
from renew_eval.montecarlo import run_monte_carlo
from renew_eval.reporting import (
    ANNUAL_COL_ZH,
    build_excel_export,
    build_html_report,
    build_mc_summary_rows,
    build_reconciliation_lines,
    to_csv_bytes,
)
from renew_eval.sensitivity import (
    GRID_FIELD_CHOICES_BESS,
    GRID_FIELD_CHOICES_PV,
    break_even_parameter_choices,
    build_default_grid_axes,
    compute_2d_heatmap,
    compute_break_even_curve,
    compute_break_even_table,
    compute_tornado,
)
from renew_eval.tax_copula_realoption import (
    RealOptionConfig,
    TaxPolicyConfig,
    build_operating_value_from_eval,
    build_tax_copula_excel_bytes,
    build_tax_copula_markdown_report,
    copula_monte_carlo,
    evaluate_after_tax,
    lsm_deferral_option,
)

st.set_page_config(
    page_title="新能源项目投资评价模型",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_ORANGE = "#EA580C"
C_RED = "#DC2626"
C_AMBER = "#F59E0B"
C_GREEN = "#16A34A"
C_NAVY = "#0F172A"
C_PURPLE = "#7C3AED"
C_GRAY = "#64748B"

TornadoTargets = {
    "project_npv_wan": "全投资 NPV",
    "equity_npv_wan": "资本金 NPV",
    "levelized_cost_yuan_per_kwh": "平准化度电成本（LCOE/LCOS）",
}


def _pct_label(val: float) -> float:
    return round(float(val) * 100.0, 4)


def _widget_defaults(preset_name: str) -> dict:
    """Compute complete widget state defaults for a preset with exact int/float types."""
    c = make_preset(preset_name)
    d = {
        "w_asset_type": str(c.asset_type),
        "w_capacity_mw": float(c.capacity_mw),
        "w_full_load_hours": float(c.full_load_hours),
        "w_tariff": float(c.tariff_yuan_per_kwh),
        "w_capex_w": float(c.unit_capex_yuan_per_w),
        "w_om_kw": float(c.om_yuan_per_kw_year),
        "w_power_mw": float(c.power_mw),
        "w_energy_mwh": float(c.energy_mwh),
        "w_capex_wh": float(c.unit_capex_yuan_per_wh),
        "w_om_kwh": float(c.om_yuan_per_kwh_year),
        "w_discharge_price": float(c.discharge_price_yuan_per_kwh),
        "w_charge_price": float(c.charge_price_yuan_per_kwh),
        "w_eta_rt": _pct_label(c.round_trip_efficiency),
        "w_dod": _pct_label(c.dod),
        "w_cycles": float(c.cycles_per_day),
        "w_op_days": int(c.operating_days_per_year),
        "w_deg": _pct_label(c.degradation_rate),
        "w_life": int(c.life_years),
        "w_disc": _pct_label(c.discount_rate),
        "w_eq_disc": _pct_label(c.equity_discount_rate),
        "w_salvage": _pct_label(c.salvage_rate),
        "w_price_esc": _pct_label(c.price_escalation),
        "w_om_esc": _pct_label(c.om_escalation),
        "w_debt_ratio": _pct_label(c.debt_ratio),
        "w_loan_rate": _pct_label(c.loan_annual_rate),
        "w_loan_years": int(min(c.loan_years, c.life_years)),
        "w_repay": str(c.repay_method),
        # MC defaults stay consistent and independent of preset so seed comparisons are stable
        "w_mc_dist": DIST_TRIANGULAR,
        "w_mc_n": 2000,
        "w_mc_seed": 42,
        "w_p_down": 15.0,
        "w_p_up": 15.0,
        "w_g_down": 10.0,
        "w_g_up": 10.0,
        "w_c_down": 10.0,
        "w_c_up": 12.0,
        "w_p_cv": 8.0,
        "w_g_cv": 6.0,
        "w_c_cv": 5.0,
        "w_2d_row": "tariff_yuan_per_kwh" if c.asset_type == "光伏" else "discharge_price_yuan_per_kwh",
        "w_2d_col": "unit_capex_yuan_per_w" if c.asset_type == "光伏" else "unit_capex_yuan_per_wh",
    }
    return d


@st.cache_data(show_spinner=False)
def _cached_eval(cfg: ProjectEvalConfig):
    return evaluate(cfg)


@st.cache_data(show_spinner=False)
def _cached_mc(cfg: ProjectEvalConfig, mc_cfg: MonteCarloConfig):
    return run_monte_carlo(cfg, mc_cfg)


@st.cache_data(show_spinner=False)
def _cached_tornado(cfg: ProjectEvalConfig, target_metric: str, swing: float):
    return compute_tornado(cfg, target_metric=target_metric, swing=swing)


@st.cache_data(show_spinner=False)
def _cached_2d(
    cfg: ProjectEvalConfig,
    row_f: str,
    col_f: str,
    target_metric: str,
    row_vals: tuple[float, ...],
    col_vals: tuple[float, ...],
) -> pd.DataFrame:
    df = compute_2d_heatmap(
        cfg,
        row_f,
        col_f,
        row_values=list(row_vals),
        col_values=list(col_vals),
        target_metric=target_metric,
    )
    df.attrs["row_vals"] = list(row_vals)
    df.attrs["col_vals"] = list(col_vals)
    df.attrs["target_label"] = TornadoTargets[target_metric]
    return df


@st.cache_data(show_spinner=False)
def _cached_repay_compare(cfg: ProjectEvalConfig) -> pd.DataFrame:
    a = evaluate(replace(cfg, repay_method=REPAY_ANNUITY))
    b = evaluate(replace(cfg, repay_method=REPAY_EQUAL_PRINCIPAL))
    ma, mb = a.metrics, b.metrics

    def _dsc(x: float | None) -> float:
        return np.nan if x is None else float(x)

    rows = [
        (
            "第 1 年还本付息合计（万元）",
            float(a.annual.loc[1, "debt_service_yuan"] / 1e4),
            float(b.annual.loc[1, "debt_service_yuan"] / 1e4),
        ),
        (
            "第 1 年偿还本金（万元）",
            float(a.annual.loc[1, "principal_yuan"] / 1e4),
            float(b.annual.loc[1, "principal_yuan"] / 1e4),
        ),
        (
            "第 1 年支付利息（万元）",
            float(a.annual.loc[1, "interest_yuan"] / 1e4),
            float(b.annual.loc[1, "interest_yuan"] / 1e4),
        ),
        ("贷款期累计利息总额（万元）", float(ma["total_interest_wan"]), float(mb["total_interest_wan"])),
        ("最小 DSCR（倍）", _dsc(ma["min_dscr"]), _dsc(mb["min_dscr"])),
        ("平均 DSCR（倍）", _dsc(ma["avg_dscr"]), _dsc(mb["avg_dscr"])),
        ("资本金 NPV（万元）", float(ma["equity_npv_wan"]), float(mb["equity_npv_wan"])),
        ("资本金 IRR（%）", _dsc(ma["equity_irr_pct"]), _dsc(mb["equity_irr_pct"])),
        (
            "资本金静态回收期（年）",
            _dsc(ma["equity_static_payback_years"]),
            _dsc(mb["equity_static_payback_years"]),
        ),
    ]

    def _fs(v: float) -> str:
        return "不适用/无解" if np.isnan(v) else f"{v:,.4f}"

    out = pd.DataFrame(
        [
            {
                "指标": name,
                "等额本息": _fs(v1),
                "等额本金": _fs(v2),
                "差额（等额本金−等额本息）": "—" if (np.isnan(v1) or np.isnan(v2)) else f"{v2 - v1:+,.4f}",
            }
            for name, v1, v2 in rows
        ]
    )
    return out


@st.cache_data(show_spinner="正在生成导出文件与离线图文报告……")
def _cached_exports(
    cfg: ProjectEvalConfig,
    mc_cfg: MonteCarloConfig,
    target_metric: str,
    swing: float,
    project_title: str,
) -> tuple[bytes, bytes, bytes, bytes]:
    res = _cached_eval(cfg)
    mc_res = _cached_mc(cfg, mc_cfg)
    tor = _cached_tornado(cfg, target_metric, swing)

    ann_export = res.annual.rename(columns=ANNUAL_COL_ZH).copy()
    # Combine summary block + annual table into one CSV-friendly long export is confusing;
    # export the full annual schedule CSV (clean tabular shape) and put metrics in Excel/JSON.
    csv_bytes = to_csv_bytes(ann_export)
    excel_bytes = build_excel_export(res, tor, mc_res, project_title=project_title)
    html_bytes = build_html_report(res, tor, mc_res, project_title=project_title)
    payload = {
        "数据声明": f"{DEMO_PARAM_BADGE}；{FINANCE_BADGE}；所得税前测算口径",
        "模型版本": "0.1",
        "输入参数": asdict(cfg),
        "核心评价指标": res.metrics,
        "蒙特卡洛参数": asdict(mc_cfg),
        "蒙特卡洛统计": mc_res.summary,
    }
    json_bytes = json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8")
    return csv_bytes, excel_bytes, html_bytes, json_bytes


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if np.isnan(v) else v
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _fmt_opt(val: float | None, digits: int = 2) -> str:
    return "未收回" if val is None else f"{val:.{digits}f}"


def _style_plot(fig: go.Figure, title: str, height: int = 430) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=15, color=C_NAVY)),
        template="plotly_white",
        height=height,
        margin=dict(l=50, r=30, t=65, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=11)),
        hovermode="x unified",
    )
    return fig


def _draw_slider(label: str, key: str, lo: float, hi: float, step: float, fmt: str | None = None):
    if isinstance(st.session_state[key], int) and float(step).is_integer():
        kw: dict = {"label": label, "min_value": int(lo), "max_value": int(hi), "step": int(step), "key": key}
    else:
        kw = {"label": label, "min_value": float(lo), "max_value": float(hi), "step": float(step), "key": key}
        if fmt:
            kw["format"] = fmt
    return st.sidebar.slider(**kw)


@st.cache_data(show_spinner=False)
def _cached_r2_after_tax(cfg: ProjectEvalConfig, pol: TaxPolicyConfig) -> dict:
    """缓存所得税税后测算结果（纯核心函数）。"""
    return evaluate_after_tax(cfg, pol)


@st.cache_data(show_spinner=False)
def _cached_r2_copula(cfg: ProjectEvalConfig, mc_cfg: MonteCarloConfig, rho_pg: float) -> dict:
    """缓存高斯 Copula 相关蒙特卡洛结果（固定随机种子可复现）。"""
    return copula_monte_carlo(cfg, mc_cfg, rho_price_gen=rho_pg, cvar_alpha=0.05)


@st.cache_data(show_spinner=False)
def _cached_r2_option(s0: float, strike: float, rf: float, oc: RealOptionConfig) -> dict:
    """缓存 LSM 样本外实物期权与细分网格 CRR 精确基准结果。"""
    return lsm_deferral_option(s0, strike, rf, oc)


@st.cache_data(show_spinner=False)
def _cached_break_even_table(cfg: ProjectEvalConfig, target_metric: str) -> pd.DataFrame:
    """缓存当前配置 4 参数盈亏平衡临界值表（核心在 renew_eval.sensitivity）。"""
    return compute_break_even_table(cfg, target_metric=target_metric)


@st.cache_data(show_spinner=False)
def _cached_break_even_curve(
    cfg: ProjectEvalConfig,
    field: str,
    target_metric: str,
    be_val: float,
    n_points: int,
) -> pd.DataFrame:
    """缓存单参数 NPV 临界曲线采样点。"""
    return compute_break_even_curve(
        cfg, field, target_metric=target_metric, break_even_value=be_val, n_points=n_points
    )


def _break_even_excel_bytes(table_df: pd.DataFrame, curve_df: pd.DataFrame) -> bytes:
    """内存生成临界值汇总与单参数曲线双表 Excel（openpyxl，不落盘）。"""
    from io import BytesIO

    bio = BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        table_df.drop(columns=["direction_note"], errors="ignore").to_excel(
            writer, sheet_name="临界值汇总", index=False
        )
        curve_df.to_excel(writer, sheet_name="临界曲线", index=False)
    return bio.getvalue()


def _render_break_even_section(cfg: ProjectEvalConfig) -> None:
    """在 Tab 3 底部渲染 NPV=0 盈亏平衡临界值与安全边际分析（核心调用 sensitivity 新增函数）。"""
    st.divider()
    st.subheader("盈亏平衡临界值（NPV=0 数值求根）与安全边际")
    st.caption(
        f"{DEMO_PARAM_BADGE}｜采用 Illinois 改进试位法夹逼求根（纯 Python 实现、零 SciPy 依赖），收敛阈值 |NPV 残差| ≤ 1e-7 万元（0.001 元）；"
        "安全边际自动按参数斜率方向区分收入型与成本型。"
    )
    be_target = st.selectbox(
        "临界值分析目标指标",
        options=["project_npv_wan", "equity_npv_wan"],
        format_func=lambda k: TornadoTargets[k],
        key="w_be_target",
    )
    tbl = _cached_break_even_table(cfg, be_target)

    show_cols = tbl.copy()
    show_cols["临界值状态"] = show_cols.apply(
        lambda r: (
            f"{r['break_even_value']:.4f} {r['unit']}"
            if r["found"] and r["break_even_value"] is not None
            else "搜索区间内无解"
        ),
        axis=1,
    )
    show_cols["安全边际"] = show_cols["safety_margin_rel_pct"].map(
        lambda v: f"{v:.2f}%" if pd.notna(v) and v is not None else "不适用"
    )
    show_cols = show_cols[["label", "base_value", "临界值状态", "安全边际"]].rename(
        columns={"label": "参数", "base_value": "当前基线值"}
    )
    st.dataframe(show_cols, hide_index=True, width="stretch")
    st.caption(
        "按安全边际从小到大排列，排在最上面的参数最脆弱（稍有不利波动即触及 NPV=0）。debt_ratio 不影响全投资税前 NPV，故不在全投资临界值参数内。"
    )

    choices = break_even_parameter_choices(cfg.asset_type)
    f_keys = list(choices.keys())
    sel_col1, sel_col2 = st.columns(2)
    with sel_col1:
        be_field = st.selectbox(
            "临界值曲线绘制参数",
            options=f_keys,
            format_func=lambda k: choices[k],
            key="w_be_curve_field",
        )
    row_sel = tbl.loc[tbl["field"] == be_field].iloc[0]
    be_val = (
        float(row_sel["break_even_value"])
        if row_sel["found"] and row_sel["break_even_value"] is not None
        else None
    )

    curve_df = _cached_break_even_curve(cfg, be_field, be_target, be_val if be_val is not None else -1.0, 31)
    t_lbl = TornadoTargets[be_target]
    fig_be = go.Figure()
    fig_be.add_scatter(
        x=curve_df["param_value"],
        y=curve_df["target_value"],
        mode="lines",
        line=dict(color=C_BLUE, width=2.6),
        name=f"{t_lbl}({row_sel['label']})",
    )
    fig_be.add_hline(y=0.0, line_dash="dash", line_color=C_RED, annotation_text="NPV = 0 保本线")
    if be_val is not None:
        fig_be.add_vline(
            x=be_val, line_dash="dot", line_color=C_ORANGE, annotation_text=f"临界值 {be_val:.4f}"
        )
    fig_be.add_vline(
        x=float(row_sel["base_value"]), line_dash="dot", line_color=C_GREEN, annotation_text="当前基线值"
    )
    _style_plot(fig_be, f"{row_sel['label']} 与 {t_lbl}（万元）关系及 NPV=0 临界点", height=430)
    fig_be.update_xaxes(title_text=choices[be_field])
    fig_be.update_yaxes(title_text=f"{t_lbl}（万元）")
    st.plotly_chart(fig_be, width="stretch")

    if row_sel["found"] and be_val is not None:
        st.markdown(
            f"**当前选中参数结论**：{row_sel['label']}基线值为 **{row_sel['base_value']:.4f} {row_sel['unit']}**，"
            f"临界保本值为 **{be_val:.4f} {row_sel['unit']}**，可承受不利变动空间 **{row_sel['safety_margin_rel_pct']:.2f}%**（{row_sel['direction_note']}）。"
        )
    else:
        st.warning(f"该参数未找到临界值：{row_sel['reason']}")

    b_csv, b_xlsx = st.columns(2)
    with b_csv:
        st.download_button(
            "下载临界值汇总 CSV",
            data=to_csv_bytes(tbl.drop(columns=["direction_note"], errors="ignore")),
            file_name="break_even_summary.csv",
            mime="text/csv",
            key="w_be_dl_csv",
        )
    with b_xlsx:
        st.download_button(
            "下载临界值分析 Excel",
            data=_break_even_excel_bytes(tbl, curve_df),
            file_name="break_even_analysis.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="w_be_dl_xlsx",
        )


def _render_tax_copula_tab(cfg: ProjectEvalConfig) -> None:
    """渲染第 5 页签：税后现金流、Copula 相关风险与延迟投资实物期权（仅调核心函数与内存导出）。"""
    st.caption(
        "本页全部参数（所得税率、三免三减半、折旧政策、相关系数、波动率与持有现金收益率）均为演示假设，非税务裁定或市场预测。"
        "所有计算直接调用 renew_eval.tax_copula_realoption 核心函数，不在界面内另写公式。"
    )

    st.subheader("① 企业所得税、折旧抵税、亏损结转与税收优惠")
    t1, t2, t3, t4 = st.columns(4)
    tax_rate_pct = t1.slider("所得税税率（深化页 %）", 0.0, 40.0, 25.0, 1.0, key="w_r2_tax_rate")
    tax_hol_label = t2.selectbox(
        "所得税优惠模式（深化页）",
        ["无额外优惠", "三免三减半（1-3年免征，4-6年减半）"],
        key="w_r2_tax_hol",
    )
    dep_years = t3.slider("直线折旧年限（深化页 年）", 5, 30, 20, 1, key="w_r2_dep_years")
    dep_sal_pct = t4.slider("折旧残值率（深化页 %）", 0.0, 10.0, 5.0, 0.5, key="w_r2_dep_sal")

    pol_now = TaxPolicyConfig(
        income_tax_rate=tax_rate_pct / 100.0,
        depreciation_years=int(dep_years),
        depreciation_residual_rate=dep_sal_pct / 100.0,
        three_free_three_half=tax_hol_label.startswith("三免"),
    )
    pol_hol = TaxPolicyConfig(
        income_tax_rate=tax_rate_pct / 100.0,
        depreciation_years=int(dep_years),
        depreciation_residual_rate=dep_sal_pct / 100.0,
        three_free_three_half=True,
    )
    tax_now = _cached_r2_after_tax(cfg, pol_now)
    tax_hol = _cached_r2_after_tax(cfg, pol_hol)
    stn = tax_now["summary"]
    sth = tax_hol["summary"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("税后全投资 NPV（深化）", f"{stn['after_tax_project_npv_wan']:+,.2f} 万元")
    irr_txt = (
        "无解/本金未收回"
        if stn["after_tax_project_irr_pct"] is None
        else f"{stn['after_tax_project_irr_pct']:.2f}%"
    )
    m2.metric("税后全投资 IRR（深化）", irr_txt)
    m3.metric("累计企业所得税（深化）", f"{stn['total_income_tax_unlev_wan']:,.2f} 万元")
    m4.metric("利息税盾名义值（深化）", f"{stn['total_interest_tax_shield_nominal_wan']:,.2f} 万元")

    c_a, c_b = st.columns(2)
    with c_a:
        ann_t = tax_now["annual"]
        fig_tax = go.Figure()
        fig_tax.add_bar(
            x=ann_t["year"],
            y=ann_t["income_tax_unlev_yuan"] / 1e4,
            name="当前政策年所得税（万元）",
            marker_color=C_BLUE,
        )
        fig_tax.add_bar(
            x=tax_hol["annual"]["year"],
            y=tax_hol["annual"]["income_tax_unlev_yuan"] / 1e4,
            name="三免三减半年所得税（万元）",
            marker_color=C_AMBER,
            opacity=0.8,
        )
        fig_tax.update_layout(barmode="group")
        fig_tax.update_xaxes(title_text="时点 t（0 为建设期）")
        fig_tax.update_yaxes(title_text="所得税（万元）")
        _style_plot(
            fig_tax,
            f"逐年全投资所得税对比（三免三减半情景税后 NPV：{sth['after_tax_project_npv_wan']:,.2f} 万元）",
        )
        st.plotly_chart(fig_tax, width="stretch")
    with c_b:
        fig_cf = go.Figure()
        fig_cf.add_scatter(
            x=ann_t["year"],
            y=(ann_t["project_cf_after_tax_yuan"] / 1e4).cumsum(),
            name="税后累计未折现现金流",
            line=dict(color=C_BLUE, width=2.5),
        )
        fig_cf.add_scatter(
            x=ann_t["year"],
            y=(ann_t["project_cf_yuan"] / 1e4).cumsum(),
            name="税前累计未折现现金流",
            line=dict(color=C_NAVY, width=2, dash="dash"),
        )
        fig_cf.add_hline(y=0.0, line_dash="dot", line_color=C_RED)
        fig_cf.update_xaxes(title_text="年份 t")
        fig_cf.update_yaxes(title_text="累计现金流（万元）")
        _style_plot(fig_cf, "税前 vs 税后累计现金流回收轨迹")
        st.plotly_chart(fig_cf, width="stretch")
    st.caption(
        f"亏损池期末未弥补余额（全投资口径）：{stn['unrecovered_loss_unlev_end_wan']:,.2f} 万元；"
        f"资本金税后现金流恒等式最大残差：{stn['equity_after_tax_identity_max_resid_yuan']:.2e} 元。"
        "所得税率调至 0% 时税后 NPV 严格回到原税前全投资 NPV。"
    )

    st.divider()
    st.subheader("② Gaussian Copula 量价相关：均值蚕食 vs 波动对冲")
    c1, c2, c3 = st.columns(3)
    rho_pg = c1.slider("量价相关系数 ρ(电价,电量)", -0.8, 0.8, -0.6, 0.1, key="w_r2_rho_pg")
    cv_p_pct = c2.slider("电价波动 CV (%)-Copula页", 0.0, 20.0, 8.0, 1.0, key="w_r2_cv_p")
    cv_g_pct = c3.slider("电量波动 CV (%)-Copula页", 0.0, 20.0, 6.0, 1.0, key="w_r2_cv_g")
    mc_cop_cfg = MonteCarloConfig(
        n_samples=12000,
        seed=42,
        dist_type=DIST_NORMAL,
        price_cv=cv_p_pct / 100.0,
        gen_cv=cv_g_pct / 100.0,
        capex_cv=0.05,
    )
    cop = _cached_r2_copula(cfg, mc_cop_cfg, float(rho_pg))
    cs = cop["summary"]
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Copula NPV 均值", f"{cs['copula']['npv_mean_wan']:,.2f} 万元")
    mc2.metric("Copula NPV 标准差", f"{cs['copula']['npv_std_wan']:,.2f} 万元")
    mc3.metric("Copula CVaR 下尾均值", f"{cs['copula']['cvar_wan']:,.2f} 万元")
    mc4.metric("Copula 亏损概率", f"{cs['copula']['prob_npv_negative_pct']:.2f}%")

    cc1, cc2 = st.columns(2)
    with cc1:
        x_ind = np.sort(cop["samples_independent_npv_wan"])
        x_cop = np.sort(cop["samples_copula_npv_wan"])
        y_cdf = (np.arange(len(x_ind), dtype=float) + 1.0) / float(len(x_ind))
        fig_cdf2 = go.Figure()
        fig_cdf2.add_scatter(
            x=x_ind, y=y_cdf, name="独立基准 ρ=0 经验 CDF", line=dict(color=C_NAVY, width=2.4)
        )
        fig_cdf2.add_scatter(
            x=x_cop, y=y_cdf, name=f"Copula ρ={rho_pg:+.2f} 经验 CDF", line=dict(color=C_ORANGE, width=2.4)
        )
        fig_cdf2.update_xaxes(title_text="全投资 NPV（万元）")
        fig_cdf2.update_yaxes(title_text="经验累积概率", range=[0, 1])
        _style_plot(fig_cdf2, "Copula 相关 vs 独立：NPV 经验分布函数（CDF）对比")
        st.plotly_chart(fig_cdf2, width="stretch")
    with cc2:
        crv = cop["curve"]
        fig_curve = go.Figure()
        fig_curve.add_scatter(
            x=crv["rho_price_gen"],
            y=crv["cvar_wan"],
            name="下尾 5% CVaR（万元）",
            line=dict(color=C_BLUE, width=2.4),
            mode="lines+markers",
        )
        fig_curve.add_scatter(
            x=crv["rho_price_gen"],
            y=crv["npv_mean_wan"],
            name="NPV 均值（万元）",
            line=dict(color=C_TEAL, width=2, dash="dot"),
            mode="lines+markers",
        )
        fig_curve.update_xaxes(title_text="量价相关系数 ρ(电价,电量)")
        fig_curve.update_yaxes(title_text="金额（万元）")
        _style_plot(fig_curve, "量价相关系数对 NPV 均值与左尾 CVaR 的影响曲线")
        st.plotly_chart(fig_curve, width="stretch")
    st.caption(
        f"闭式矩 5σ 检验可用={cs['analytic_check_available']}（正态边际、造价独立、无截断时可用），"
        f"均值检验通过={cs['mean_within_5se']}、标准差检验通过={cs['std_within_5se']}。"
        "核心规律：对收入 P×Q，负相关压低期望乘积（均值蚕食）同时降低乘积方差（自然对冲）；正相关则同向放大尾部风险。"
    )

    st.divider()
    st.subheader("③ 延迟投资实物期权：LSM 样本外策略 vs 细分网格 CRR 精确基准")
    r1, r2, r3 = st.columns(3)
    k_opt = r1.slider("最大可延迟年数（期权页）", 1, 8, 4, 1, key="w_r2_ro_k")
    sigma_opt = r2.slider("标的价值波动率 σ（期权页）", 0.0, 0.60, 0.25, 0.05, key="w_r2_ro_sigma")
    q_opt = r3.slider("持有等待现金收益率 q（期权页）", 0.0, 0.15, 0.05, 0.01, key="w_r2_ro_q")
    s0_val, k_val = build_operating_value_from_eval(cfg)
    oc_ui = RealOptionConfig(
        deferral_years=int(k_opt),
        volatility=float(sigma_opt),
        cash_yield_rate=float(q_opt),
        n_basis=4,
        n_train=30000,
        n_test=30000,
        seed=42,
    )
    try:
        opt = _cached_r2_option(s0_val, k_val, 0.03, oc_ui)
        osum = opt["summary"]
        ro1, ro2, ro3, ro4 = st.columns(4)
        ro1.metric("实物期权总价值（含立即）", f"{osum['lsm_total_value_with_immediate_wan']:,.2f} 万元")
        ro2.metric("实物期权溢价（相对静态）", f"{osum['real_option_premium_over_static_npv_wan']:,.2f} 万元")
        ro3.metric("CRR 精确总价值（含立即）", f"{osum['crr_total_value_wan']:,.2f} 万元")
        ro4.metric("LSM 样本外 Bermudan 价值", f"{osum['lsm_bermudan_value_wan']:,.2f} 万元")

        d1, d2 = st.columns(2)
        with d1:
            dist = opt["exercise_distribution"]
            fig_dist = go.Figure()
            fig_dist.add_bar(
                x=dist["exercise_year"],
                y=dist["probability"] * 100.0,
                marker_color=C_BLUE,
                text=[f"{p * 100:.1f}%" for p in dist["probability"]],
                textposition="outside",
            )
            fig_dist.update_xaxes(title_text="行权年份（0 = 从未行权/期权未使用）")
            fig_dist.update_yaxes(title_text="样本外路径占比（%）")
            _style_plot(fig_dist, "LSM 样本外最优策略行权年份概率分布（rf=3% 固定演示无风险利率）")
            st.plotly_chart(fig_dist, width="stretch")
        with d2:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"口径": "立即投资静态 NPV（万元）", "数值": round(osum["immediate_npv_wan"], 2)},
                        {
                            "口径": "CRR 纯 Bermudan 精确值（万元）",
                            "数值": round(osum["crr_bermudan_value_wan"], 2),
                        },
                        {"口径": "CRR 含立即总价值（万元）", "数值": round(osum["crr_total_value_wan"], 2)},
                        {
                            "口径": "LSM 训练样本内价值（上偏对照，万元）",
                            "数值": round(osum["lsm_train_in_sample_value_wan"], 2),
                        },
                        {"口径": "LSM 样本外策略 SE（万元）", "数值": round(osum["lsm_bermudan_se_wan"], 2)},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        st.caption(
            f"条件平均行权年份：{osum['avg_exercise_year_conditional']:.2f} 年（未行权概率 {osum['never_exercise_probability'] * 100:.2f}%）；"
            "样本外 LSM 是真实最优停时价值的策略下界估计（差距=策略次优+蒙特卡洛噪声），细分网格 CRR 无回归近似偏差。"
        )
        opt_dist_for_export = opt["exercise_distribution"]
        opt_sum_for_export = osum
    except ValueError as exc:
        st.warning(f"当前期权参数组合超出数值稳定域：{exc}")
        opt_dist_for_export = pd.DataFrame({"exercise_year": [0], "probability": [1.0]})
        opt_sum_for_export = {
            "immediate_npv_wan": float("nan"),
            "lsm_bermudan_value_wan": float("nan"),
            "crr_bermudan_value_wan": float("nan"),
            "lsm_total_value_with_immediate_wan": float("nan"),
            "crr_total_value_wan": float("nan"),
        }

    st.subheader("深化页导出（CSV / 多表 Excel / Markdown 报告，全部内存生成）")
    tax_ann_export = tax_now["annual"].round(4)
    summary_rows = [
        {"category": "所得税", "metric": "税后全投资NPV(万元)", "value": stn["after_tax_project_npv_wan"]},
        {"category": "所得税", "metric": "累计所得税(万元)", "value": stn["total_income_tax_unlev_wan"]},
        {"category": "Copula", "metric": "NPV均值(万元)", "value": cs["copula"]["npv_mean_wan"]},
        {"category": "Copula", "metric": "NPV标准差(万元)", "value": cs["copula"]["npv_std_wan"]},
        {"category": "Copula", "metric": "CVaR(万元)", "value": cs["copula"]["cvar_wan"]},
    ]
    excel_bytes_r2 = build_tax_copula_excel_bytes(
        tax_ann_export, cop["curve"], opt_dist_for_export, summary_rows
    )
    csv_bytes_r2 = to_csv_bytes(tax_ann_export)
    md_bytes_r2 = build_tax_copula_markdown_report(
        stn,
        cs,
        opt_sum_for_export,
        "全部为演示参数与模拟假设，非真实可研或税务意见；样本外 LSM 为策略下界估计。",
    ).encode("utf-8")
    e1, e2, e3 = st.columns(3)
    e1.download_button(
        "下载深化页税后 CSV",
        data=csv_bytes_r2,
        file_name="renewable_tax_copula_after_tax.csv",
        mime="text/csv",
        width="stretch",
    )
    e2.download_button(
        "下载深化页多表 Excel",
        data=excel_bytes_r2,
        file_name="renewable_tax_copula_models.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
    e3.download_button(
        "下载深化页 Markdown 报告",
        data=md_bytes_r2,
        file_name="renewable_tax_copula_report.md",
        mime="text/markdown",
        width="stretch",
    )


def main() -> None:
    st.title("新能源项目投资评价模型（光伏 LCOE / 储能 LCOS）")
    st.caption(
        f"{DEMO_PARAM_BADGE}；{FINANCE_BADGE}。所有指标实时计算并满足现金流与折现恒等式，非特定项目可研结论或收益承诺。"
    )

    st.sidebar.header("1. 情景预设与资产类型")
    preset_name = st.sidebar.selectbox("预设情景（示例参数）", PRESET_NAMES, key="preset_name")

    # Sync widget defaults only when preset selection changes (never clobber user's subsequent edits)
    if st.session_state.get("_synced_preset") != preset_name:
        for k, v in _widget_defaults(preset_name).items():
            st.session_state[k] = v
        st.session_state["_synced_preset"] = preset_name

    asset_type = st.sidebar.selectbox("资产类型", [ASSET_PV, ASSET_BESS], key="w_asset_type")

    st.sidebar.header("2. 规模、电价与造价（示例参数）")
    if asset_type == ASSET_PV:
        capacity_mw = _draw_slider("光伏装机规模 (MW)", "w_capacity_mw", 1.0, 1000.0, 1.0, "%.0f")
        full_load_hours = _draw_slider(
            "首年等效利用小时 (h)", "w_full_load_hours", 500.0, 2500.0, 10.0, "%.0f"
        )
        tariff = _draw_slider("上网电价 (元/kWh)", "w_tariff", 0.10, 1.00, 0.01, "%.2f")
        capex_w = _draw_slider("光伏单位造价 EPC (元/W)", "w_capex_w", 1.0, 6.0, 0.05, "%.2f")
        om_kw = _draw_slider("年运维费单价 (元/(kW·年))", "w_om_kw", 5.0, 120.0, 1.0, "%.0f")
        deg_pct = _draw_slider("年发电量衰减率 (%)", "w_deg", 0.0, 3.0, 0.05, "%.2f")
        # Inactive BESS fields keep valid default bounds in config
        bess_kwargs = dict(
            power_mw=10.0,
            energy_mwh=20.0,
            unit_capex_yuan_per_wh=1.2,
            om_yuan_per_kwh_year=10.0,
            discharge_price_yuan_per_kwh=1.05,
            charge_price_yuan_per_kwh=0.30,
            round_trip_efficiency=0.88,
            dod=0.90,
            cycles_per_day=1.0,
            operating_days_per_year=330,
        )
        pv_kwargs = dict(
            capacity_mw=capacity_mw,
            full_load_hours=full_load_hours,
            tariff_yuan_per_kwh=tariff,
            unit_capex_yuan_per_w=capex_w,
            om_yuan_per_kw_year=om_kw,
        )
    else:
        power_mw = _draw_slider("额定功率 (MW)", "w_power_mw", 1.0, 500.0, 1.0, "%.0f")
        energy_mwh = _draw_slider("额定储能容量 (MWh)", "w_energy_mwh", 1.0, 2000.0, 1.0, "%.0f")
        capex_wh = _draw_slider("储能单位造价 (元/Wh)", "w_capex_wh", 0.3, 3.0, 0.05, "%.2f")
        om_kwh = _draw_slider("储能年运维单价 (元/(kWh·年))", "w_om_kwh", 1.0, 50.0, 0.5, "%.1f")
        discharge_price = _draw_slider(
            "放电收益单价（替代峰购电价或上网电价） (元/kWh)", "w_discharge_price", 0.1, 2.0, 0.01, "%.2f"
        )
        charge_price = _draw_slider("充电购电价 (元/kWh)", "w_charge_price", 0.05, 1.50, 0.01, "%.2f")
        eta_pct = _draw_slider("交流往返效率 η_rt (%)", "w_eta_rt", 70.0, 96.0, 0.5, "%.1f")
        dod_pct = _draw_slider("放电深度 DoD (%)", "w_dod", 50.0, 100.0, 1.0, "%.0f")
        cycles = _draw_slider("日均等效循环次数", "w_cycles", 0.2, 3.0, 0.1, "%.1f")
        op_days = _draw_slider("年运行天数 (天)", "w_op_days", 200, 365, 5)
        deg_pct = _draw_slider("年容量衰减率 (%)", "w_deg", 0.0, 6.0, 0.1, "%.2f")
        pv_kwargs = dict(
            capacity_mw=50.0,
            full_load_hours=1250.0,
            tariff_yuan_per_kwh=0.32,
            unit_capex_yuan_per_w=3.2,
            om_yuan_per_kw_year=40.0,
        )
        bess_kwargs = dict(
            power_mw=power_mw,
            energy_mwh=energy_mwh,
            unit_capex_yuan_per_wh=capex_wh,
            om_yuan_per_kwh_year=om_kwh,
            discharge_price_yuan_per_kwh=discharge_price,
            charge_price_yuan_per_kwh=charge_price,
            round_trip_efficiency=eta_pct / 100.0,
            dod=dod_pct / 100.0,
            cycles_per_day=cycles,
            operating_days_per_year=int(op_days),
        )

    st.sidebar.header("3. 评价期、折现率与价格涨幅")
    life_years = int(_draw_slider("评价期（运营年限，年）", "w_life", 5, 30, 1))
    disc = _draw_slider("全投资折现率 (%)", "w_disc", 1.0, 15.0, 0.1, "%.2f") / 100.0
    eq_disc = _draw_slider("资本金折现率 (%)", "w_eq_disc", 1.0, 20.0, 0.1, "%.2f") / 100.0
    salvage_pct = _draw_slider("期末残值率（占初始投资 %）", "w_salvage", 0.0, 20.0, 0.5, "%.1f")
    price_esc = _draw_slider("电价年变化率（名义涨幅，%）", "w_price_esc", -3.0, 8.0, 0.1, "%.2f") / 100.0
    om_esc = _draw_slider("运维费年涨幅 (%)", "w_om_esc", 0.0, 8.0, 0.1, "%.2f") / 100.0

    st.sidebar.header("4. 融资与还款参数（示例）")
    debt_ratio_pct = _draw_slider("贷款比例（占初始投资 %）", "w_debt_ratio", 0.0, 95.0, 5.0, "%.0f")
    loan_rate_pct = _draw_slider("贷款年利率 (%)", "w_loan_rate", 0.0, 10.0, 0.1, "%.2f")
    if st.session_state["w_loan_years"] > life_years:
        st.session_state["w_loan_years"] = life_years
    loan_years = int(_draw_slider("贷款期限（年，≤评价期）", "w_loan_years", 1, life_years, 1))
    repay_method = st.sidebar.selectbox("还款方式", [REPAY_ANNUITY, REPAY_EQUAL_PRINCIPAL], key="w_repay")

    st.sidebar.header("5. 蒙特卡洛不确定性设置")
    mc_dist = st.sidebar.selectbox("乘数抽样分布", [DIST_TRIANGULAR, DIST_NORMAL], key="w_mc_dist")
    mc_n = int(_draw_slider("抽样次数 N", "w_mc_n", 500, 10000, 500))
    mc_seed = int(
        st.sidebar.number_input("随机种子 seed", min_value=0, max_value=999999, step=1, key="w_mc_seed")
    )
    if mc_dist == DIST_TRIANGULAR:
        with st.sidebar.expander("三角分布 (低, 众数=1, 高) 偏移设置", expanded=False):
            p_down = st.slider("电价下偏幅度 (%)", 0.0, 50.0, key="w_p_down")
            p_up = st.slider("电价上偏幅度 (%)", 0.0, 50.0, key="w_p_up")
            g_down = st.slider("电量下偏幅度 (%)", 0.0, 50.0, key="w_g_down")
            g_up = st.slider("电量上偏幅度 (%)", 0.0, 50.0, key="w_g_up")
            c_down = st.slider("造价下偏幅度 (%)", 0.0, 50.0, key="w_c_down")
            c_up = st.slider("造价上偏幅度 (%)", 0.0, 50.0, key="w_c_up")
        price_tri = (max(0.05, 1.0 - p_down / 100.0), 1.0, 1.0 + p_up / 100.0)
        gen_tri = (max(0.05, 1.0 - g_down / 100.0), 1.0, 1.0 + g_up / 100.0)
        capex_tri = (max(0.05, 1.0 - c_down / 100.0), 1.0, 1.0 + c_up / 100.0)
        mc_cfg = MonteCarloConfig(
            n_samples=mc_n,
            seed=mc_seed,
            dist_type=mc_dist,
            price_tri=price_tri,
            gen_tri=gen_tri,
            capex_tri=capex_tri,
        )
    else:
        with st.sidebar.expander("正态分布变异系数 CV（标准差，均值=1）", expanded=False):
            p_cv = st.slider("电价 CV (%)", 0.0, 30.0, key="w_p_cv")
            g_cv = st.slider("电量 CV (%)", 0.0, 30.0, key="w_g_cv")
            c_cv = st.slider("造价 CV (%)", 0.0, 20.0, key="w_c_cv")
        st.sidebar.caption("提示：将三个 CV 全部设为 0，可验证所有样本精确退化为确定性基准结果。")
        mc_cfg = MonteCarloConfig(
            n_samples=mc_n,
            seed=mc_seed,
            dist_type=mc_dist,
            price_cv=p_cv / 100.0,
            gen_cv=g_cv / 100.0,
            capex_cv=c_cv / 100.0,
        )

    try:
        cfg = ProjectEvalConfig(
            asset_type=asset_type,
            life_years=life_years,
            discount_rate=disc,
            equity_discount_rate=eq_disc,
            salvage_rate=salvage_pct / 100.0,
            price_escalation=price_esc,
            om_escalation=om_esc,
            degradation_rate=deg_pct / 100.0,
            debt_ratio=debt_ratio_pct / 100.0,
            loan_annual_rate=loan_rate_pct / 100.0,
            loan_years=loan_years,
            repay_method=repay_method,
            **pv_kwargs,
            **bess_kwargs,
        )
    except ValueError as exc:
        st.error(f"参数组合未通过校验：{exc}")
        st.stop()
        return

    res = _cached_eval(cfg)
    m = res.metrics
    ann = res.annual
    mc_res = _cached_mc(cfg, mc_cfg)
    recon = build_reconciliation_lines(res, mc_res)
    is_pv = asset_type == ASSET_PV

    # ---------------- Top KPI cards ----------------
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("初始投资 CAPEX", f"{m['capex_wan']:,.2f} 万元")
    k2.metric(
        "全投资 NPV",
        f"{m['project_npv_wan']:+,.2f} 万元",
        help=f"按全投资折现率 {cfg.discount_rate * 100:.2f}% 折现，所得税前",
    )
    k3.metric(
        "全投资 IRR", "无解（本金未收回）" if m["project_irr_pct"] is None else f"{m['project_irr_pct']:.2f}%"
    )
    k4.metric(m["levelized_cost_label"], f"{m['levelized_cost_yuan_per_kwh']:.4f} 元/kWh")
    spb_txt = _fmt_opt(m["project_static_payback_years"])
    dpb_txt = _fmt_opt(m["project_dynamic_payback_years"])
    k5.metric("静态 / 动态回收期", f"{spb_txt} / {dpb_txt} 年")
    k6.metric("最小 DSCR", "不适用（无贷款）" if m["min_dscr"] is None else f"{m['min_dscr']:.2f} 倍")

    with st.expander("核心公式与边界假设速览（点击展开）", expanded=False):
        st.markdown(
            r"""
- **净经营现金流 CFADS**：$\mathrm{CFADS}_t = R_t - C_{\text{chg},t} - \mathrm{OM}_t$（残值不计入 CFADS，单独计入末年现金流）。
- **全投资与资本金现金流恒等式**：$\mathrm{CF}_{\text{eq},t} = \mathrm{CF}_{\text{proj},t} + \text{借款流入}_t - \text{还本}_t - \text{付息}_t$；未折现全周期求和满足 $\sum \mathrm{CF}_{\text{eq}} = \sum \mathrm{CF}_{\text{proj}} - \text{总利息}$。
- **LCOE（光伏）** 与 **LCOS（储能）严格区分**：$\mathrm{LCOE} = \frac{I_0 + \mathrm{PV}(\mathrm{OM}) - \mathrm{PV}(\text{残值})}{\mathrm{PV}(E_{\text{上网}})}$；$\mathrm{LCOS} = \frac{I_0 + \mathrm{PV}(\mathrm{OM}) + \mathrm{PV}(C_{\text{充电}}) - \mathrm{PV}(\text{残值})}{\mathrm{PV}(E_{\text{放电,AC}})}$。
- **桥接恒等式**：$\mathrm{NPV}_{\text{全投资}} = \mathrm{PV}(\text{收入序列}) - (\text{LCOE 或 LCOS}) \times \mathrm{PV}(\text{上网或放电电量})$，对任意电价涨幅严格成立。
- **储能效率只乘一次**：交流放电电量 $E_{\text{dis}} = E_{\text{chg}} \times \eta_{\text{rt}}$，充电按 $E_{\text{chg}} \times p_{\text{chg}}$ 计费、放电按 $E_{\text{dis}} \times p_{\text{dis}}$ 计收益，绝不二次扣效率。
- **税费与边界**：所得税前口径，不计增值税及附加、不计所得税与折旧抵税；1.2 倍 DSCR 仅标注为行业经验参考线而非监管阈值。
            """.strip()
        )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "核心指标与现金流",
            "融资还款与 DSCR",
            "敏感性与二维矩阵",
            "蒙特卡洛风险与导出",
            "税后·Copula·实物期权",
        ]
    )

    # ---------------- Tab 1: Cashflow & payback ----------------
    with tab1:
        c1, c2 = st.columns([1.05, 1.35])
        with c1:
            n = cfg.life_years
            yrs = sorted({1, max(2, n // 5), max(3, n // 2), n})
            sub = ann[ann["year"].isin(yrs)]
            labels = [f"第{int(y)}年" for y in sub["year"]]
            rev = sub["revenue_yuan"].to_numpy() / 1e4
            cfads = sub["cfads_yuan"].to_numpy() / 1e4
            fig1 = go.Figure()
            fig1.add_bar(
                x=labels,
                y=rev,
                name="营业收入（售电/放电）",
                marker_color=C_BLUE,
                text=[f"{v:,.1f}" for v in rev],
                textposition="outside",
            )
            fig1.add_bar(
                x=labels,
                y=cfads,
                name="净经营现金流（CFADS）",
                marker_color=C_TEAL,
                text=[f"{v:,.1f}" for v in cfads],
                textposition="outside",
            )
            fig1.update_yaxes(title_text="金额（万元）")
            fig1.update_xaxes(title_text="典型运营年份")
            ymax = float(max(np.max(rev), np.max(cfads), 1.0))
            ymin = float(min(np.min(rev), np.min(cfads), 0.0))
            fig1.update_yaxes(range=[ymin * 1.2 - 0.05 * ymax, ymax * 1.25])
            _style_plot(fig1, f"{asset_type}典型年份营业收入与净经营现金流 CFADS（单位：万元）")
            st.plotly_chart(fig1, width="stretch")
        with c2:
            fig2 = go.Figure()
            fig2.add_scatter(
                x=ann["year"],
                y=ann["project_cum_cf_yuan"] / 1e4,
                mode="lines",
                name="全投资累计未折现现金流",
                line=dict(color=C_NAVY, width=3),
            )
            fig2.add_scatter(
                x=ann["year"],
                y=ann["equity_cum_cf_yuan"] / 1e4,
                mode="lines",
                name="资本金累计未折现现金流",
                line=dict(color=C_ORANGE, width=2.6),
            )
            fig2.add_scatter(
                x=ann["year"],
                y=ann["project_cum_pv_yuan"] / 1e4,
                mode="lines",
                name="全投资累计折现现金流（NPV 轨迹）",
                line=dict(color=C_BLUE, width=2, dash="dot"),
            )
            fig2.add_hline(y=0.0, line_dash="dash", line_color=C_RED, annotation_text="盈亏平衡线 (0)")
            fig2.update_xaxes(title_text="年份 t（0 为建设投资时点）")
            fig2.update_yaxes(title_text="累计现金流（万元）")
            _style_plot(fig2, f"累计现金流与回收进程（全投资静态回收期：{spb_txt} 年，动态：{dpb_txt} 年）")
            st.plotly_chart(fig2, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            ops = ann[ann["year"] >= 1]
            fig_e = go.Figure()
            fig_e.add_bar(
                x=ops["year"],
                y=ops["energy_out_kwh"] / 1e4,
                name=f"年{cfg.energy_output_label}（万kWh）",
                marker_color=C_BLUE,
                opacity=0.85,
            )
            fig_e.update_xaxes(title_text="运营年份")
            fig_e.update_yaxes(title_text="电量（万kWh）")
            _style_plot(
                fig_e, f"逐年{cfg.energy_output_label}（体现年衰减率 {cfg.degradation_rate * 100:.2f}%）"
            )
            st.plotly_chart(fig_e, width="stretch")
        with c4:
            fig_r = go.Figure()
            fig_r.add_scatter(
                x=ops["year"],
                y=ops["cfads_yuan"] / 1e4,
                mode="lines+markers",
                name="CFADS（万元）",
                line=dict(color=C_TEAL, width=2.5),
            )
            if not is_pv:
                fig_r.add_scatter(
                    x=ops["year"],
                    y=ops["charge_cost_yuan"] / 1e4,
                    mode="lines",
                    name="充电成本（万元）",
                    line=dict(color=C_ORANGE, dash="dash"),
                )
            fig_r.update_xaxes(title_text="运营年份")
            fig_r.update_yaxes(title_text="金额（万元）")
            _style_plot(fig_r, "逐年经营现金流（CFADS）变化趋势")
            st.plotly_chart(fig_r, width="stretch")

        st.subheader("逐年财务指标汇总（中文列名）")
        show_cols = [
            "year",
            "energy_out_kwh",
            "revenue_yuan",
            "charge_cost_yuan",
            "om_yuan",
            "cfads_yuan",
            "project_cf_yuan",
            "equity_cf_yuan",
            "dscr",
        ]
        tbl = ann[show_cols].rename(columns=ANNUAL_COL_ZH)
        for c in tbl.columns:
            if c not in ("年份t(年)", "偿债备付率DSCR(倍)"):
                tbl[c] = tbl[c].round(2)
        tbl["偿债备付率DSCR(倍)"] = tbl["偿债备付率DSCR(倍)"].round(3)
        st.dataframe(tbl, width="stretch", height=360, hide_index=True)

        st.info(
            "手算对账 1/2：\n\n"
            + recon["capex_line"]
            + "\n\n"
            + recon["year1_line"]
            + "\n\n"
            + recon["bridge_line"]
        )
        st.caption(recon["cf_id_line"])

    # ---------------- Tab 2: Debt & DSCR ----------------
    with tab2:
        st.subheader("等额本息 vs 等额本金 同参数实时对比")
        st.dataframe(_cached_repay_compare(cfg), width="stretch", hide_index=True)

        if m["min_dscr"] is None:
            st.info("当前贷款比例为 0%（全资本金投入），无债务还本付息，偿债备付率 DSCR 不适用。")
        else:
            loan_sub = ann[ann["debt_service_yuan"] > 1e-6]
            d1, d2 = st.columns(2)
            with d1:
                fig_d = make_subplots(specs=[[{"secondary_y": True}]])
                fig_d.add_bar(
                    x=loan_sub["year"],
                    y=loan_sub["principal_yuan"] / 1e4,
                    name="偿还本金（万元）",
                    marker_color=C_BLUE,
                    secondary_y=False,
                )
                fig_d.add_bar(
                    x=loan_sub["year"],
                    y=loan_sub["interest_yuan"] / 1e4,
                    name="支付利息（万元）",
                    marker_color=C_AMBER,
                    secondary_y=False,
                )
                fig_d.add_scatter(
                    x=loan_sub["year"],
                    y=loan_sub["ending_balance_yuan"] / 1e4,
                    name="期末贷款余额（万元，右轴）",
                    mode="lines+markers",
                    line=dict(color=C_NAVY, width=2.5),
                    secondary_y=True,
                )
                fig_d.update_yaxes(title_text="年度还本付息（万元）", secondary_y=False)
                fig_d.update_yaxes(title_text="期末贷款余额（万元）", secondary_y=True)
                fig_d.update_xaxes(title_text="贷款还本年度")
                _style_plot(
                    fig_d,
                    f"还本付息计划与贷款余额（{cfg.repay_method}，累计利息 {m['total_interest_wan']:,.2f} 万元）",
                    height=420,
                )
                fig_d.update_layout(barmode="stack")
                st.plotly_chart(fig_d, width="stretch")
            with d2:
                rv = loan_sub["dscr"].to_numpy()
                colors = [C_GREEN if v >= 1.2 else (C_AMBER if v >= 1.0 else C_RED) for v in rv]
                fig_s = go.Figure()
                fig_s.add_bar(
                    x=loan_sub["year"],
                    y=rv,
                    marker_color=colors,
                    name="逐年 DSCR",
                    text=[f"{v:.2f}" for v in rv],
                    textposition="outside",
                    customdata=np.column_stack(
                        [loan_sub["cfads_yuan"] / 1e4, loan_sub["debt_service_yuan"] / 1e4]
                    ),
                    hovertemplate="第%{x}年<br>DSCR = %{y:.4f} 倍<br>CFADS = %{customdata[0]:.2f} 万元<br>本息 = %{customdata[1]:.2f} 万元<extra></extra>",
                )
                fig_s.add_hline(y=1.0, line_dash="dash", line_color=C_RED, annotation_text="1.0 偿债临界线")
                fig_s.add_hline(
                    y=1.2, line_dash="dot", line_color=C_AMBER, annotation_text="1.2 行业经验参考线"
                )
                lo_y = max(0.0, float(min(np.min(rv), 1.0)) - 0.12 * max(float(np.max(rv)), 1.2))
                hi_y = float(max(np.max(rv), 1.3)) * 1.2
                fig_s.update_yaxes(title_text="DSCR（倍）", range=[lo_y, hi_y])
                fig_s.update_xaxes(title_text="贷款还本年度")
                _style_plot(
                    fig_s,
                    f"逐年偿债备付率 DSCR = CFADS ÷ 当期本息（最小 {m['min_dscr']:.2f}，平均 {m['avg_dscr']:.2f}）",
                    height=420,
                )
                fig_s.update_layout(showlegend=False)
                st.plotly_chart(fig_s, width="stretch")

        st.info("融资手算对账：\n\n" + recon["loan_line"])
        st.caption(
            "判读规则：DSCR < 1.0 表示当年 CFADS 不足以覆盖还本付息（存在偿债缺口）；1.0–1.2 为偏紧区间；≥1.2 为行业常见经验安全线（非强制监管标准）。资本金 IRR 高于全投资 IRR 的前提是项目全投资收益率高于贷款利率（正杠杆效应）。"
        )

    # ---------------- Tab 3: Sensitivity & 2D matrix ----------------
    with tab3:
        st.subheader("单因素敏感性龙卷风分析")
        sc1, sc2 = st.columns([2, 1])
        with sc1:
            target_metric = st.selectbox(
                "敏感性分析目标指标",
                options=list(TornadoTargets.keys()),
                format_func=lambda k: (
                    TornadoTargets[k]
                    if k != "levelized_cost_yuan_per_kwh"
                    else f"平准化度电成本（{m['levelized_cost_label']}）"
                ),
                key="w_tor_target",
            )
        with sc2:
            swing_pct = st.slider(
                "非折现率参数扰动幅度 ±(%)", min_value=5, max_value=40, value=20, step=5, key="w_tor_swing"
            )

        tor = _cached_tornado(cfg, target_metric, swing_pct / 100.0)
        t_label = str(tor.attrs["target_label"])
        t_unit = str(tor.attrs["target_unit"])
        base_val = float(tor["base_target"].iloc[0])

        # Order bars so largest impact span appears at the top (matches README figure 3)
        order_df = tor.sort_values("impact_span", ascending=False)
        y_order = list(order_df["label"])
        long_rows = []
        for _, r in order_df.iterrows():
            long_rows.append(
                {
                    "参数": r["label"],
                    "Δ": float(r["low_delta"]),
                    "方向": "增加" if r["low_delta"] >= 0 else "减少",
                    "侧": f"参数低值 {r['low_range_text']}",
                }
            )
            long_rows.append(
                {
                    "参数": r["label"],
                    "Δ": float(r["high_delta"]),
                    "方向": "增加" if r["high_delta"] >= 0 else "减少",
                    "侧": f"参数高值 {r['high_range_text']}",
                }
            )
        long_df = pd.DataFrame(long_rows)

        fig_t = go.Figure()
        for direction, col, name in (
            ("增加", C_BLUE, f"{t_label} 增加（Δ > 0）"),
            ("减少", C_ORANGE, f"{t_label} 减少（Δ < 0）"),
        ):
            sub_d = long_df[long_df["方向"] == direction]
            fig_t.add_bar(
                x=sub_d["Δ"],
                y=sub_d["参数"],
                orientation="h",
                name=name,
                marker_color=col,
                text=[f"{v:+,.4f}" if t_unit == "元/kWh" else f"{v:+,.2f}" for v in sub_d["Δ"]],
                textposition="outside",
                customdata=np.column_stack([sub_d["侧"].to_numpy(), sub_d["Δ"].to_numpy()]),
                hovertemplate="%{y}<br>%{customdata[0]}<br>Δ = %{x:,.4f}<extra></extra>",
            )
        fig_t.add_vline(x=0.0, line_color=C_NAVY, line_width=1.5)
        fig_t.update_yaxes(categoryorder="array", categoryarray=y_order[::-1], title_text="")
        fig_t.update_xaxes(title_text=f"{t_label} 相对基准值的变化量 Δ（{t_unit}）")
        step_pp = swing_pct / 100.0 * 5.0
        _style_plot(
            fig_t,
            f"{t_label} 单因素敏感性龙卷风（基准值 = {base_val:,.2f} {t_unit}）｜非折现率参数 ±{swing_pct}% / 折现率 ±{step_pp:.2f} 个百分点（自上而下影响由大到小）",
            height=470,
        )
        fig_t.update_layout(barmode="overlay", hovermode="closest")
        st.plotly_chart(fig_t, width="stretch")

        t_show = pd.DataFrame(
            {
                "参数（自上而下影响从大到小）": order_df["label"].to_numpy(),
                "参数低值": order_df["low_range_text"].to_numpy(),
                "参数高值": order_df["high_range_text"].to_numpy(),
                f"低值 Δ（{t_unit}）": order_df["low_delta"].round(4).to_numpy(),
                f"高值 Δ（{t_unit}）": order_df["high_delta"].round(4).to_numpy(),
                f"影响跨度（{t_unit}）": order_df["impact_span"].round(4).to_numpy(),
            }
        )
        st.dataframe(t_show, width="stretch", hide_index=True)
        st.caption(
            "口径说明：low_range_text / high_range_text 指参数自身的低值与高值。因此造价、充电成本等成本型参数在“低值”时反而带来正向收益 Δ（正值），这是正确且符合工程直觉的。"
        )

        st.subheader("二维参数矩阵（双因素联动）")
        choices = GRID_FIELD_CHOICES_PV if is_pv else GRID_FIELD_CHOICES_BESS
        keys_list = list(choices.keys())
        g1, g2, g3 = st.columns([2, 2, 2])
        default_col = keys_list[2] if "unit_capex" in keys_list[2] else keys_list[0]
        if st.session_state.get("w_2d_row") not in keys_list:
            st.session_state["w_2d_row"] = keys_list[0]
        if st.session_state.get("w_2d_col") not in keys_list:
            st.session_state["w_2d_col"] = default_col
        with g1:
            row_f = st.selectbox(
                "行参数", options=keys_list, format_func=lambda k: choices[k], key="w_2d_row"
            )
        with g2:
            col_f = st.selectbox(
                "列参数", options=keys_list, format_func=lambda k: choices[k], key="w_2d_col"
            )
        with g3:
            hm_target = st.selectbox(
                "矩阵指标",
                options=list(TornadoTargets.keys()),
                format_func=lambda k: (
                    TornadoTargets[k] if k != "levelized_cost_yuan_per_kwh" else m["levelized_cost_label"]
                ),
                key="w_hm_target",
            )

        if row_f == col_f:
            st.warning("二维矩阵的行参数与列参数不能相同，请重新选择其中一个参数。")
        else:
            rv = tuple(float(v) for v in build_default_grid_axes(cfg, row_f))
            cv = tuple(float(v) for v in build_default_grid_axes(cfg, col_f))
            hm_df = _cached_2d(cfg, row_f, col_f, hm_target, rv, cv)
            vals = hm_df.to_numpy(dtype=float)

            def _axis_txt(field: str, v: float) -> str:
                unit = choices[field].split("（")[-1].rstrip("）")
                if unit == "%":
                    return f"{v * 100:.2f}%"
                return f"{v:.3g}"

            x_txt = [_axis_txt(col_f, v) for v in cv]
            y_txt = [_axis_txt(row_f, v) for v in rv]
            is_lc = hm_target == "levelized_cost_yuan_per_kwh"
            fig_h = go.Figure(
                data=go.Heatmap(
                    z=vals,
                    x=x_txt,
                    y=y_txt,
                    colorscale="Blues_r" if is_lc else "RdYlGn",
                    zmid=None if is_lc else 0.0,
                    text=[[f"{val:,.4f}" if is_lc else f"{val:,.1f}" for val in row] for row in vals],
                    texttemplate="%{text}",
                    textfont=dict(size=11),
                    hovertemplate="行参数: %{y}<br>列参数: %{x}<br>数值: %{z:,.4f}<extra></extra>",
                    colorbar=dict(title=m["levelized_cost_label"] if is_lc else "万元"),
                )
            )
            h_title = f"{TornadoTargets[hm_target] if not is_lc else m['levelized_cost_label']} 二维矩阵"
            fig_h.update_layout(
                template="plotly_white",
                height=480,
                title=dict(text=h_title, x=0.02, font=dict(size=15)),
                xaxis=dict(title=choices[col_f], side="bottom"),
                yaxis=dict(title=choices[row_f]),
                margin=dict(l=60, r=30, t=70, b=60),
            )
            st.plotly_chart(fig_h, width="stretch")

            disp_hm = pd.DataFrame(vals, index=y_txt, columns=x_txt)
            disp_hm.insert(0, "行参数值 \\ 列参数值", y_txt)
            st.dataframe(disp_hm.round(4 if is_lc else 2), width="stretch", hide_index=True)

        _render_break_even_section(cfg)

    # ---------------- Tab 4: Monte Carlo & exports ----------------
    with tab4:
        s = mc_res.summary
        st.subheader(f"蒙特卡洛模拟结果（{s['dist_type']}，N={s['n_samples']:,}，seed={s['seed']}）")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MC NPV 均值", f"{s['npv_mean_wan']:,.2f} 万元")
        m2.metric("MC NPV P10", f"{s['npv_p10_wan']:,.2f} 万元")
        m3.metric("MC NPV P50", f"{s['npv_p50_wan']:,.2f} 万元")
        m4.metric("MC NPV P90", f"{s['npv_p90_wan']:,.2f} 万元")
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("亏损概率 P(NPV<0)", f"{s['prob_npv_negative_pct']:.2f}%")
        n2.metric("解析期望 E[NPV]", f"{s['expected_npv_closed_form_wan']:,.2f} 万元")
        n3.metric("5σ 收敛一致性", "通过" if s["is_five_sigma_consistent"] else "超出 5σ")
        n4.metric("有效 IRR 样本占比", f"{s['irr_valid_pct']:.2f}%")

        neg_cnt = int((mc_res.samples["npv_wan"] < 0).sum())
        st.caption(
            f"负 NPV 实际样本频数 = {neg_cnt} / {s['n_samples']}（百分比经四舍五入显示；样本中未观测到亏损不代表真实世界风险严格为零）。解析期望是三个乘数在**相互独立**假设下的闭式期望，不含样本抽样误差。"
        )

        mc1, mc2 = st.columns(2)
        npv_arr = mc_res.samples["npv_wan"].to_numpy(dtype=float)
        with mc1:
            neg_vals = npv_arr[npv_arr < 0]
            pos_vals = npv_arr[npv_arr >= 0]
            all_min, all_max = float(npv_arr.min()), float(npv_arr.max())
            pad = max((all_max - all_min) * 0.02, 1.0)
            bins = np.linspace(all_min - pad, all_max + pad, 45)
            fig_mc = go.Figure()
            fig_mc.add_histogram(
                x=pos_vals,
                xbins=dict(start=float(bins[0]), end=float(bins[-1]), size=float(bins[1] - bins[0])),
                name="NPV ≥ 0 样本",
                marker_color=C_BLUE,
                opacity=0.85,
            )
            fig_mc.add_histogram(
                x=neg_vals,
                xbins=dict(start=float(bins[0]), end=float(bins[-1]), size=float(bins[1] - bins[0])),
                name="NPV < 0（亏损）样本",
                marker_color=C_RED,
                opacity=0.9,
            )
            fig_mc.add_vline(
                x=s["npv_p50_wan"],
                line_dash="solid",
                line_color=C_GREEN,
                annotation_text=f"P50={s['npv_p50_wan']:,.0f}",
            )
            fig_mc.add_vline(
                x=s["npv_p10_wan"],
                line_dash="dash",
                line_color=C_PURPLE,
                annotation_text=f"P10={s['npv_p10_wan']:,.0f}",
            )
            fig_mc.add_vline(
                x=s["npv_p90_wan"],
                line_dash="dash",
                line_color=C_TEAL,
                annotation_text=f"P90={s['npv_p90_wan']:,.0f}",
            )
            fig_mc.update_xaxes(title_text="全投资 NPV（万元）")
            fig_mc.update_yaxes(title_text="样本频数（次）")
            _style_plot(
                fig_mc,
                f"全投资 NPV 概率分布直方图（均值 {s['npv_mean_wan']:,.0f} 万 / 亏损概率 {s['prob_npv_negative_pct']:.2f}%）",
                height=420,
            )
            fig_mc.update_layout(barmode="stack", hovermode="x")
            st.plotly_chart(fig_mc, width="stretch")
        with mc2:
            xs = np.sort(npv_arr)
            ys = np.arange(1, len(xs) + 1, dtype=float) / len(xs) * 100.0
            fig_cdf = go.Figure()
            fig_cdf.add_scatter(
                x=xs, y=ys, mode="lines", name="经验累计分布 CDF", line=dict(color=C_NAVY, width=2.5)
            )
            for q_name, qv, col in (
                ("P10", s["npv_p10_wan"], C_PURPLE),
                ("P50", s["npv_p50_wan"], C_GREEN),
                ("P90", s["npv_p90_wan"], C_TEAL),
            ):
                fig_cdf.add_vline(x=qv, line_dash="dot", line_color=col)
                fig_cdf.add_hline(
                    y={"P10": 10, "P50": 50, "P90": 90}[q_name], line_dash="dot", line_color=col
                )
            fig_cdf.update_xaxes(title_text="全投资 NPV（万元）")
            fig_cdf.update_yaxes(title_text="累计概率（%）", range=[0, 102])
            _style_plot(
                fig_cdf,
                f"经验累计分布函数（CDF）：P10 {s['npv_p10_wan']:,.0f} / P50 {s['npv_p50_wan']:,.0f} / P90 {s['npv_p90_wan']:,.0f} 万元",
                height=420,
            )
            st.plotly_chart(fig_cdf, width="stretch")

        mc_tbl = pd.DataFrame(build_mc_summary_rows(mc_res))
        mc_tbl["数值"] = mc_tbl["数值"].map(lambda v: str(v))
        st.dataframe(mc_tbl, width="stretch", hide_index=True, height=360)
        st.info("蒙特卡洛对账：\n\n" + recon["mc_line"] + "\n\n" + recon["irr_line"])
        st.caption(
            "为什么解析期望与基准 NPV 不同：默认三角分布造价参数为 (0.90, 1.00, 1.12)，均值 (0.90+1.00+1.12)/3 = 1.006667 > 1.00（右偏），因此期望造价略高于基准造价，E[NPV] 低于确定性基准 NPV。这是期望值的真实数学性质，不是程序偏差。"
        )

        st.subheader("导出全部结果（CSV / Excel / 离线 HTML 报告 / JSON）")
        st.text_input(
            "报告标题自定义备注（可选，纯文本自动转义防 XSS）",
            value="",
            key="w_report_title",
            placeholder="例如：50MW 光伏项目投前评估练习（示例参数）",
        )
        csv_bytes, excel_bytes, html_bytes, json_bytes = _cached_exports(
            cfg, mc_cfg, target_metric, swing_pct / 100.0, st.session_state.get("w_report_title", "")
        )
        b1, b2, b3, b4 = st.columns(4)
        b1.download_button(
            "下载逐年现金流 CSV",
            data=csv_bytes,
            file_name="renewable_cashflows.csv",
            mime="text/csv",
            width="stretch",
        )
        b2.download_button(
            "下载完整分析 Excel",
            data=excel_bytes,
            file_name="renewable_investment_eval.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
        b3.download_button(
            "下载离线图文 HTML 报告",
            data=html_bytes,
            file_name="renewable_investment_report.html",
            mime="text/html",
            width="stretch",
        )
        b4.download_button(
            "下载参数与核心指标 JSON",
            data=json_bytes,
            file_name="renewable_metrics.json",
            mime="application/json",
            width="stretch",
        )
        st.caption(
            "Excel 含 6 个工作表（核心指标、逐年现金流与融资计划、敏感性分析、蒙特卡洛统计、样本明细、参数与口径说明）；CSV 为 UTF-8 BOM 编码可直接用 Excel 打开中文不乱码；HTML 内嵌 4 张基准图，离线单文件可直接双击打开。"
        )

    # ---------------- Tab 5: tax_copula deep models (tax / copula / real option) ----------------
    with tab5:
        _render_tax_copula_tab(cfg)


if __name__ == "__main__":
    main()
else:
    # Streamlit executes scripts with __name__ == "__main__" in AppTest; when imported as a module for tests
    # we do not auto-run main() so unit tests can import helpers safely.
    pass
