"""Unified Chinese matplotlib static figures (4 benchmark PNGs) with clean non-overlapping layout."""

from __future__ import annotations

import matplotlib
import numpy as np

from .config import (
    C_AMBER,
    C_BLUE,
    C_GRAY,
    C_GREEN,
    C_NAVY,
    C_ORANGE,
    C_PURPLE,
    C_RED,
    C_TEAL,
)
from .metrics import EvalResult
from .montecarlo import MonteCarloResult

PNG_METADATA = {"Software": "renewable-investment-eval"}


def setup_cjk_font() -> str:
    """Configure Agg backend and available CJK font, returning selected font family name."""
    matplotlib.use("Agg", force=True)
    from matplotlib import font_manager
    from matplotlib import pyplot as plt  # noqa: F401

    preferred = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "PingFang SC",
        "WenQuanYi Micro Hei",
        "Source Han Sans SC",
        "Source Han Sans CN",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((name for name in preferred if name in installed), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["grid.color"] = "#E2E8F0"
    plt.rcParams["grid.linewidth"] = 0.7
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"
    return chosen


def _style_ax(ax, grid_axis: str = "y") -> None:
    ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _annotate_bars(ax, bars, decimals: int = 1, fontsize: float = 8.0) -> None:
    """Place numeric labels above positive bars and below negative bars without overlap."""
    fmt = f"{{:.{decimals}f}}"
    for b in bars:
        h = b.get_height()
        x = b.get_x() + b.get_width() / 2.0
        if h >= 0:
            ax.annotate(
                fmt.format(h),
                (x, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=fontsize,
                color="#0F172A",
            )
        else:
            ax.annotate(
                fmt.format(h),
                (x, h),
                xytext=(0, -3),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=fontsize,
                color=C_RED,
            )


def fig_cashflow_overview(res: EvalResult) -> matplotlib.figure.Figure:
    """Figure 1: typical-year revenue vs operating net cash flow + cumulative payback curves."""
    from matplotlib import pyplot as plt

    setup_cjk_font()
    cfg = res.cfg
    m = res.metrics
    ann = res.annual
    n = cfg.life_years

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.3), gridspec_kw={"width_ratios": [1.0, 1.28]})
    cand = [1, max(2, n // 5), max(3, n // 2), n]
    yrs = sorted(set(cand))
    sub = ann[ann["year"].isin(yrs)].sort_values("year")
    x = list(range(len(sub)))
    w = 0.34
    rev_wan = sub["revenue_yuan"].to_numpy() / 1e4
    cfads_wan = sub["cfads_yuan"].to_numpy() / 1e4

    b1 = ax1.bar(
        [i - w / 2 for i in x],
        rev_wan,
        width=w,
        color=C_BLUE,
        label=("营业收入（售电）" if cfg.asset_type == "光伏" else "营业收入（放电收益）"),
        zorder=3,
    )
    b2 = ax1.bar(
        [i + w / 2 for i in x], cfads_wan, width=w, color=C_TEAL, label="净经营现金流（CFADS）", zorder=3
    )
    _style_ax(ax1)
    _annotate_bars(ax1, b1, decimals=1, fontsize=8.2)
    _annotate_bars(ax1, b2, decimals=1, fontsize=8.2)
    ax1.axhline(0.0, color="#475569", lw=0.9)
    all_vals = list(rev_wan) + list(cfads_wan) + [0.0]
    vmin, vmax = min(all_vals), max(all_vals)
    span = max(vmax - vmin, 1.0)
    ax1.set_ylim(vmin - 0.24 * span, vmax + 0.28 * span)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"第{y}年" for y in sub["year"].tolist()], fontsize=9.5)
    ax1.set_ylabel("金额（万元）")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8.8)
    ax1.set_title(
        f"{cfg.asset_type}典型年份收入与净经营现金流\n柱顶标签四舍五入至 0.1 万元",
        fontsize=11.5,
        fontweight="bold",
        pad=44,
    )

    t = ann["year"].to_numpy()
    p_cum = ann["project_cum_cf_yuan"].to_numpy() / 1e4
    e_cum = ann["equity_cum_cf_yuan"].to_numpy() / 1e4
    ax2.plot(t, p_cum, color=C_NAVY, lw=2.3, label="全投资累计未折现现金流")
    ax2.plot(t, e_cum, color=C_ORANGE, lw=2.1, label="资本金累计未折现现金流")
    ax2.axhline(0.0, color=C_RED, lw=1.1, ls="--", label="盈亏平衡线（0）")
    _style_ax(ax2)
    cmin, cmax = min(p_cum.min(), e_cum.min(), 0.0), max(p_cum.max(), e_cum.max(), 1.0)
    cspan = max(cmax - cmin, 1.0)
    ax2.set_ylim(cmin - 0.14 * cspan, cmax + 0.16 * cspan)
    ax2.set_xlim(-0.6, n + 0.6)
    ax2.set_xlabel("年份 t（年，0 为建设投资时点）")
    ax2.set_ylabel("累计现金流（万元）")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8.5)

    pb = m["project_static_payback_years"]
    pb_txt = f"{pb:.2f} 年" if pb is not None else "未收回"
    ax2.set_title(
        f"累计现金流与回收进程（全投资静态回收期：{pb_txt}）\n期末累计：全投资 {p_cum[-1]:,.2f} 万元，资本金 {e_cum[-1]:,.2f} 万元",
        fontsize=11.5,
        fontweight="bold",
        pad=44,
    )

    fig.tight_layout(w_pad=2.4)
    return fig


def fig_financing_dscr(res: EvalResult) -> matplotlib.figure.Figure:
    """Figure 2: debt service schedule & ending loan balance + yearly DSCR bars."""
    from matplotlib import pyplot as plt

    setup_cjk_font()
    cfg = res.cfg
    m = res.metrics
    ann = res.annual

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.12, 1.0]})
    op = ann[ann["year"] >= 1]
    yrs = op["year"].to_numpy()
    prin_wan = op["principal_yuan"].to_numpy() / 1e4
    int_wan = op["interest_yuan"].to_numpy() / 1e4
    bal_wan = op["ending_balance_yuan"].to_numpy() / 1e4

    w = 0.68
    ax1.bar(yrs, prin_wan, width=w, color=C_BLUE, label="偿还本金", zorder=3)
    ax1.bar(yrs, int_wan, bottom=prin_wan, width=w, color=C_AMBER, label="支付利息", zorder=3)
    _style_ax(ax1)
    max_ds = float(np.max(prin_wan + int_wan))
    ax1.set_ylim(0.0, max(max_ds * 1.22, 1.0))
    ax1.set_xlim(0.2, float(cfg.life_years) + 0.8)
    ax1.set_xlabel("年份 t（年，1 为运营首年）")
    ax1.set_ylabel("年度还本付息（万元）")

    ax1b = ax1.twinx()
    ax1b.plot(
        yrs, bal_wan, color=C_NAVY, lw=2.0, ls="--", marker="o", markersize=2.8, label="期末贷款余额（右轴）"
    )
    ax1b.set_ylim(0.0, max(bal_wan.max() * 1.20, 1.0))
    ax1b.set_ylabel("期末贷款余额（万元）", color=C_NAVY)
    ax1b.tick_params(axis="y", colors=C_NAVY)
    ax1b.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(
        h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8.4
    )
    ax1.set_title(
        f"还本付息计划与贷款余额（{cfg.repay_method}）\n累计利息 {m['total_interest_wan']:,.2f} 万元，贷款本金 {m['loan_principal_wan']:,.2f} 万元",
        fontsize=11.2,
        fontweight="bold",
        pad=44,
    )

    # Right panel: DSCR
    repay_df = ann[(ann["year"] >= 1) & (ann["debt_service_yuan"] > 1e-6)]
    if m["min_dscr"] is None or repay_df.empty:
        _style_ax(ax2)
        ax2.text(
            0.5,
            0.52,
            "当前贷款比例为 0%（全资本金投入）\n无债务还本付息，偿债备付率 DSCR 不适用",
            transform=ax2.transAxes,
            ha="center",
            va="center",
            fontsize=12,
            color=C_GRAY,
        )
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_title("偿债备付率 DSCR（全资本金模式）", fontsize=11.5, fontweight="bold", pad=20)
    else:
        ry = repay_df["year"].to_numpy()
        rv = repay_df["dscr"].to_numpy()
        colors = [C_GREEN if v >= 1.2 else (C_AMBER if v >= 1.0 else C_RED) for v in rv]
        bars = ax2.bar(ry, rv, width=0.64, color=colors, zorder=3)
        ax2.axhline(1.0, color=C_RED, ls="--", lw=1.2, label="DSCR = 1.0（偿债临界线）", zorder=4)
        ax2.axhline(1.2, color=C_ORANGE, ls=":", lw=1.4, label="1.2（行业经验参考线）", zorder=4)
        _style_ax(ax2)

        label_step = 1 if len(ry) <= 15 else 2
        for idx, (b, v) in enumerate(zip(bars, rv, strict=True)):
            if idx % label_step == 0:
                ax2.annotate(
                    f"{v:.2f}",
                    (b.get_x() + b.get_width() / 2.0, v),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.8 if len(ry) > 12 else 8.4,
                    color="#0F172A",
                )
        rmin, rmax = float(min(rv.min(), 1.0)), float(max(rv.max(), 1.25))
        rsp = max(rmax - rmin, 0.2)
        ax2.set_ylim(max(0.0, rmin - 0.18 * rsp), rmax + 0.30 * rsp)
        tick_step = max(1, int(len(ry)) // 10)
        ax2.set_xticks(ry[::tick_step])
        ax2.set_xticklabels([f"第{y}年" for y in ry[::tick_step]], fontsize=8.5)
        ax2.set_xlabel("贷款还本年度")
        ax2.set_ylabel("偿债备付率 DSCR（倍）")
        ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8.5)
        ax2.set_title(
            f"逐年偿债备付率 DSCR = CFADS ÷ 当期还本付息\n最小 DSCR {m['min_dscr']:.2f}，平均 {m['avg_dscr']:.2f}（绿≥1.2，橙 1.0–1.2，红<1.0）",
            fontsize=10.8,
            fontweight="bold",
            pad=44,
        )

    fig.tight_layout(w_pad=2.2)
    return fig


def fig_sensitivity_tornado(tornado_df, target_base: float | None = None) -> matplotlib.figure.Figure:
    """Figure 3: 6-factor tornado bar chart with explicit parameter bounds and delta labels."""
    from matplotlib import patches
    from matplotlib import pyplot as plt

    from .sensitivity import sort_tornado_for_display

    setup_cjk_font()
    df = sort_tornado_for_display(tornado_df)
    t_label = str(df.attrs.get("target_label", "全投资 NPV"))
    t_unit = str(df.attrs.get("target_unit", "万元"))
    swing = float(df.attrs.get("swing", 0.20))
    base_val = float(df["base_target"].iloc[0]) if target_base is None else float(target_base)
    is_cost_metric = t_unit == "元/kWh"
    val_decimals = 4 if is_cost_metric else 2

    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    n_rows = len(df)
    # Group centers spaced 1.25 apart; within-group bar centers 0.40 apart with bar height 0.36
    # -> tight pair (gap 0.04) inside a factor, generous whitespace (0.85) between factors (Gestalt proximity).
    y_centers = [(n_rows - 1 - i) * 1.25 for i in range(n_rows)]
    bar_h = 0.36
    intra_off = 0.20

    for i, (_, row) in enumerate(df.iterrows()):
        yc = y_centers[i]
        # Upper bar in each pair = high parameter value; lower bar = low parameter value
        for val, yc_pos in ((row["high_delta"], yc + intra_off), (row["low_delta"], yc - intra_off)):
            color = C_BLUE if val >= 0 else C_ORANGE
            ax.barh(
                yc_pos,
                val,
                height=bar_h,
                left=0.0,
                color=color,
                alpha=0.90 if val >= 0 else 0.86,
                edgecolor="white",
                lw=0.4,
                zorder=3,
            )
            txt = f"{val:+,.{val_decimals}f}"
            if val >= 0:
                ax.annotate(
                    txt,
                    (val, yc_pos),
                    xytext=(5, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=8.8,
                    color="#0F172A",
                    fontweight="bold",
                )
            else:
                ax.annotate(
                    txt,
                    (val, yc_pos),
                    xytext=(-5, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=8.8,
                    color="#0F172A",
                    fontweight="bold",
                )

    ax.axvline(0.0, color="#0F172A", lw=1.1, zorder=4)
    _style_ax(ax, grid_axis="x")
    y_labels = [
        f"{r['label']}\n低 {r['low_range_text']}  |  高 {r['high_range_text']}" for _, r in df.iterrows()
    ]
    ax.set_yticks(y_centers)
    ax.set_yticklabels(y_labels, fontsize=9.3)

    max_abs = max(float(df["low_delta"].abs().max()), float(df["high_delta"].abs().max()), 1e-6)
    ax.set_xlim(-max_abs * 1.36, max_abs * 1.36)
    ax.set_ylim(-0.75, max(y_centers) + 0.75)
    ax.set_xlabel(f"{t_label} 相对基准值的变化量 Δ（{t_unit}）", fontsize=10.5)

    legend_items = [
        patches.Patch(color=C_BLUE, alpha=0.88, label=f"{t_label} 增加（Δ > 0）"),
        patches.Patch(color=C_ORANGE, alpha=0.84, label=f"{t_label} 减少（Δ < 0）"),
    ]
    ax.legend(
        handles=legend_items,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    step_pp = swing * 5.0
    ax.set_title(
        f"{t_label} 单因素敏感性龙卷风（基准值 = {base_val:,.{2 if not is_cost_metric else 4}f} {t_unit}）\n"
        f"非折现率参数扰动 ±{swing * 100:.0f}% / 折现率扰动 ±{step_pp:.2f} 个百分点（自上而下影响由大到小；组内上条=高值、下条=低值）",
        fontsize=11.5,
        fontweight="bold",
        pad=42,
    )
    fig.tight_layout()
    return fig


def fig_monte_carlo(mc_res: MonteCarloResult) -> matplotlib.figure.Figure:
    """Figure 4: Monte Carlo NPV histogram (split at 0) and empirical CDF with P10/P50/P90."""
    import numpy as np
    from matplotlib import lines, patches
    from matplotlib import pyplot as plt

    setup_cjk_font()
    s = mc_res.summary
    npv_arr = mc_res.samples["npv_wan"].to_numpy(dtype=float)
    p10, p50, p90 = s["npv_p10_wan"], s["npv_p50_wan"], s["npv_p90_wan"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.7), gridspec_kw={"width_ratios": [1.15, 1.0]})

    counts, edges = np.histogram(npv_arr, bins=45)
    centers = 0.5 * (edges[:-1] + edges[1:])
    colors = [C_RED if c < 0.0 else C_BLUE for c in centers]
    ax1.bar(centers, counts, width=np.diff(edges) * 0.96, color=colors, alpha=0.80, zorder=3)
    ax1.axvline(0.0, color="#0F172A", lw=1.5, zorder=5)
    ax1.axvline(p10, color=C_PURPLE, ls="--", lw=1.8, zorder=4)
    ax1.axvline(p50, color=C_GREEN, ls="-", lw=1.8, zorder=4)
    ax1.axvline(p90, color=C_TEAL, ls="--", lw=1.8, zorder=4)
    _style_ax(ax1)
    ax1.set_ylim(0.0, max(float(counts.max()), 1.0) * 1.18)
    ax1.set_xlabel("全投资 NPV（万元）")
    ax1.set_ylabel("样本频数（次）")

    handles = [
        patches.Patch(color=C_RED, alpha=0.80, label=f"NPV<0（亏损概率 {s['prob_npv_negative_pct']:.2f}%）"),
        lines.Line2D([0], [0], color=C_PURPLE, ls="--", lw=1.8, label=f"P10 = {p10:,.2f} 万元"),
        lines.Line2D([0], [0], color=C_GREEN, lw=1.8, label=f"P50 = {p50:,.2f} 万元"),
        lines.Line2D([0], [0], color=C_TEAL, ls="--", lw=1.8, label=f"P90 = {p90:,.2f} 万元"),
    ]
    ax1.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8.5
    )
    ax1.set_title(
        f"全投资 NPV 概率分布直方图（N = {s['n_samples']}，种子 = {s['seed']}，{s['dist_type']}）\n"
        f"均值 {s['npv_mean_wan']:,.2f} 万元 / 标准差 {s['npv_std_wan']:,.2f} 万元",
        fontsize=11.2,
        fontweight="bold",
        pad=62,
    )

    sorted_npv = np.sort(npv_arr)
    cdf_pct = np.arange(1, len(sorted_npv) + 1, dtype=float) / len(sorted_npv) * 100.0
    ax2.plot(sorted_npv, cdf_pct, color=C_NAVY, lw=2.2, label="经验累计概率曲线", zorder=4)
    # Draw quantile crosshairs after setting xlim so full span is clean
    xmin, xmax = float(sorted_npv.min()), float(sorted_npv.max())
    pad_x = max((xmax - xmin) * 0.06, 1.0)
    ax2.set_xlim(xmin - pad_x, xmax + pad_x)
    ax2.set_ylim(0.0, 104.0)
    for q_val, q_y, col in ((p10, 10.0, C_PURPLE), (p50, 50.0, C_GREEN), (p90, 90.0, C_TEAL)):
        ax2.plot([xmin - pad_x, q_val], [q_y, q_y], color=col, ls=":", lw=1.2, zorder=2)
        ax2.plot([q_val, q_val], [0.0, q_y], color=col, ls=":", lw=1.2, zorder=2)
    ax2.axvline(0.0, color="#0F172A", lw=1.2, ls="--", zorder=3)
    _style_ax(ax2)
    ax2.set_xlabel("全投资 NPV（万元）")
    ax2.set_ylabel("累计概率（%）")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False, fontsize=8.8)
    ax2.set_title(
        f"经验累计分布函数（CDF）\nP10 {p10:,.2f} / P50 {p50:,.2f} / P90 {p90:,.2f}（万元）",
        fontsize=11.2,
        fontweight="bold",
        pad=42,
    )

    fig.tight_layout(w_pad=2.2)
    return fig


def render_all_figures(eval_res: EvalResult, tornado_df, mc_res: MonteCarloResult) -> dict:
    """Render all 4 benchmark figures in canonical order; caller is responsible for plt.close(fig)."""
    return {
        "01_cashflow_overview.png": fig_cashflow_overview(eval_res),
        "02_financing_dscr.png": fig_financing_dscr(eval_res),
        "03_sensitivity_tornado.png": fig_sensitivity_tornado(tornado_df),
        "04_monte_carlo_distribution.png": fig_monte_carlo(mc_res),
    }
