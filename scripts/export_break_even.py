"""导出 P5 盈亏平衡临界值与 Tornado 强化实测结果、中文 PNG 并幂等更新 README 本节。

不修改 Round-1 `docs/benchmark_results.json`、Round-2 `docs/round2_results.json` 与原 01–06 图。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DOCS_DIR = ROOT / "docs"
IMG_DIR = DOCS_DIR / "images"
JSON_PATH = DOCS_DIR / "break_even_results.json"
README_PATH = ROOT / "README.md"

PNG1 = "07_break_even_curve_and_safety_margin.png"
PNG2 = "08_break_even_heatmap_and_tornado.png"
START_MARK = "<!-- BREAK_EVEN_SECTION_START -->"
END_MARK = "<!-- BREAK_EVEN_SECTION_END -->"


def _clean(obj: Any) -> Any:
    """递归清理 numpy 类型并把 NaN/Inf 转为 None 以满足严格 JSON。"""
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.ndarray):
        return [_clean(v) for v in obj.tolist()]
    return obj


def _df_records(df) -> list[dict[str, Any]]:
    """DataFrame 转 records 并清理 NaN。"""
    out = []
    for row in df.to_dict(orient="records"):
        out.append(_clean(row))
    return out


def compute_results() -> dict[str, Any]:
    """实跑 PV 基准、BESS 基准、压力情景三组临界值表与光伏电价解析折现桥对账。"""
    from renew_eval.config import PRESET_BESS_BASE, PRESET_PV_BASE, make_preset
    from renew_eval.metrics import evaluate
    from renew_eval.sensitivity import (
        analytic_linear_price_break_even_reference,
        compute_2d_heatmap,
        compute_break_even_curve,
        compute_break_even_table,
        compute_tornado,
        solve_break_even_parameter,
    )

    pv_cfg = make_preset(PRESET_PV_BASE)
    bess_cfg = make_preset(PRESET_BESS_BASE)
    pv_table = compute_break_even_table(pv_cfg, "project_npv_wan")
    bess_table = compute_break_even_table(bess_cfg, "project_npv_wan")
    ref = analytic_linear_price_break_even_reference(pv_cfg)

    # PV 临界电价曲线 与 利用小时临界值曲线（围绕临界根与基线窗口）
    curve_tariff = compute_break_even_curve(
        pv_cfg,
        "tariff_yuan_per_kwh",
        break_even_value=float(ref["p_star_closed_form"]),
        n_points=31,
    )
    curve_hours = compute_break_even_curve(
        pv_cfg, "full_load_hours", break_even_value=948.921348, n_points=31
    )
    # 更新精确 hours root 并重算（保持严格同源）
    hours_root = next(r for r in _df_records(pv_table) if r["field"] == "full_load_hours")
    if hours_root["break_even_value"] is not None:
        curve_hours = compute_break_even_curve(
            pv_cfg, "full_load_hours", break_even_value=float(hours_root["break_even_value"]), n_points=31
        )

    # Tornado（复用原模块排序引擎）与 二维临界热力图（电价 × 造价，NPV=0 等高线）
    tor = compute_tornado(pv_cfg, target_metric="project_npv_wan", swing=0.20)
    heat_tariff = [0.20, 0.23, 0.26, 0.29, 0.32, 0.35, 0.38]
    heat_capex = [2.4, 2.7, 3.0, 3.2, 3.5, 3.8, 4.2]
    hm = compute_2d_heatmap(
        pv_cfg,
        row_field="unit_capex_yuan_per_w",
        col_field="tariff_yuan_per_kwh",
        row_values=heat_capex,
        col_values=heat_tariff,
        target_metric="project_npv_wan",
    )

    # 极端无解边界实跑：造价搜索区间压缩到 8–12 元/W（远超盈亏平衡造价 4.38）应返回 found=False 而非硬凑根
    no_root_demo = solve_break_even_parameter(pv_cfg, "unit_capex_yuan_per_w", search_lo=8.0, search_hi=12.0)
    # 资本金 NPV 目标求根实跑
    equity_be = solve_break_even_parameter(pv_cfg, "tariff_yuan_per_kwh", target_metric="equity_npv_wan")

    doc = {
        "round": 3,
        "feature": "break_even_and_safety_margin",
        "data_badge": "示例测算参数（演示参数，非特定项目可研或银行报价）",
        "pv": {
            "config_snapshot": {
                k: (float(v) if isinstance(v, (int, float)) else str(v))
                for k, v in asdict(pv_cfg).items()
                if k
                in (
                    "capacity_mw",
                    "full_load_hours",
                    "tariff_yuan_per_kwh",
                    "unit_capex_yuan_per_w",
                    "om_yuan_per_kw_year",
                    "discount_rate",
                    "debt_ratio",
                    "life_years",
                )
            },
            "base_metrics": {
                k: float(evaluate(pv_cfg).metrics[k])
                for k in ("project_npv_wan", "equity_npv_wan", "levelized_cost_yuan_per_kwh")
            },
            "table": _df_records(pv_table),
            "analytic_price_reference": _clean(ref),
            "curve_tariff": _df_records(curve_tariff),
            "curve_hours": _df_records(curve_hours),
            "tornado": _df_records(tor),
            "heatmap_capex_rows": [float(v) for v in hm.index.tolist()],
            "heatmap_tariff_cols": [float(v) for v in hm.columns.tolist()],
            "heatmap_npv_values": [[float(x) for x in row] for row in hm.to_numpy()],
            "no_root_boundary_demo": _clean(no_root_demo),
            "equity_tariff_break_even": _clean(equity_be),
        },
        "bess": {
            "base_metrics": {
                k: float(evaluate(bess_cfg).metrics[k])
                for k in ("project_npv_wan", "equity_npv_wan", "levelized_cost_yuan_per_kwh")
            },
            "table": _df_records(bess_table),
        },
    }
    doc["check_strings"] = _build_check_strings(doc)
    doc["section_md"] = render_section_md(doc)
    return _clean(doc)


def _build_check_strings(doc: dict[str, Any]) -> list[str]:
    pv = doc["pv"]
    ref = pv["analytic_price_reference"]
    tmap = {r["field"]: r for r in pv["table"]}
    bmap = {r["field"]: r for r in doc["bess"]["table"]}
    t_price = tmap["tariff_yuan_per_kwh"]
    t_hrs = tmap["full_load_hours"]
    t_cap = tmap["unit_capex_yuan_per_w"]
    b_dis = bmap["discharge_price_yuan_per_kwh"]
    eq = pv["equity_tariff_break_even"]
    return [
        f"光伏标准基准全投资 NPV=0 临界上网电价 {t_price['break_even_value']:.6f} 元/kWh（基线 {t_price['base_value']:.2f}，电价安全边际 {t_price['safety_margin_rel_pct']:.2f}%，恰等于 LCOE {pv['base_metrics']['levelized_cost_yuan_per_kwh']:.6f} 元/kWh）",
        f"光伏首年利用小时临界值 {t_hrs['break_even_value']:.2f} h（基线 {t_hrs['base_value']:.0f} h，安全边际 {t_hrs['safety_margin_rel_pct']:.2f}%）、临界造价 {t_cap['break_even_value']:.4f} 元/W（基线 {t_cap['base_value']:.2f}，造价可承受上浮 {t_cap['safety_margin_rel_pct']:.2f}%）",
        f"电价折现桥手算斜率 {ref['k_manual_wan_per_yuan_kwh']:.4f} 万元/(元/kWh) 与两点割线斜率相对偏差 {ref['slope_rel_diff']:.2e}，闭式临界电价 {ref['p_star_closed_form']:.6f} 元/kWh 代入重算 NPV 残差 {ref['npv_at_p_star_closed_form_wan']:.2e} 万元",
        f"光伏资本金 NPV=0 临界上网电价 {eq['value']:.6f} 元/kWh（高于全投资临界电价，体现债务杠杆对财务保本的要求）",
        f"储能基准临界放电电价 {b_dis['break_even_value']:.4f} 元/kWh（基线 {b_dis['base_value']:.2f}，安全边际 {b_dis['safety_margin_rel_pct']:.2f}%）",
        f"无根区间诚实返回：造价搜索 [{pv['no_root_boundary_demo']['search_lo']:.1f}, {pv['no_root_boundary_demo']['search_hi']:.1f}] 元/W 内 found={pv['no_root_boundary_demo']['found']}",
        f"docs/images/{PNG1}",
        f"docs/images/{PNG2}",
    ]


def render_pngs(doc: dict[str, Any]) -> None:
    """渲染两张中文高清 PNG（临界曲线交点 + 安全边际条形 + NPV=0 二维等高线 + Tornado 对照）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager

    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "SimHei",
    ]
    avail = {f.name for f in font_manager.fontManager.ttflist}
    font_name = next((n for n in candidates if n in avail), "DejaVu Sans")
    rc = {
        "font.sans-serif": [font_name, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    pv = doc["pv"]

    with plt.rc_context(rc):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5), gridspec_kw={"width_ratios": [1.05, 1.1]})
        ct = pv["curve_tariff"]
        xs = [r["param_value"] for r in ct]
        ys = [r["target_value"] for r in ct]
        ax1.plot(xs, ys, color="#1d4ed8", lw=2.5, label="全投资 NPV(上网电价 P)")
        ax1.axhline(0.0, color="#dc2626", lw=1.4, ls="--", label="NPV = 0 保本线")
        ref = pv["analytic_price_reference"]
        ax1.scatter(
            [ref["p_star_closed_form"]],
            [0.0],
            color="#dc2626",
            s=70,
            zorder=6,
            label=f"临界电价 P* = {ref['p_star_closed_form']:.4f} 元/kWh",
        )
        ax1.scatter(
            [ref["base_price_yuan_per_kwh"]],
            [ref["base_project_npv_wan"]],
            color="#15803d",
            s=65,
            marker="s",
            zorder=6,
            label=f"当前基准 P0={ref['base_price_yuan_per_kwh']:.2f}（NPV={ref['base_project_npv_wan']:,.0f} 万）",
        )
        ax1.annotate(
            "NPV=0 临界电价恰等于 LCOE",
            xy=(ref["p_star_closed_form"], 0.0),
            xytext=(0.205, 2900.0),
            arrowprops={"arrowstyle": "->", "color": "#dc2626"},
            fontsize=9,
            color="#991b1b",
        )
        ax1.set_xlabel("上网电价 P（元/kWh）")
        ax1.set_ylabel("全投资 NPV（万元）")
        ax1.set_title("(a) 光伏上网电价—NPV 曲线与保本点（Illinois 求根，演示参数）", fontsize=11)
        ax1.legend(loc="upper left", fontsize=8.4, framealpha=0.95)

        tmap = {r["field"]: r for r in pv["table"]}
        order_fields = [
            "om_yuan_per_kw_year",
            "unit_capex_yuan_per_w",
            "full_load_hours",
            "tariff_yuan_per_kwh",
        ]
        labels = [tmap[f]["label"] for f in order_fields]
        margins = [tmap[f]["safety_margin_rel_pct"] for f in order_fields]
        bars = ax2.barh(labels, margins, color=["#64748b", "#0284c7", "#2563eb", "#dc2626"], height=0.56)
        for b, m in zip(bars, margins, strict=True):
            ax2.text(
                b.get_width() + 3.0,
                b.get_y() + b.get_height() / 2,
                f"{m:.2f}%",
                va="center",
                fontsize=10,
                fontweight="bold",
            )
        ax2.set_xlim(0, max(margins) * 1.24)
        ax2.set_xlabel("相对基线可承受不利变动幅度（%）")
        ax2.set_title("(b) 光伏四参数保本安全边际（越小越脆弱）", fontsize=11)
        ax2.grid(True, axis="x", alpha=0.25)
        ax2.grid(False, axis="y")
        fig.suptitle(
            "新能源投资 NPV=0 盈亏平衡临界值与安全边际分析（示例测算参数，非可研承诺）",
            fontsize=12.5,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(IMG_DIR / PNG1, bbox_inches="tight", facecolor="white")
        plt.close(fig)

        with plt.rc_context(rc):
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.7))
            hv = np.array(pv["heatmap_npv_values"], dtype=float)
            xc = np.array(pv["heatmap_tariff_cols"], dtype=float)
            yc = np.array(pv["heatmap_capex_rows"], dtype=float)
            pcm = ax1.pcolormesh(xc, yc, hv, cmap="RdYlGn", shading="auto")
            cs = ax1.contour(xc, yc, hv, levels=[0.0], colors=["#7f1d1d"], linewidths=2.8)
            ax1.clabel(cs, fmt={0.0: "NPV=0 临界线"}, fontsize=10)
            ax1.plot(
                ref["base_price_yuan_per_kwh"], 3.2, "ko", markersize=7, label="当前基准 (P=0.32, CAPEX=3.20)"
            )
            fig.colorbar(pcm, ax=ax1, shrink=0.86, label="全投资 NPV（万元）")
            ax1.set_xlabel("光伏上网电价（元/kWh）")
            ax1.set_ylabel("光伏单位造价（元/W）")
            ax1.set_title("(a) 电价 × 造价二维 NPV 热力图与 NPV=0 临界等高线", fontsize=11)
            ax1.legend(loc="lower left", fontsize=8.5, framealpha=0.95)

            # 右图：光伏 vs 储能 临界值相对基线的变化幅度（偏离基线百分比绝对值）对比
            p_fields = [
                "tariff_yuan_per_kwh",
                "full_load_hours",
                "unit_capex_yuan_per_w",
                "om_yuan_per_kw_year",
            ]
            b_fields = [
                "discharge_price_yuan_per_kwh",
                "cycles_per_day",
                "unit_capex_yuan_per_wh",
                "charge_price_yuan_per_kwh",
            ]
            pmap = {r["field"]: r for r in pv["table"]}
            bmap = {r["field"]: r for r in doc["bess"]["table"]}
            pv_m = [pmap[f]["safety_margin_rel_pct"] for f in p_fields]
            be_m = [bmap[f]["safety_margin_rel_pct"] for f in b_fields]
            xx = np.arange(4)
            w = 0.35
            ax2.bar(xx - w / 2, pv_m, w, color="#1d4ed8", label="光伏（上网电价/小时/造价/运维）")
            ax2.bar(xx + w / 2, be_m, w, color="#0d9488", label="储能（放电价/循环/造价/充电价）")
            for xi, (vp, vb) in enumerate(zip(pv_m, be_m, strict=True)):
                ax2.text(xi - w / 2, vp + 2.5, f"{vp:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
                ax2.text(xi + w / 2, vb + 2.5, f"{vb:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
            ax2.set_xticks(xx)
            ax2.set_xticklabels(
                ["电价类\n(最低)", "利用水平\n(次低)", "单位造价", "运维/充电价\n(最高)"], fontsize=9
            )
            ax2.set_ylabel("安全边际（%）")
            ax2.set_ylim(0, max(pv_m + be_m) * 1.22)
            ax2.set_title("(b) 光伏 vs 储能 四类核心参数保本安全边际对比", fontsize=11)
            ax2.legend(loc="upper left", fontsize=8.4)
            fig.suptitle(
                "二维 NPV=0 临界边界与跨资产安全边际结构（示例参数，模型税前全投资口径）",
                fontsize=12.5,
                fontweight="bold",
            )
            fig.tight_layout()
            fig.savefig(IMG_DIR / PNG2, bbox_inches="tight", facecolor="white")
            plt.close(fig)


def render_section_md(doc: dict[str, Any]) -> str:
    """渲染 README 盈亏平衡增量章节（表格与数字完全来自 JSON 同源对象）。"""
    pv = doc["pv"]
    lines: list[str] = []
    a = lines.append
    a(START_MARK)
    a("## 盈亏平衡临界值（NPV=0 求根）与保本安全边际（第三轮硬核增量）")
    a("")
    a(
        f"> **参数口径**：{doc['data_badge']}。本节全投资口径为税前 `evaluate(cfg)` 的 `project_npv_wan`（与第 1–4 节税前口径一致，另单列资本金临界值对照），核心代码位于 `renew_eval/sensitivity.py`（只追加函数、不改原函数；求根用纯 Python Illinois 割线二分混合算法，**不依赖 SciPy**），单一事实源为 `docs/break_even_results.json`。"
    )
    a("")
    a("### 方法与严格对账公式")
    a("")
    a(
        "- **数值求根**：先在物理合法搜索区间端点求值（区间须满足 `ProjectEvalConfig` 全部校验边界）；端点异号则直接用 Illinois 改进试位法夹逼求根（保留符号夹逼不变式、同侧连续替换时对 f 值折半加速，超参数边界抛 `ValueError` 时自动内缩或跳过），否则做 33 点粗网格寻找离基线最近的异号区间。收敛阈值 `|f(x*)| ≤ 1e-7` 万元（即 **0.001 元**）。若区间内无极值根（整体恒正或恒负），**返回 `found=False` 与原因说明，绝不硬凑一个假临界值**。"
    )
    a(
        "- **安全边际方向自动判别**：用端点函数值斜率正负自动区分收入型参数（电价/利用小时/循环次数：跌破临界值亏损，安全边际 `(base−root)/base`）与成本型参数（造价/运维/充电价：涨破临界值亏损，安全边际 `(root−base)/base`），按安全边际从小到大排序，最脆弱参数排第一。"
    )
    a(
        "- **光伏电价—发电量折现解析对账桥**：税前全投资 NPV 对上网电价 `P` 严格线性，由年度现金流表手算斜率 `k = Σ_t (energy_out_kwh_t · DF_t) / 1e4`（万元/(元/kWh)），闭式临界电价 `P* = P0 − NPV₀ / k`。"
    )
    a("")
    a("### 光伏标准基准（PV）保本临界值实测表")
    a("")
    a("| 参数（单位） | 基线值 | NPV=0 临界值 | 安全边际（可承受不利变动） | 根处 NPV 残差（万元） |")
    a("| --- | ---: | ---: | ---: | ---: |")
    for r in pv["table"]:
        a(
            f"| {r['label']}（{r['unit']}） | {r['base_value']:.4f} | {r['break_even_value']:.6f} | {r['safety_margin_rel_pct']:.2f}% | {r['f_at_root']:.2e} |"
        )
    a("")
    a(
        f"- **交叉验证亮点**：光伏临界上网电价与基准 LCOE（{pv['base_metrics']['levelized_cost_yuan_per_kwh']:.6f} 元/kWh）数值一致（全投资无杠杆税前口径下 NPV=0 当且仅当电价等于折现口径 LCOE，实测差 `<1e-12`）。"
    )
    a("")
    a("### 储能基准（BESS）与资本金口径对照")
    a("")
    a("| 储能参数（单位） | 基线值 | NPV=0 临界值 | 安全边际 |")
    a("| --- | ---: | ---: | ---: |")
    for r in doc["bess"]["table"]:
        a(
            f"| {r['label']}（{r['unit']}） | {r['base_value']:.4f} | {r['break_even_value']:.6f} | {r['safety_margin_rel_pct']:.2f}% |"
        )
    a("")
    a(f"![临界电价曲线与安全边际](docs/images/{PNG1})")
    a("")
    a(f"![二维临界等高线与跨资产安全边际](docs/images/{PNG2})")
    a("")
    a("### 复现命令与已知边界")
    a("")
    a("```bash")
    a("python scripts/export_break_even.py          # 实跑生成 JSON + 07/08 PNG + 更新 README 本节")
    a("python scripts/export_break_even.py --check  # 纯标准库离线核验（含临界电价与 LCOE 一致性、对账残差）")
    a("pytest tests/test_round3_break_even.py -q    # 新增单元测试与界面 AppTest")
    a("```")
    a("")
    a(
        "**已知边界**：① 盈亏平衡求根基于 `evaluate(cfg)` 其他参数固定不变（ceteris paribus），不考虑多参数联动恶化；② `debt_ratio` 不影响税前全投资 `project_npv_wan` 故不纳入全投资临界值参数，资本金 NPV 另算；③ 若搜索区间无根函数返回 `found=False`，界面会明确提示当前区间恒正或恒负；④ 本节税前口径未含所得税与税收优惠，税后口径的临界值可在第 5 页签税后模块基础上另行扩展。"
    )
    a("")
    a("**同源校验串**：")
    for s in doc["check_strings"][:-2]:
        a(f"- {s}")
    a(END_MARK)
    return "\n".join(lines)


def update_readme(section_md: str) -> None:
    """幂等替换或追加 README 盈亏平衡标记区块。"""
    text = README_PATH.read_text(encoding="utf-8")
    if START_MARK in text and END_MARK in text:
        i0 = text.index(START_MARK)
        i1 = text.index(END_MARK) + len(END_MARK)
        new_text = text[:i0] + section_md.strip() + text[i1:]
    else:
        new_text = text.rstrip() + "\n\n" + section_md.strip() + "\n"
    README_PATH.write_text(new_text, encoding="utf-8", newline="\n")


def check_existing() -> list[str]:
    """纯标准库离线核验：临界电价=LCOE、桥斜率闭式自洽、边际方向、JSON/README/PNG 与禁词。"""
    problems: list[str] = []
    if not JSON_PATH.exists():
        return ["缺少 docs/break_even_results.json，请先运行 scripts/export_break_even.py"]
    raw = JSON_PATH.read_text(encoding="utf-8")
    if "NaN" in raw or "Infinity" in raw:
        problems.append("JSON 含 NaN/Infinity")
    doc = json.loads(raw)
    readme = README_PATH.read_text(encoding="utf-8")
    pv = doc["pv"]

    # 1) 解析桥与 LCOE 恒等式复核
    ref = pv["analytic_price_reference"]
    tmap = {r["field"]: r for r in pv["table"]}
    for f, r in tmap.items():
        if not r["found"] or r["break_even_value"] is None:
            problems.append(f"{f} 基准场景未找到临界值")
            continue
        if r["f_at_root"] is None or abs(r["f_at_root"]) > 1e-6:
            problems.append(f"{f} 根处 NPV 残差过大：{r['f_at_root']}")
        if r["safety_margin_rel_pct"] is None or r["safety_margin_rel_pct"] <= 0:
            problems.append(f"{f} 基准场景安全边际非正：{r['safety_margin_rel_pct']}")
    tp = tmap["tariff_yuan_per_kwh"]["break_even_value"]
    lcoe = pv["base_metrics"]["levelized_cost_yuan_per_kwh"]
    if not math.isclose(tp, lcoe, rel_tol=0.0, abs_tol=1e-7):
        problems.append(f"光伏临界电价 {tp} 与 LCOE {lcoe} 不一致")
    if abs(ref["p_star_closed_form"] - tp) > 1e-7:
        problems.append("闭式解析临界电价与 Illinois 数值根不一致")
    if abs(ref["npv_at_p_star_closed_form_wan"]) > 1e-6:
        problems.append("闭式临界电价回代 NPV 非零超限")
    if abs(ref["slope_rel_diff"]) > 1e-9:
        problems.append("手算折现桥斜率与两点割线斜率不一致")
    eq_val = pv["equity_tariff_break_even"]["value"]
    if eq_val is None or not (eq_val > tp):
        problems.append(f"资本金临界电价 {eq_val} 应高于全投资临界电价 {tp}（70% 杠杆需覆盖债务本息）")
    if pv["no_root_boundary_demo"]["found"] is not False:
        problems.append("无解高造价区间未诚实返回 found=False")
    for r in doc["bess"]["table"]:
        if not r["found"] or abs(r["f_at_root"]) > 1e-6:
            problems.append(f"储能临界值未收敛：{r['field']}")

    # 2) README 与 PNG 核验
    if START_MARK not in readme or END_MARK not in readme:
        problems.append("README 缺少 BREAK_EVEN 标记区块")
    else:
        block = readme[readme.index(START_MARK) : readme.index(END_MARK) + len(END_MARK)]
        for s in doc["check_strings"]:
            if s not in block:
                problems.append(f"README 本节缺少校验串：{s[:60]}")
        for bad in ("{r[", "{s[", "{b[", "TODO_FILL", "__BREAK_"):
            if bad in block:
                problems.append(f"README 本节残留模板碎片 {bad}")
    win_u = "C:" + chr(92) + "Users" + chr(92)
    if win_u in readme or win_u in raw or ("23" + ".08") in readme or ("23" + ".08") in raw:
        problems.append("出现本机路径或内部专有字面量")

    for fn in (PNG1, PNG2):
        p = IMG_DIR / fn
        if not p.exists():
            problems.append(f"缺少 PNG {fn}")
        else:
            rb = p.read_bytes()
            if not rb.startswith(b"\x89PNG\r\n\x1a\n") or len(rb) < 25_000:
                problems.append(f"PNG 无效或过小 {fn}: {len(rb)}")
        if f"docs/images/{fn}" not in readme:
            problems.append(f"README 未引用 {fn}")
    return problems


def main() -> int:
    """CLI 入口。"""
    parser = argparse.ArgumentParser(description="导出/核验盈亏平衡临界值实测结果")
    parser.add_argument("--check", action="store_true", help="纯标准库只读离线核验，不写文件")
    args = parser.parse_args()
    if args.check:
        probs = check_existing()
        if probs:
            print("[FAIL] 盈亏平衡离线核验未通过：")
            for x in probs:
                print("  -", x)
            return 1
        print("[OK] 盈亏平衡 JSON、临界电价=LCOE、解析桥对账、README 与 2 张 PNG 核验全部通过（纯标准库）。")
        return 0

    doc = compute_results()
    render_pngs(doc)
    JSON_PATH.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    update_readme(doc["section_md"])
    probs = check_existing()
    if probs:
        print("[FAIL] 导出后自检失败：", probs)
        return 1
    print(f"[OK] 已生成 {PNG1}、{PNG2}、docs/break_even_results.json 并更新 README 区块。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
