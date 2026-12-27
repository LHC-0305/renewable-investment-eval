"""Single-factor sensitivity (tornado) and 2D parameter grid analysis."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .config import ASSET_BESS, ASSET_PV, ProjectEvalConfig
from .metrics import evaluate

# (field_name, label_zh, kind, decimals, unit_text, perturb_mode)
# perturb_mode: "rel20" -> x(1±20%) relative swing; "abs_1pp" -> ±0.01 absolute (for discount rate)
_PV_SPECS = [
    ("tariff_yuan_per_kwh", "光伏上网电价", "rel20", 3, "元/kWh"),
    ("full_load_hours", "首年等效利用小时", "rel20", 0, "h"),
    ("unit_capex_yuan_per_w", "光伏单位造价", "rel20", 3, "元/W"),
    ("om_yuan_per_kw_year", "年运维费单价", "rel20", 1, "元/(kW·年)"),
    ("degradation_rate", "年发电量衰减率", "rel20", 2, "%"),
    ("discount_rate", "全投资折现率", "abs_1pp", 2, "%"),
]

_BESS_SPECS = [
    ("discharge_price_yuan_per_kwh", "放电收益单价", "rel20", 3, "元/kWh"),
    ("charge_price_yuan_per_kwh", "充电购电价", "rel20", 3, "元/kWh"),
    ("cycles_per_day", "日等效循环次数", "rel20", 2, "次/天"),
    ("unit_capex_yuan_per_wh", "储能单位造价", "rel20", 3, "元/Wh"),
    ("degradation_rate", "年容量衰减率", "rel20", 2, "%"),
    ("discount_rate", "全投资折现率", "abs_1pp", 2, "%"),
]

_TARGET_LABELS = {
    "project_npv_wan": ("全投资 NPV", "万元"),
    "equity_npv_wan": ("资本金 NPV", "万元"),
    "levelized_cost_yuan_per_kwh": ("LCOE / LCOS", "元/kWh"),
}

# Safe fields allowed in 2D grid UI dropdown
GRID_FIELD_CHOICES_PV = {
    "tariff_yuan_per_kwh": "光伏上网电价（元/kWh）",
    "full_load_hours": "首年等效利用小时（h）",
    "unit_capex_yuan_per_w": "光伏单位造价（元/W）",
    "om_yuan_per_kw_year": "年运维费单价（元/(kW·年)）",
    "degradation_rate": "年衰减率（%）",
    "discount_rate": "全投资折现率（%）",
    "debt_ratio": "贷款比例（%）",
}

GRID_FIELD_CHOICES_BESS = {
    "discharge_price_yuan_per_kwh": "放电收益单价（元/kWh）",
    "charge_price_yuan_per_kwh": "充电购电价（元/kWh）",
    "cycles_per_day": "日等效循环次数（次/天）",
    "unit_capex_yuan_per_wh": "储能单位造价（元/Wh）",
    "degradation_rate": "年衰减率（%）",
    "discount_rate": "全投资折现率（%）",
    "debt_ratio": "贷款比例（%）",
}


def _fmt_param_value(val: float, unit: str, decimals: int) -> str:
    """Format a parameter value with explicit unit (percent values given as fractions 0–1)."""
    if unit == "%":
        return f"{val * 100.0:.{decimals}f}%"
    return f"{val:.{decimals}f} {unit}"


def tornado_parameter_specs(asset_type: str) -> list[tuple]:
    """Return parameter perturbation specs for the given asset type."""
    return list(_PV_SPECS if asset_type == ASSET_PV else _BESS_SPECS)


def _perturb_bounds(base_val: float, mode: str, swing: float) -> tuple[float, float]:
    if mode == "rel20":
        low = base_val * (1.0 - swing)
        high = base_val * (1.0 + swing)
        if base_val >= 0:
            low = max(0.0, low)
    elif mode == "abs_1pp":
        low = base_val - swing
        high = base_val + swing
    else:  # pragma: no cover
        raise ValueError(f"未知扰动方式：{mode}")
    return float(low), float(high)


def compute_tornado(
    cfg: ProjectEvalConfig,
    target_metric: str = "project_npv_wan",
    swing: float = 0.20,
) -> pd.DataFrame:
    """Compute 6-parameter single-factor sensitivity (tornado) table.

    Perturbation rules (documented in README):
    - Non-discount-rate parameters swing proportionally by `±swing` (default `swing=0.20`, i.e. ±20%);
      non-negative physical parameters are floored at their valid lower bounds.
    - Discount rate (`discount_rate`) uses an absolute step of `swing * 5` percentage points in decimal
      terms (`swing=0.20` → ±0.01 = ±1.0 个百分点), lower bounded at 0.05%.
    - Rows are sorted by `impact_span` ascending so `barh` plots the largest impact at the top.
    - Note on table direction: `low_range_text` / `high_range_text` always refer to the parameter's
      own low and high values; therefore for CAPEX or discount rate, `low_delta` can be positive.
    """
    if target_metric not in _TARGET_LABELS:
        raise ValueError(f"不支持的龙卷风目标指标：{target_metric}")
    if not (0.01 <= float(swing) <= 0.50):
        raise ValueError(f"敏感性浮动比例须在 1%–50% 之间，当前为 {swing}")

    base_res = evaluate(cfg)
    base_val = float(base_res.metrics[target_metric])

    rows: list[dict] = []
    for field, label, mode, decimals, unit in tornado_parameter_specs(cfg.asset_type):
        base_p = float(getattr(cfg, field))
        if mode == "abs_1pp":
            # Rule: discount rate absolute step in percentage points equals swing * 5 (so ±20% swing -> ±1pp = 0.01)
            abs_step = swing * 0.05
            low_p = max(0.0005, base_p - abs_step)
            high_p = base_p + abs_step
        else:
            low_p, high_p = _perturb_bounds(base_p, mode, swing)
            if field == "full_load_hours" or field == "cycles_per_day":
                low_p = max(0.1 if field == "cycles_per_day" else 1.0, low_p)
                low_p = max(1.0 if field == "full_load_hours" else 0.1, low_p)

        res_low = evaluate(replace(cfg, **{field: low_p}))
        res_high = evaluate(replace(cfg, **{field: high_p}))
        v_low = float(res_low.metrics[target_metric])
        v_high = float(res_high.metrics[target_metric])

        low_txt = _fmt_param_value(low_p, unit, decimals)
        high_txt = _fmt_param_value(high_p, unit, decimals)
        rows.append(
            {
                "field": field,
                "label": label,
                "low_range_text": low_txt,
                "high_range_text": high_txt,
                "base_value": base_p,
                "low_value": low_p,
                "high_value": high_p,
                "base_target": base_val,
                "low_target": v_low,
                "high_target": v_high,
                "low_delta": v_low - base_val,
                "high_delta": v_high - base_val,
                "impact_span": abs(v_high - v_low),
            }
        )

    df = pd.DataFrame(rows).sort_values(
        ["impact_span", "label"], ascending=[True, True], kind="mergesort", ignore_index=True
    )
    df.attrs["target_metric"] = target_metric
    df.attrs["target_label"], df.attrs["target_unit"] = _TARGET_LABELS[target_metric]
    df.attrs["swing"] = float(swing)
    return df


def sort_tornado_for_display(tor: pd.DataFrame) -> pd.DataFrame:
    """Return rows ordered largest impact first (ties broken by label ascending) for README tables and charts.

    Sharing one display-order function between benchmark.py and plots.py guarantees the top table row
    always matches the topmost bar pair in Figure 3, even when two factors have identical impact_span.
    """
    return tor.sort_values(
        ["impact_span", "label"], ascending=[False, True], kind="mergesort", ignore_index=True
    )


def build_default_grid_axes(cfg: ProjectEvalConfig, param: str) -> np.ndarray:
    """Return sensible 5-point grid values for a given parameter around current config value."""
    base = float(getattr(cfg, param))
    if param in ("discount_rate", "degradation_rate"):
        # percentage-rate fields: add/subtract percentage points around base
        span = max(base * 0.4, 0.01)
        vals = base + np.linspace(-span, span, 5)
        return np.round(np.maximum(vals, 0.001), 6)
    if param == "debt_ratio":
        vals = np.array([0.0, 0.35, 0.50, 0.70, 0.85])
        return vals
    if base == 0:
        return np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    vals = base * np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    # Round to sensible precision (6 decimals) avoiding float artifacts
    return np.round(vals, 6)


def compute_2d_heatmap(
    cfg: ProjectEvalConfig,
    row_field: str,
    col_field: str,
    row_values=None,
    col_values=None,
    target_metric: str = "project_npv_wan",
) -> pd.DataFrame:
    """Compute N×M target metric grid varying `row_field` (rows) and `col_field` (columns)."""
    if row_field == col_field:
        raise ValueError("二维矩阵的行参数与列参数必须不同")
    valid_fields = set(GRID_FIELD_CHOICES_PV if cfg.asset_type == ASSET_PV else GRID_FIELD_CHOICES_BESS)
    if row_field not in valid_fields or col_field not in valid_fields:
        raise ValueError(f"行/列参数必须在可调整参数列表内，当前为 {row_field}, {col_field}")
    if target_metric not in _TARGET_LABELS:
        raise ValueError(f"不支持的矩阵目标指标：{target_metric}")

    rv = np.asarray(
        row_values if row_values is not None else build_default_grid_axes(cfg, row_field), dtype=float
    )
    cv = np.asarray(
        col_values if col_values is not None else build_default_grid_axes(cfg, col_field), dtype=float
    )

    mat = np.zeros((len(rv), len(cv)), dtype=np.float64)
    for i, r_val in enumerate(rv):
        for j, c_val in enumerate(cv):
            try:
                sub_cfg = replace(cfg, **{row_field: float(r_val), col_field: float(c_val)})
                mat[i, j] = float(evaluate(sub_cfg).metrics[target_metric])
            except ValueError:
                mat[i, j] = (
                    np.nan
                )  # infeasible combination (e.g. loan_years > life_years) shown blank honestly
    df = pd.DataFrame(mat, index=[round(float(x), 6) for x in rv], columns=[round(float(x), 6) for x in cv])
    df.index.name = row_field
    df.attrs["row_label"] = (
        GRID_FIELD_CHOICES_PV if cfg.asset_type == ASSET_PV else GRID_FIELD_CHOICES_BESS
    )[row_field]
    df.attrs["col_label"] = (
        GRID_FIELD_CHOICES_PV if cfg.asset_type == ASSET_PV else GRID_FIELD_CHOICES_BESS
    )[col_field]
    df.attrs["target_metric"] = target_metric
    df.attrs["target_label"], df.attrs["target_unit"] = _TARGET_LABELS[target_metric]
    return df


# ---------------------------------------------------------------------------
# Break-even (NPV=0 root-finding) and safety-margin analysis (A+B Round-3 module)
# Added without touching existing functions above so Round-1/2 benchmarks remain identical.
# ---------------------------------------------------------------------------

# field -> (label_zh, unit, default_search_lo, default_search_hi)
_PV_BREAK_EVEN_FIELDS = {
    "tariff_yuan_per_kwh": ("光伏上网电价", "元/kWh", 0.0, 1.5),
    "full_load_hours": ("首年等效利用小时", "h", 50.0, 3000.0),
    "unit_capex_yuan_per_w": ("光伏单位造价", "元/W", 0.5, 12.0),
    "om_yuan_per_kw_year": ("年运维费单价", "元/(kW·年)", 0.0, 300.0),
}

_BESS_BREAK_EVEN_FIELDS = {
    "discharge_price_yuan_per_kwh": ("放电收益单价", "元/kWh", 0.0, 3.0),
    "charge_price_yuan_per_kwh": ("充电购电价", "元/kWh", 0.0, 2.5),
    "cycles_per_day": ("日等效循环次数", "次/天", 0.1, 4.0),
    "unit_capex_yuan_per_wh": ("储能单位造价", "元/Wh", 0.2, 4.0),
}


def _break_even_fields_for(asset_type: str) -> dict:
    """Return allowed break-even parameter dictionary for PV or BESS assets (reject unknown types)."""
    if asset_type == ASSET_PV:
        return _PV_BREAK_EVEN_FIELDS
    if asset_type == ASSET_BESS:
        return _BESS_BREAK_EVEN_FIELDS
    raise ValueError(f"未知资产类型 {asset_type!r}，仅支持 {ASSET_PV} 或 {ASSET_BESS}")


def break_even_parameter_choices(asset_type: str) -> dict[str, str]:
    """Return `{field: label_with_unit}` options for UI dropdown of break-even parameters."""
    return {k: f"{v[0]}（{v[1]}）" for k, v in _break_even_fields_for(asset_type).items()}


def _illinois_refine(f, a: float, b: float, fa: float, fb: float, tol: float, max_iter: int):
    """Safeguarded Illinois false-position solver on a sign-changing bracket [a, b].

    Returns (root_x, root_fx, iterations). Always brackets the root; positive halving
    factors preserve sign comparisons for fa and fb.
    """
    c = 0.5 * (a + b)
    fc = 0.5 * (fa + fb)
    side = 0
    it_used = 0
    for it in range(1, max_iter + 1):
        it_used = it
        denom = fb - fa
        c = (a * fb - b * fa) / denom if abs(denom) > 1e-30 else 0.5 * (a + b)
        if not (a < c < b):
            c = 0.5 * (a + b)
        fc = float(f(c))
        if abs(fc) <= tol or (b - a) <= 1e-12 * max(1.0, abs(c)):
            break
        if fa * fc < 0.0:
            b, fb = c, fc
            if side == -1:
                fa *= 0.5
            side = -1
        else:
            a, fa = c, fc
            if side == 1:
                fb *= 0.5
            side = 1
    return float(c), float(fc), it_used


def solve_break_even_parameter(
    cfg: ProjectEvalConfig,
    field: str,
    target_metric: str = "project_npv_wan",
    search_lo: float | None = None,
    search_hi: float | None = None,
    tol_value: float = 1e-7,
    max_iter: int = 80,
) -> dict:
    """Solve parameter value x* such that `evaluate(cfg at field=x*).metrics[target_metric] == 0`.

    Method: evaluate search endpoints first; only if both endpoints share the same sign do a
    33-point coarse interior grid scan and choose the sign-change bracket closest to the current
    base value. Refine the bracket with the safeguarded Illinois method (no scipy dependency).

    Safety margin convention (signed relative to base, positive = 参数还能承受的不利空间百分比):
    - Positive-slope fields (tariff / hours / cycles, target rises with param): parameter can fall
      from base toward root -> margin_pct = (base - root) / base * 100.
    - Negative-slope fields (capex / om / charge price, target falls with param): parameter can rise
      from base toward root -> margin_pct = (root - base) / base * 100.

    Args:
        cfg: Base project configuration.
        field: One of the asset-specific break-even parameter fields (debt_ratio intentionally
            excluded because unlevered NPV is independent of debt ratio).
        target_metric: One of project_npv_wan, equity_npv_wan, levelized_cost_yuan_per_kwh
            (levelized_cost is positive and has no zero root in normal ranges -> found=False).
        search_lo, search_hi: Optional custom search interval overrides.
        tol_value: Absolute residual tolerance on target metric (default 1e-7, i.e. 0.001 元 for 万元 NPV).
        max_iter: Maximum Illinois iterations.

    Returns:
        JSON-serializable dict (never contains NaN; value/margin are None when found is False).
    """
    spec_map = _break_even_fields_for(cfg.asset_type)
    if field not in spec_map:
        raise ValueError(
            f"参数 {field} 不支持盈亏平衡求根（可选：{sorted(spec_map)}；debt_ratio 不影响全投资 NPV 故排除）"
        )
    if target_metric not in _TARGET_LABELS:
        raise ValueError(f"不支持的目标指标：{target_metric}")
    label, unit, def_lo, def_hi = spec_map[field]
    lo = float(def_lo if search_lo is None else search_lo)
    hi = float(def_hi if search_hi is None else search_hi)
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        raise ValueError(f"搜索区间非法：[{lo}, {hi}]，须满足 hi > lo")
    if float(tol_value) <= 0:
        raise ValueError("tol_value 必须为正数")

    base_val = float(getattr(cfg, field))
    base_target = float(evaluate(cfg).metrics[target_metric])
    n_eval = 0
    t_label, t_unit = _TARGET_LABELS[target_metric]

    def f(x: float) -> float:
        """Evaluate target metric at candidate parameter value x."""
        nonlocal n_eval
        n_eval += 1
        return float(evaluate(replace(cfg, **{field: float(x)})).metrics[target_metric])

    def f_safe(x: float) -> float:
        """Wrap f for coarse-grid scanning: config validation out-of-range points become NaN."""
        try:
            val = f(x)
        except ValueError:
            return float("nan")
        return val

    # 端点若触及配置合法性上界（例如电价/造价等组合导致贷款年数越界以外约束），向内收缩半步
    try:
        f_lo = f(lo)
    except ValueError:
        lo = lo + 0.02 * (hi - lo)
        f_lo = f(lo)
    try:
        f_hi = f(hi)
    except ValueError:
        hi = hi - 0.02 * (hi - lo)
        f_hi = f(hi)
    root_x: float | None = None
    root_fx: float | None = None
    it_used = 0

    if abs(f_lo) <= tol_value:
        root_x, root_fx = lo, f_lo
    elif abs(f_hi) <= tol_value:
        root_x, root_fx = hi, f_hi
    elif f_lo * f_hi < 0.0:
        root_x, root_fx, it_used = _illinois_refine(f, lo, hi, f_lo, f_hi, float(tol_value), max_iter)
    else:
        # 端点同号：扫描内部粗网格寻找离基线值最近的异号夹逼区间
        grid = np.linspace(lo, hi, 33)
        vals = [f_safe(float(g)) for g in grid]
        brackets = []
        for i in range(len(grid) - 1):
            if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0.0:
                mid = 0.5 * (grid[i] + grid[i + 1])
                brackets.append(
                    (
                        abs(mid - base_val),
                        float(grid[i]),
                        float(grid[i + 1]),
                        float(vals[i]),
                        float(vals[i + 1]),
                    )
                )
        if brackets:
            brackets.sort(key=lambda t: t[0])
            _, a, b, fa, fb = brackets[0]
            root_x, root_fx, it_used = _illinois_refine(f, a, b, fa, fb, float(tol_value), max_iter)

    if root_x is None or root_fx is None:
        sign_txt = "非负" if f_lo >= 0.0 and f_hi >= 0.0 else "非正"
        return {
            "field": field,
            "label": label,
            "unit": unit,
            "target_metric": target_metric,
            "target_label": t_label,
            "target_unit": t_unit,
            "found": False,
            "value": None,
            "base_value": base_val,
            "base_target": base_target,
            "safety_margin_rel_pct": None,
            "direction_note": "",
            "f_at_root": None,
            "n_evaluations": int(n_eval),
            "iterations": int(it_used),
            "search_lo": lo,
            "search_hi": hi,
            "reason": f"在搜索区间 [{lo:g}, {hi:g}] 内 {t_label} 未检测到 NPV=0 变号根（区间端点目标值分别为 {f_lo:,.2f} 与 {f_hi:,.2f}，整体呈{sign_txt}）",
        }

    slope_sign = 1.0 if f_hi >= f_lo else -1.0
    if abs(base_val) < 1e-12:
        margin_pct = None
    elif slope_sign > 0:
        margin_pct = (base_val - root_x) / abs(base_val) * 100.0
    else:
        margin_pct = (root_x - base_val) / abs(base_val) * 100.0

    direction_note = (
        "正向参数（电价/小时/循环等）：数值跌向临界值以下则目标指标转负"
        if slope_sign > 0
        else "成本型参数（造价/运维/充电价等）：数值涨向临界值以上则目标指标转负"
    )
    return {
        "field": field,
        "label": label,
        "unit": unit,
        "target_metric": target_metric,
        "target_label": t_label,
        "target_unit": t_unit,
        "found": True,
        "value": float(root_x),
        "base_value": base_val,
        "base_target": base_target,
        "safety_margin_rel_pct": float(margin_pct) if margin_pct is not None else None,
        "direction_note": direction_note,
        "f_at_root": float(root_fx),
        "n_evaluations": int(n_eval),
        "iterations": int(it_used),
        "search_lo": lo,
        "search_hi": hi,
        "reason": "",
    }


def compute_break_even_table(cfg: ProjectEvalConfig, target_metric: str = "project_npv_wan") -> pd.DataFrame:
    """Compute break-even values and safety margins for the 4 core parameters of current asset type.

    Rows are ordered by safety_margin_rel_pct ascending (smallest / most fragile margin first);
    unsolvable parameters are placed last with break_even_value = None.
    """
    fields = list(_break_even_fields_for(cfg.asset_type).keys())
    records = [solve_break_even_parameter(cfg, f, target_metric=target_metric) for f in fields]
    sortable = [
        r["safety_margin_rel_pct"]
        if (r["found"] and r["safety_margin_rel_pct"] is not None)
        else float("1e30")
        for r in records
    ]
    order = sorted(range(len(records)), key=lambda i: (sortable[i], records[i]["field"]))
    rows = [records[i] for i in order]
    df = pd.DataFrame(rows).rename(columns={"value": "break_even_value"})
    df.attrs["target_metric"] = target_metric
    df.attrs["target_label"] = _TARGET_LABELS[target_metric][0]
    df.attrs["target_unit"] = _TARGET_LABELS[target_metric][1]
    return df


def compute_break_even_curve(
    cfg: ProjectEvalConfig,
    field: str,
    target_metric: str = "project_npv_wan",
    break_even_value: float | None = None,
    n_points: int = 25,
) -> pd.DataFrame:
    """Compute target-metric curve over a window spanning both current base and break-even root.

    Curve window covers [0.65*min(base, root), 1.35*max(base, root)] (clipped at physical minimum)
    so the NPV=0 horizontal crossing and both markers are always visible on one plot.
    """
    spec_map = _break_even_fields_for(cfg.asset_type)
    if field not in spec_map:
        raise ValueError(f"不支持的曲线参数：{field}")
    if int(n_points) < 5:
        raise ValueError("n_points 至少为 5")
    base = float(getattr(cfg, field))
    center2 = float(break_even_value) if break_even_value is not None else base
    lo_ref = min(base, center2)
    hi_ref = max(base, center2)
    span = max(hi_ref - lo_ref, abs(base) * 0.05, 1e-6)
    lo = max(0.0, lo_ref - 0.45 * span)
    hi = hi_ref + 0.45 * span
    xs = np.linspace(lo, hi, int(n_points))
    vals = [float(evaluate(replace(cfg, **{field: float(x)})).metrics[target_metric]) for x in xs]
    return pd.DataFrame({"param_value": xs, "target_value": vals})


def analytic_linear_price_break_even_reference(cfg: ProjectEvalConfig, delta_price: float = 0.02) -> dict:
    """Exact closed-form break-even price reference via cash-flow discount bridge (analytic check).

    For unlevered pre-tax project NPV (`project_npv_wan`), annual project free cash flow is linear in
    the sale price P (PV model: sale_price, BESS discharge price): revenue_t = energy_out_kwh_t * P
    and all other project cash flow terms are independent of P. Hence
        d(NPV_wan)/dP = sum_t energy_out_kwh_t * project_discount_factor_t / 1e4 = k_manual,
        P* = P_0 - NPV_0_wan / k_manual.
    This helper computes k_manual directly from evaluate(cfg).annual columns and cross-checks it
    against an independent two-point secant evaluation delta_price away from current price.
    """
    if cfg.asset_type != ASSET_PV:
        raise ValueError("解析电价—发电量折现桥参考公式仅适用于光伏全投资税前 NPV（asset_type 须为 PV）")
    price_field = "tariff_yuan_per_kwh"
    base_p = float(cfg.tariff_yuan_per_kwh)
    res0 = evaluate(cfg)
    npv0_wan = float(res0.metrics["project_npv_wan"])
    ann = res0.annual
    k_manual_wan = float(
        np.sum(
            ann["energy_out_kwh"].to_numpy(dtype=float) * ann["project_discount_factor"].to_numpy(dtype=float)
        )
        / 1e4
    )
    if k_manual_wan <= 0:
        raise ValueError("全投资折现发电量非正，无法计算解析临界电价")

    p_star_closed_form = base_p - npv0_wan / k_manual_wan
    npv_at_p1 = float(
        evaluate(replace(cfg, **{price_field: base_p + float(delta_price)})).metrics["project_npv_wan"]
    )
    k_secant = (npv_at_p1 - npv0_wan) / float(delta_price)
    p_star_secant = base_p - npv0_wan / k_secant

    res_at_star = float(
        evaluate(replace(cfg, **{price_field: float(p_star_closed_form)})).metrics["project_npv_wan"]
    )
    return {
        "field": price_field,
        "base_price_yuan_per_kwh": base_p,
        "base_project_npv_wan": npv0_wan,
        "k_manual_wan_per_yuan_kwh": k_manual_wan,
        "k_secant_wan_per_yuan_kwh": float(k_secant),
        "slope_rel_diff": float(abs(k_manual_wan - k_secant) / abs(k_manual_wan)),
        "p_star_closed_form": float(p_star_closed_form),
        "p_star_secant": float(p_star_secant),
        "npv_at_p_star_closed_form_wan": float(res_at_star),
    }
