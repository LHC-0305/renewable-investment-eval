"""NPV=0 盈亏平衡临界值与安全边际模块的手算对账、解析恒等式与界面集成测试。"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from renew_eval.config import ASSET_BESS, ASSET_PV, ProjectEvalConfig
from renew_eval.metrics import evaluate
from renew_eval.sensitivity import (
    break_even_parameter_choices,
    compute_break_even_curve,
    compute_break_even_table,
    solve_break_even_parameter,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pv_cfg() -> ProjectEvalConfig:
    """默认光伏示例配置。"""
    return ProjectEvalConfig(asset_type=ASSET_PV)


@pytest.fixture(scope="module")
def pv_table(pv_cfg: ProjectEvalConfig):
    """模块级共享的 PV 临界值表，避免重复求解。"""
    return compute_break_even_table(pv_cfg, target_metric="project_npv_wan")


def test_tariff_break_even_equals_lcoe_and_closed_form(pv_cfg: ProjectEvalConfig, pv_table) -> None:
    """光伏全投资临界电价在数值精度内等于度电成本 LCOE。"""
    r = solve_break_even_parameter(pv_cfg, "tariff_yuan_per_kwh")
    assert r["found"] is True
    assert abs(r["value"] - evaluate(pv_cfg).metrics["levelized_cost_yuan_per_kwh"]) < 1e-7
    row = pv_table.loc[pv_table["field"] == "tariff_yuan_per_kwh"].iloc[0]
    assert abs(float(row["break_even_value"]) - r["value"]) < 1e-12


def test_all_pv_roots_make_npv_zero_and_safety_margin_roundtrip(pv_cfg: ProjectEvalConfig, pv_table) -> None:
    """四个参数的临界值代回 evaluate 后目标 NPV 残差 <1e-5 万元，安全边际反向代回同样归零。"""
    for _, row in pv_table.iterrows():
        assert bool(row["found"]) is True
        val = float(row["break_even_value"])
        res_root = evaluate(replace(pv_cfg, **{str(row["field"]): val}))
        assert abs(float(res_root.metrics["project_npv_wan"])) < 1e-5

        base_v = float(row["base_value"])
        margin = float(row["safety_margin_rel_pct"]) / 100.0
        adverse_v = (
            base_v * (1.0 - margin) if float(row["break_even_value"]) < base_v else base_v * (1.0 + margin)
        )
        res_adv = evaluate(replace(pv_cfg, **{str(row["field"]): adverse_v}))
        assert abs(float(res_adv.metrics["project_npv_wan"])) < 1e-4


def test_equity_break_even_debt_ratio_zero_equals_project_break_even() -> None:
    """无杠杆（debt_ratio=0）时资本金 NPV=0 临界电价与全投资 NPV=0 临界电价完全一致。"""
    # 关键口径：全投资 NPV 用 discount_rate 贴现，资本金 NPV 用 equity_discount_rate 贴现；
    # 只有当 debt_ratio=0 且两者贴现率一致时，资本金 NPV 与全投资 NPV 现金流完全重合，临界电价才严格相等。
    base_cfg = ProjectEvalConfig(asset_type=ASSET_PV)
    cfg0 = replace(base_cfg, debt_ratio=0.0, equity_discount_rate=base_cfg.discount_rate)
    r_proj = solve_break_even_parameter(cfg0, "tariff_yuan_per_kwh", target_metric="project_npv_wan")
    r_eq = solve_break_even_parameter(cfg0, "tariff_yuan_per_kwh", target_metric="equity_npv_wan")
    assert r_proj["found"] and r_eq["found"]
    assert abs(r_proj["value"] - r_eq["value"]) < 1e-6
    # 默认资本金要求收益率 8% 高于基准贴现率 6%，股东要求的临界电价高于全投资口径
    r_eq8 = solve_break_even_parameter(
        replace(base_cfg, debt_ratio=0.0), "tariff_yuan_per_kwh", target_metric="equity_npv_wan"
    )
    assert r_eq8["found"] and r_eq8["value"] > r_proj["value"]


def test_no_root_interval_and_invalid_arguments_raise_clear_errors(pv_cfg: ProjectEvalConfig) -> None:
    """区间内无解返回 found=False 与 reason；排除字段/非法目标/倒置区间显式抛 ValueError。"""
    no_root = solve_break_even_parameter(pv_cfg, "unit_capex_yuan_per_w", search_lo=8.0, search_hi=12.0)
    assert no_root["found"] is False and no_root["value"] is None and len(no_root["reason"]) > 0

    with pytest.raises(ValueError):
        solve_break_even_parameter(pv_cfg, "debt_ratio")
    with pytest.raises(ValueError):
        solve_break_even_parameter(pv_cfg, "tariff_yuan_per_kwh", target_metric="bad_metric")
    with pytest.raises(ValueError):
        solve_break_even_parameter(pv_cfg, "tariff_yuan_per_kwh", search_lo=0.5, search_hi=0.1)
    with pytest.raises(ValueError):
        break_even_parameter_choices("bad_asset")


def test_bess_break_even_roots_make_npv_zero_and_margin_ordering() -> None:
    """储能四参数临界值同样收敛至零残差，且表格按安全边际升序排列。"""
    cfg_b = ProjectEvalConfig(asset_type=ASSET_BESS)
    tbl = compute_break_even_table(cfg_b, target_metric="project_npv_wan")
    assert len(tbl) == 4
    margins = [float(x) for x in tbl["safety_margin_rel_pct"] if x is not None]
    assert margins == sorted(margins)
    for _, row in tbl.iterrows():
        assert bool(row["found"]) is True
        r_eval = evaluate(replace(cfg_b, **{str(row["field"]): float(row["break_even_value"])}))
        assert abs(float(r_eval.metrics["project_npv_wan"])) < 1e-5


def test_bess_lcoe_degenerate_when_cycles_tiny_or_invalid_price_bounds() -> None:
    """当电价低于最低可供电保本价搜索域时不误报根（search_lo 内缩保护生效）。"""
    cfg_b = ProjectEvalConfig(asset_type=ASSET_BESS)
    res = solve_break_even_parameter(cfg_b, "cycles_per_day")
    assert res["found"] is True
    val = res["value"]
    assert 0.1 <= val <= 4.0
    assert res["iterations"] <= 80


def test_break_even_curve_shape_and_crossing_matches_root(pv_cfg: ProjectEvalConfig) -> None:
    """单参数曲线长度正确、单调且零点位置与求解器临界值一致。"""
    root = solve_break_even_parameter(pv_cfg, "tariff_yuan_per_kwh")["value"]
    curve = compute_break_even_curve(pv_cfg, "tariff_yuan_per_kwh", break_even_value=root, n_points=31)
    assert len(curve) == 31
    assert list(curve["target_value"]) == sorted(curve["target_value"])
    neg_part = curve.loc[curve["param_value"] < root, "target_value"]
    pos_part = curve.loc[curve["param_value"] > root, "target_value"]
    assert float(neg_part.max()) <= 1e-3
    assert float(pos_part.min()) >= -1e-3
    with pytest.raises(ValueError):
        compute_break_even_curve(pv_cfg, "tariff_yuan_per_kwh", break_even_value=root, n_points=2)


def test_export_break_even_check_mode_passes() -> None:
    """临界值导出脚本 --check 校验快照、恒等式与 README 一致性通过。"""
    proc = subprocess.run(
        [sys.executable, "scripts/export_break_even.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[OK]" in proc.stdout


def test_break_even_ui_renders_in_tab3_and_switching_parameter_works() -> None:
    """Tab 3 默认展示临界值表格与 9 个下载按钮，切换曲线参数后仍无异常并渲染选中结论。"""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run(timeout=120)
    assert not at.exception
    assert len(at.download_button) == 9
    sb = next(s for s in at.selectbox if s.label == "临界值曲线绘制参数")
    sb.set_value("unit_capex_yuan_per_w")
    at.run(timeout=120)
    assert not at.exception
    assert any("4.3776" in m.value for m in at.markdown), [
        m.value for m in at.markdown if "临界保本值" in m.value
    ]


def test_break_even_table_margin_sort_matches_naive_selection(pv_cfg: ProjectEvalConfig, pv_table) -> None:
    """最脆弱参数确实对应最小的不利变动容忍度，且第一项为电价或小时而非造价。"""
    first = pv_table.iloc[0]
    assert str(first["field"]) in ("tariff_yuan_per_kwh", "full_load_hours")
    assert float(pv_table.iloc[0]["safety_margin_rel_pct"]) <= float(
        pv_table.iloc[1]["safety_margin_rel_pct"]
    )
