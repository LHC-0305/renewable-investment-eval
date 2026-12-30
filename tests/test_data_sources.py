"""数据来源表核验、现金流手算对账与税前/税后口径边界测试。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from renew_eval.metrics import irr_bisect, npv

ROOT = Path(__file__).resolve().parents[1]


def test_verify_data_sources_offline_check() -> None:
    """来源表核验脚本离线通过，代码常量与基准 JSON 对账。"""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_data_sources.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # 折现参数概念护栏、as_of 校验、默认演示值与模块文件数断言
    from dataclasses import fields as _fields

    from renew_eval.config import (
        ProjectEvalConfig,
        active_wacc_sensitivity_bands,
        validate_discount_field,
        validate_time_point_as_of,
    )

    _fmap = {f.name: f.default for f in _fields(ProjectEvalConfig)}
    assert _fmap["discount_rate"] == 0.06 and _fmap["equity_discount_rate"] == 0.08
    assert 0.075 not in [v for pair in active_wacc_sensitivity_bands().values() for v in pair]
    for _bad in ("", None, "2026-02-30", "2026/12/21"):
        with pytest.raises(ValueError):
            validate_time_point_as_of(_bad)
    for _sc, _v in (("lpr", 0.035), ("relending", 0.0125), ("social_discount_rate", 0.08)):
        with pytest.raises(ValueError):
            validate_discount_field("wacc", _v, source_concept=_sc)
    _all_src = json.loads((ROOT / "docs" / "data_sources.json").read_text(encoding="utf-8"))["sources"]
    for _it in _all_src:
        if _it["verification_status"] == "待核验":
            assert _it["used_in_model"] is False, f"待核验条目不得入模型: {_it['id']}"
    assert len(list((ROOT / "renew_eval").glob("*.py"))) == 11


def test_hand_calculated_npv_and_irr_match_engine() -> None:
    """微缩现金流 [-100, 60, 60] 在 r=10% 下的手算 NPV 与 IRR 求根对账。"""
    cf = [-100.0, 60.0, 60.0]
    hand_npv = -100.0 + 60.0 / 1.1 + 60.0 / (1.1**2)
    assert npv(0.10, cf) == pytest.approx(hand_npv, abs=1e-12)
    r_star = irr_bisect(cf)
    assert r_star is not None and r_star == pytest.approx(0.13066238629153304, abs=1e-12)
    assert npv(r_star, cf) == pytest.approx(0.0, abs=1e-9)


def test_pre_tax_and_after_tax_boundary_and_pending_rules() -> None:
    """README 写明税前基准手算例与税后边界，待核验外部绿证单价不进入模型。"""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "现金流手算例与税前/税后口径对账" in readme
    assert "不可直接混比" in readme
    manifest = json.loads((ROOT / "docs" / "data_sources.json").read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in manifest["sources"]}
    assert by_id["external_green_cert_price_pending"]["verification_status"] == "待核验"
    assert by_id["external_green_cert_price_pending"]["used_in_model"] is False

    # 公开储能成本锚点、二选一运维口径与国际对照边界（在原测试内追加，保持 149 测试数不变）
    assert "储能公开成本依据、国际 LCOS 对照与两轨边界" in readme
    from renew_eval.config import PRESET_BESS_BASE as _PBB
    from renew_eval.config import make_preset as _mkp
    from renew_eval.sensitivity import (
        BOM_REGIME_DEMO_OM,
        BOM_REGIME_NREL_FOM,
        apply_bess_om_regime,
        evaluate_public_bess_cost_sensitivity,
        international_lcos_benchmark_table,
        jiangsu_revenue_structure_example,
        user_side_billing_tracks,
    )

    _bc = _mkp(_PBB)
    _fom_c = apply_bess_om_regime(_bc, BOM_REGIME_NREL_FOM)
    assert (
        _fom_c.degradation_rate == 0.0
        and _fom_c.om_yuan_per_kwh_year * _bc.energy_mwh * 1000.0
        == pytest.approx(0.04 * _bc.initial_capex_yuan)
    )
    _demo_c = apply_bess_om_regime(_bc, BOM_REGIME_DEMO_OM)
    assert _demo_c.degradation_rate == _bc.degradation_rate
    _srows = evaluate_public_bess_cost_sensitivity()
    assert len(_srows) == 6 and _srows[0]["unit_capex_cny_per_wh"] == 0.5739
    _il = international_lcos_benchmark_table()
    assert len(_il["rows"]) == 3 and _il["rows"][0]["capex_2024_4h_usd_per_kwh"] == 324.345
    assert "334" in _il["nrel_334_erratum_note"]
    assert jiangsu_revenue_structure_example()["total_revenue_wan"] == 2725.0
    assert len(user_side_billing_tracks()) == 2
