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
