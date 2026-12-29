"""P5 vector_irr 向量化 IRR 多根守卫与标量一致测试。"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from renew_eval.metrics import irr_bisect, irr_vectorized, npv  # noqa: E402


def test_exact_triple_root_matches_scalar_guard():
    """精确三正根现金流 [-80,660,-1500,1000] 在 25%/100%/400% NPV 为 0，向量版与标量版同拒报 NaN。"""
    cf = [-80.0, 660.0, -1500.0, 1000.0]
    for r in (0.25, 1.0, 4.0):
        assert npv(r, cf) == pytest.approx(0.0, abs=1e-9)
    assert irr_bisect(cf) is None
    out = irr_vectorized(np.array([cf, cf]))
    assert np.all(np.isnan(out))


def test_triple_root_family_matches_scalar_irr_bisect():
    """随机三正根族向量版分类与标量 irr_bisect 100% 一致（误判数远少于旧版逻辑）。"""
    rng = np.random.default_rng(7)
    rows = []
    while len(rows) < 120:
        xs = np.sort(rng.uniform(0.05, 0.9, size=3))
        s1 = float(np.sum(xs))
        s2 = float(xs[0] * xs[1] + xs[0] * xs[2] + xs[1] * xs[2])
        p3 = float(np.prod(xs))
        cf = np.array([-1000.0 * p3, 1000.0 * s2, -1000.0 * s1, 1000.0])
        if cf.sum() > 0 and cf[1:].sum() > 0:
            rows.append(cf)
    mat = np.asarray(rows)
    out = irr_vectorized(mat)
    for a, r in zip(out.tolist(), mat.tolist(), strict=True):
        b = irr_bisect(r)
        if b is None:
            assert math.isnan(a)
        else:
            assert math.isfinite(a) and abs(a - b) < 1e-9


def test_irr_vectorized_invalid_shape_and_nonconventional():
    """非二维或列数小于 2 抛 ValueError；非正投资现金流返回 NaN。"""
    with pytest.raises(ValueError):
        irr_vectorized(np.array([1.0, 2.0]))
    bad = irr_vectorized(np.array([[100.0, -50.0], [-100.0, 20.0]]))
    assert np.all(np.isnan(bad))


def test_vector_irr_benchmark_offline_check():
    """export_vector_irr_benchmark.py --check 离线返回码 0。"""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/export_vector_irr_benchmark.py"), "--check"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
