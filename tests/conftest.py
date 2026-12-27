"""Shared fixtures, Agg matplotlib setup and bounded BLAS thread pools for clean environments."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "2")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg", force=True)

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:  # threadpoolctl is optional in clean release venvs
    from threadpoolctl import threadpool_limits  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover

    @contextmanager
    def threadpool_limits(limits: int = 2, **_kwargs):
        """No-op context when threadpoolctl is not installed (threads already bounded via env)."""
        yield


from renew_eval.benchmark import run_full_benchmark  # noqa: E402
from renew_eval.config import (  # noqa: E402
    PRESET_BESS_BASE,
    PRESET_PV_BASE,
    PRESET_PV_STRESS,
    MonteCarloConfig,
    ProjectEvalConfig,
    make_preset,
)
from renew_eval.metrics import EvalResult, evaluate  # noqa: E402
from renew_eval.montecarlo import MonteCarloResult, run_monte_carlo  # noqa: E402


@pytest.fixture(scope="session")
def pv_cfg() -> ProjectEvalConfig:
    """光伏标准基准（示例参数）：50 MW, 1250 h, 0.32 元/kWh, 3.20 元/W。"""
    return make_preset(PRESET_PV_BASE)


@pytest.fixture(scope="session")
def bess_cfg() -> ProjectEvalConfig:
    """工商业储能基准（示例参数）：10 MW / 20 MWh, 谷充 0.30 / 替代峰购 1.05 元/kWh。"""
    return make_preset(PRESET_BESS_BASE)


@pytest.fixture(scope="session")
def stress_cfg() -> ProjectEvalConfig:
    """光伏压力情景（示例参数）：0.24 元/kWh, 3.50 元/W, 1180 h。"""
    return make_preset(PRESET_PV_STRESS)


@pytest.fixture(scope="session")
def pv_res(pv_cfg: ProjectEvalConfig) -> EvalResult:
    with threadpool_limits(limits=2):
        return evaluate(pv_cfg)


@pytest.fixture(scope="session")
def bess_res(bess_cfg: ProjectEvalConfig) -> EvalResult:
    with threadpool_limits(limits=2):
        return evaluate(bess_cfg)


@pytest.fixture(scope="session")
def mc_base(pv_cfg: ProjectEvalConfig) -> MonteCarloResult:
    """光伏基准默认蒙特卡洛（三角分布，N=2000，seed=42）。"""
    with threadpool_limits(limits=2):
        return run_monte_carlo(pv_cfg, MonteCarloConfig(n_samples=2000, seed=42))


@pytest.fixture(scope="session")
def bench() -> dict:
    """全量基准计算结果（供 README 一致性与交叉测试共享，避免重复运行）。"""
    with threadpool_limits(limits=2):
        return run_full_benchmark()


def pytest_collection_modifyitems(config, items):
    """Expose collected test item count in-process so README consistency test can self-verify."""
    os.environ["P5_COLLECTED_TEST_COUNT"] = str(len(items))
