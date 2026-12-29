"""vector_irr P5 向量化 IRR（Horner + Descartes 多根守卫）性能与正确性基准。"""

from __future__ import annotations  # noqa: E402

import argparse
import json
import math
import os
import platform
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

JSON_PATH = ROOT / "docs" / "vector_irr_benchmark_results.json"
PNG_PATH = ROOT / "docs" / "images" / "vector_irr_performance.png"
README_PATH = ROOT / "README.md"
START_MARK = "<!-- VECTOR_IRR_BENCHMARK_SECTION_START -->"
END_MARK = "<!-- VECTOR_IRR_BENCHMARK_SECTION_END -->"


def _clean(obj: Any) -> Any:
    """递归转换 numpy/pandas 标量与数组为原生 JSON 类型。"""
    import numpy as np
    import pandas as pd

    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return _clean(obj.to_dict(orient="records"))
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


def _pick_cjk_font() -> str:
    """选择可用中文字体名用于 matplotlib 局部 rc_context。"""
    from matplotlib import font_manager

    candidates = [
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans CJK TC",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "SimHei",
        "PingFang SC",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return "DejaVu Sans"


def _env_info() -> dict[str, Any]:
    """采集基准实测环境信息（核数、版本、线程设置与时间点），保证数字可审计。"""
    import numpy as np

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "numpy": np.__version__,
        "measured_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
        "thread_env": {
            k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
        },
    }
    try:
        import numba

        info["numba"] = numba.__version__
    except ImportError:
        info["numba"] = None
    return info


def _time_repeats(fn, repeats: int = 3) -> list[float]:
    """重复计时 repeats 次返回每次墙钟秒数列表（调用方先 warmup）。"""
    import time

    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def _median(xs: list[float]) -> float:
    """返回列表中位数。"""
    return float(statistics.median(xs))


def _upsert_readme(text: str, block: str) -> str:
    """幂等替换或追加 README 中的 vector_irr 基准区块（保持 LF 换行）。"""
    text = text.replace("\r\n", "\n")
    if START_MARK in text and END_MARK in text:
        i = text.index(START_MARK)
        j = text.index(END_MARK) + len(END_MARK)
        return text[:i] + block + text[j:]
    return text.rstrip() + "\n\n" + block + "\n"


def _write_json_png_readme(res: dict[str, Any], render_png_fn, render_section_fn) -> None:
    """写出 JSON、中文 PNG 与 README 对应区块（统一 LF）。"""
    import matplotlib

    matplotlib.use("Agg")
    res = _clean(res)
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(
        json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    render_png_fn(res)
    README_PATH.write_text(
        _upsert_readme(README_PATH.read_text(encoding="utf-8"), render_section_fn(res)),
        encoding="utf-8",
        newline="\n",
    )


def _check_common(render_section_fn) -> list[str]:
    """纯标准库离线核验公共部分：文件齐全、JSON 有限性、README 区块与重渲染一致、PNG 非空。"""
    errs: list[str] = []
    for p in (JSON_PATH, README_PATH, PNG_PATH):
        if not p.exists():
            errs.append(f"缺少文件：{p.relative_to(ROOT)}")
    if errs:
        return errs
    res = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    rm = README_PATH.read_text(encoding="utf-8")
    if START_MARK not in rm or END_MARK not in rm:
        errs.append("README 缺少 VECTOR_IRR_BENCHMARK 区块标记")
    else:
        i = rm.index(START_MARK)
        j = rm.index(END_MARK) + len(END_MARK)
        if rm[i:j] != render_section_fn(res):
            errs.append("README vector_irr 基准区块与 JSON 重渲染结果不一致")
    if PNG_PATH.stat().st_size < 10_000:
        errs.append(f"PNG 文件过小（{PNG_PATH.stat().st_size} 字节）")
    return errs


_LEGACY_IRR_SRC = 'def irr_vectorized(cfs: np.ndarray) -> np.ndarray:\n    """Vectorized IRR solver for a 2D array of cash flows with shape (n_samples, T+1).\n\n    Rows failing positive-investment preconditions (CF0 < 0, sum(CF) > 0) or lacking a\n    negative NPV at very high discount rate return NaN. Bisection runs 60 iterations\n    simultaneously on all samples (interval width < 1024 / 2^60).\n    """\n    arr = np.asarray(cfs, dtype=np.float64)\n    if arr.ndim != 2 or arr.shape[1] < 2:\n        raise ValueError("向量化 IRR 输入必须是二维数组 (n_samples, T+1) 且 T ≥ 1")\n    s = arr.shape[0]\n    t = np.arange(arr.shape[1], dtype=np.float64)[None, :]\n\n    def _npv_rows(r_vec: np.ndarray) -> np.ndarray:\n        disc = np.power(1.0 + r_vec[:, None], t)\n        return np.sum(arr / disc, axis=1)\n\n    valid = (arr[:, 0] < 0.0) & (np.sum(arr, axis=1) > 0.0) & (np.sum(arr[:, 1:], axis=1) > 0.0)\n    lo = np.zeros(s, dtype=np.float64)\n    hi = np.ones(s, dtype=np.float64)\n    for _ in range(12):\n        need = valid & (_npv_rows(hi) >= 0.0) & (hi < 4096.0)\n        hi = np.where(need, np.minimum(hi * 2.0, 4096.0), hi)\n    valid &= _npv_rows(hi) < 0.0\n\n    for _ in range(60):\n        mid = 0.5 * (lo + hi)\n        pos = _npv_rows(mid) > 0.0\n        lo = np.where(valid & pos, mid, lo)\n        hi = np.where(valid & ~pos, mid, hi)\n    return np.where(valid, 0.5 * (lo + hi), np.nan)'

from renew_eval.metrics import irr_bisect, irr_vectorized, npv  # noqa: E402


def _make_legacy_vec():
    """在独立命名空间加载旧版 irr_vectorized（不依赖 git，可随源码 zip 分发）。"""
    ns = {"np": __import__("numpy")}
    exec(_LEGACY_IRR_SRC, ns)
    return ns["irr_vectorized"]


def _build_triple_root_family(n_target: int = 400) -> Any:
    """构造已知 3 个正实根（对应 x=1/(1+r) 在 (0.05,0.9)）的现金流族，过滤前置条件。"""
    import numpy as np

    rng = np.random.default_rng(7)
    rows = []
    attempts = 0
    while len(rows) < n_target and attempts < 10000:
        attempts += 1
        xs = np.sort(rng.uniform(0.05, 0.9, size=3))
        s1 = float(np.sum(xs))
        s2 = float(xs[0] * xs[1] + xs[0] * xs[2] + xs[1] * xs[2])
        p3 = float(np.prod(xs))
        a = 1000.0
        cf = np.array([-a * p3, a * s2, -a * s1, a], dtype=np.float64)
        if cf.sum() > 0.0 and cf[1:].sum() > 0.0:
            rows.append(cf)
    return np.asarray(rows, dtype=np.float64)


def _run_bench() -> dict[str, Any]:
    """实测 20k 常规现金流 IRR 向量化提速与三正根族多根守卫准确率。"""
    import numpy as np

    legacy_vec = _make_legacy_vec()
    rng = np.random.default_rng(202604)
    n = 20000
    # Conventional renewable project CFs: CF0=-1, inflows around 0.12~0.18 for 25 years
    inflows = rng.uniform(0.11, 0.20, size=(n, 25))
    cfs = np.hstack([-np.ones((n, 1)), inflows])

    # Warm up
    irr_vectorized(cfs[:2000])
    legacy_vec(cfs[:2000])

    old_s = _time_repeats(lambda: legacy_vec(cfs), 3)
    new_s = _time_repeats(lambda: irr_vectorized(cfs), 3)
    vo, vn = legacy_vec(cfs), irr_vectorized(cfs)
    both_fin = np.isfinite(vo) & np.isfinite(vn)
    max_diff_conv = float(np.max(np.abs(vo[both_fin] - vn[both_fin]))) if np.any(both_fin) else 0.0
    nan_mask_equal = bool(np.array_equal(np.isnan(vo), np.isnan(vn)))

    # Triple-root family guard comparison against scalar irr_bisect policy
    fam = _build_triple_root_family(400)
    sc = [irr_bisect(r) for r in fam.tolist()]
    of = legacy_vec(fam)
    nf = irr_vectorized(fam)

    def mism(a_vec):
        cnt = 0
        for a, b in zip(a_vec.tolist(), sc, strict=True):
            isn = math.isnan(a)
            bnone = b is None
            if isn != bnone or (not isn and not bnone and abs(a - b) > 1e-9):
                cnt += 1
        return cnt

    old_mm, new_mm = mism(of), mism(nf)
    sc_none = sum(1 for b in sc if b is None)
    classic = np.array([-80.0, 660.0, -1500.0, 1000.0])
    classic_npv = [float(npv(r, classic)) for r in (0.25, 1.0, 4.0)]

    om, nm = _median(old_s), _median(new_s)
    return {
        "data_label": "20,000 条合成常规现金流（非特定真实项目数据）；三正根现金流为代数精确构造",
        "env": _env_info(),
        "conv_20k": {
            "n_samples": n,
            "periods": 25,
            "legacy_runs_s": old_s,
            "legacy_median_s": om,
            "new_runs_s": new_s,
            "new_median_s": nm,
            "speedup": om / nm,
            "nan_mask_identical": nan_mask_equal,
            "max_root_abs_diff": max_diff_conv,
        },
        "triple_root_guard": {
            "family_size": int(len(fam)),
            "scalar_rejected_count": sc_none,
            "legacy_vs_scalar_mismatch": old_mm,
            "legacy_mismatch_pct": old_mm / len(fam) * 100.0,
            "new_vs_scalar_mismatch": new_mm,
            "classic_stream": [-80.0, 660.0, -1500.0, 1000.0],
            "classic_npv_at_25_100_400_pct": classic_npv,
            "classic_scalar_irr": None,
            "classic_legacy_vec_irr": float(legacy_vec(classic[None, :])[0]),
            "classic_new_vec_is_nan": bool(math.isnan(float(irr_vectorized(classic[None, :])[0]))),
        },
    }


def _render_section(res: dict[str, Any]) -> str:
    """渲染 P5 README vector_irr 区块。"""
    c = res["conv_20k"]
    t = res["triple_root_guard"]
    lines = [
        START_MARK,
        "## 向量化 IRR 数值稳定性与性能基准：Horner 求值与多根守卫",
        "",
        f"> **口径声明**：{res['data_label']}。基准环境：{res['env']['logical_cpus']} 逻辑核、Python {res['env']['python']}、NumPy {res['env']['numpy']}，3 次重复取中位数（原始秒数在 `docs/vector_irr_benchmark_results.json`）。",
        "",
        "### 1. 修复真实数值缺陷：旧向量化版漏掉了标量版的多根拒报守卫",
        "- 标量 `irr_bisect` 对正根不唯一的非常规现金流会拒报 `None`，但旧 `irr_vectorized` 只在固定区间二分，**完全没有交叉数检查**。",
        f"- **铁证 1（精确三正根现金流）**：`[-80, 660, -1500, 1000]` 的 NPV 在折现率 **25%、100%、400%** 处精确等于 0"
        f"（实算 `{[round(v, 9) for v in t['classic_npv_at_25_100_400_pct']]}`），项目政策下标量 `irr_bisect` 拒报 `None`；"
        f"**旧向量版误报 `{t['classic_legacy_vec_irr']:.4f}`（400%，3 个根中最大的一个）**，新版返回 `NaN` 与标量策略一致（{t['classic_new_vec_is_nan']}）。",
        f"- **铁证 2（三正根随机族 {t['family_size']} 条对照标量 `irr_bisect`）**：标量拒报 {t['scalar_rejected_count']} 条；"
        f"旧向量版与标量判定不一致 **{t['legacy_vs_scalar_mismatch']} / {t['family_size']}（{t['legacy_mismatch_pct']:.2f}%）**；"
        f"新向量版不一致 **{t['new_vs_scalar_mismatch']} / {t['family_size']}（0.0%）**。",
        "",
        "### 2. 不牺牲性能的正确性：Horner 递推 + Descartes 变号数预筛",
        f"- **20,000 条 × 25 期常规现金流 IRR**：旧向量化 **{c['legacy_median_s']:.4f} s** → 新向量化 **{c['new_median_s']:.4f} s**，实测提速 **{c['speedup']:.2f}×**；"
        f"NaN 掩码完全一致（{c['nan_mask_identical']}），共同有限根的 IRR 最大绝对差 **{c['max_root_abs_diff']:.2e}**。",
        "- **算法要点**：用 Descartes 非零变号规则 `< 2` 直接跳过 600 点符号扫描；仅对变号数 `>= 2` 的行逐行精确重放标量版的几何网格交叉检查；"
        "二分内层以 `x = 1/(1+r)` 的 Horner 递推替代 `np.power(1+r, t)` 矩阵幂运算。",
        "",
        "![向量化 IRR 性能基准](docs/images/vector_irr_performance.png)",
        "",
        "```bash",
        "python scripts/export_vector_irr_benchmark.py",
        "python scripts/export_vector_irr_benchmark.py --check",
        "```",
        END_MARK,
    ]
    return "\n".join(lines)


def _render_png(res: dict[str, Any]) -> None:
    """绘制中文双面板图：左为 20k IRR 耗时，右为多根不一致数与三正根 NPV 曲线。"""
    import matplotlib
    import matplotlib.pyplot as plt
    import numpy as np

    font = _pick_cjk_font()
    c, t = res["conv_20k"], res["triple_root_guard"]
    with matplotlib.rc_context(
        {
            "font.sans-serif": [font, "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 130,
        }
    ):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
        b = ax1.bar(
            ["旧 irr_vectorized\n(np.power 二分)", "新 irr_vectorized\n(Horner+多根守卫)"],
            [c["legacy_median_s"], c["new_median_s"]],
            color=["#94A3B8", "#2563EB"],
            width=0.5,
        )
        for bar in b:
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{bar.get_height():.4f}s",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )
        ax1.set_ylim(0, c["legacy_median_s"] * 1.3)
        ax1.set_ylabel("20,000 条现金流 IRR 计算耗时（秒）")
        ax1.set_title(
            f"左：20k 常规现金流提速 {c['speedup']:.2f}×（根最大差 {c['max_root_abs_diff']:.1e}）",
            fontsize=10.5,
        )
        ax1.grid(axis="y", alpha=0.25)

        x = np.linspace(0.1, 4.5, 300)
        nvals = [-80 + 660 / (1 + r) - 1500 / (1 + r) ** 2 + 1000 / (1 + r) ** 3 for r in x]
        ax2.plot(
            x * 100,
            nvals,
            color="#1E293B",
            lw=1.8,
            label="NPV(r) = -80 + 660/(1+r) - 1500/(1+r)^2 + 1000/(1+r)^3",
        )
        ax2.axhline(0, color="#64748B", ls="--", lw=1)
        ax2.scatter(
            [25, 100, 400], [0, 0, 0], color="#DC2626", s=60, zorder=5, label="三个精确正根：25%、100%、400%"
        )
        ax2.set_xlabel("折现率 r（%）")
        ax2.set_ylabel("NPV（万元任意单位）")
        ax2.set_title(
            f"右：多根现金流守卫不一致 {t['legacy_vs_scalar_mismatch']}→{t['new_vs_scalar_mismatch']} / {t['family_size']}",
            fontsize=10.5,
        )
        ax2.grid(alpha=0.25)
        ax2.legend(loc="upper right", fontsize=8.5)
        fig.suptitle("P5 向量化 IRR：更快且堵上多根误判漏洞（真实运行结果）", fontsize=12.5)
        fig.tight_layout()
        PNG_PATH.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(PNG_PATH, dpi=130, bbox_inches="tight")
        plt.close(fig)


def check_only() -> list[str]:
    """纯标准库离线一致性检查。"""
    errs = _check_common(_render_section)
    if errs:
        return errs
    res = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    c, t = res["conv_20k"], res["triple_root_guard"]
    if abs(c["legacy_median_s"] / c["new_median_s"] - c["speedup"]) > 1e-9:
        errs.append("speedup 与耗时中位数之比不一致")
    if t["new_vs_scalar_mismatch"] != 0 or t["legacy_vs_scalar_mismatch"] <= t["new_vs_scalar_mismatch"]:
        errs.append("多根守卫对照记录异常")
    if not t["classic_new_vec_is_nan"]:
        errs.append("精确三正根未返回 NaN")
    return errs


def main() -> int:
    """CLI 入口。"""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        errs = check_only()
        for e in errs:
            print("[FAIL]", e)
        if not errs:
            print("[OK] 向量化 IRR 基准 JSON / README / PNG 离线一致性通过。")
        return 1 if errs else 0
    res = _clean(_run_bench())
    _write_json_png_readme(res, _render_png, _render_section)
    errs = check_only()
    for e in errs:
        print("[FAIL]", e)
    if not errs:
        print(
            "[OK] 向量化 IRR 基准已写出：20k 提速",
            round(res["conv_20k"]["speedup"], 2),
            "多根不一致旧/新",
            res["triple_root_guard"]["legacy_vs_scalar_mismatch"],
            res["triple_root_guard"]["new_vs_scalar_mismatch"],
        )
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
