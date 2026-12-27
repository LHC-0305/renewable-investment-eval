#!/usr/bin/env python3
"""Export benchmark PNGs, JSON and Markdown, or verify offline consistency via --check.

Usage:
    python scripts/export_readme_figures.py           # recompute and write all benchmark artifacts
    python scripts/export_readme_figures.py --check   # verify README/JSON/MD/PNGs match live computation
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg", force=True)
from matplotlib import pyplot as plt  # noqa: E402

from renew_eval.benchmark import run_full_benchmark  # noqa: E402
from renew_eval.plots import PNG_METADATA, render_all_figures  # noqa: E402

DOCS_DIR = ROOT / "docs"
IMAGES_DIR = DOCS_DIR / "images"
JSON_PATH = DOCS_DIR / "benchmark_results.json"
MD_PATH = DOCS_DIR / "benchmarks.md"
README_PATH = ROOT / "README.md"


def _json_payload(bm: dict) -> dict:
    """JSON-serializable deterministic payload stored on disk."""
    return {
        "raw": bm["raw"],
        "formatted": bm["formatted"],
        "check_strings": bm["check_strings"],
        "png_files": bm["png_files"],
        "tables": bm["tables"],
    }


def export() -> int:
    """Run live benchmark, write 4 PNGs, benchmark_results.json and benchmarks.md."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    bm = run_full_benchmark()
    figs = render_all_figures(*bm["artifacts"])
    try:
        for fname, fig in figs.items():
            fig.savefig(
                IMAGES_DIR / fname,
                format="png",
                dpi=160,
                metadata=PNG_METADATA,
                bbox_inches="tight",
                pad_inches=0.16,
            )
    finally:
        for fig in figs.values():
            plt.close(fig)

    payload = _json_payload(bm)
    JSON_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    MD_PATH.write_text(bm["benchmarks_md"], encoding="utf-8", newline="\n")

    print(
        f"[OK] 已导出 4 张中文基准图至 {IMAGES_DIR.relative_to(ROOT)}、benchmark_results.json 与 benchmarks.md"
    )
    if not README_PATH.exists():
        print("[INFO] README.md 尚未生成；生成后请运行 --check 确认一致性。")
        return 0
    return _check_against(bm)


def _deep_close(a, b, rel_tol: float = 1e-10, abs_tol: float = 1e-6) -> bool:
    """Cross-platform comparison: exact for strings/lists/keys (so all 54 check_strings stay exact),
    tight math.isclose for raw floats to absorb last-ULP BLAS differences across Windows/Linux."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if a is None or b is None:
            return a is b
        return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_deep_close(a[k], b[k], rel_tol, abs_tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(
            _deep_close(x, y, rel_tol, abs_tol) for x, y in zip(a, b, strict=True)
        )
    return a == b


def _check_against(bm: dict) -> int:
    problems: list[str] = []
    if not JSON_PATH.exists():
        problems.append("缺少 docs/benchmark_results.json")
    else:
        saved = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        expected = json.loads(json.dumps(_json_payload(bm), ensure_ascii=False))
        if not _deep_close(saved, expected):
            # Pinpoint first differing top-level key for actionable debugging
            diff_keys = [k for k in expected if saved.get(k) != expected.get(k)]
            problems.append(
                f"benchmark_results.json 与实跑不一致（差异字段：{diff_keys}），请运行 python scripts/export_readme_figures.py"
            )

    if not MD_PATH.exists():
        problems.append("缺少 docs/benchmarks.md")
    elif MD_PATH.read_text(encoding="utf-8") != bm["benchmarks_md"]:
        problems.append("docs/benchmarks.md 与实跑结果不一致，请重新导出")

    for fname in bm["png_files"]:
        p = IMAGES_DIR / fname
        if not p.exists():
            problems.append(f"缺少图片文件：docs/images/{fname}")
        else:
            raw = p.read_bytes()
            if len(raw) < 30_000 or not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                problems.append(f"图片文件无效或过小：docs/images/{fname}（{len(raw)} 字节）")

    if not README_PATH.exists():
        problems.append("缺少 README.md")
    else:
        readme = README_PATH.read_text(encoding="utf-8")
        missing = [s for s in bm["check_strings"] if s not in readme]
        if missing:
            problems.append(f"README.md 中有 {len(missing)} 处基准字符串未同步（示例：{missing[0][:90]}）")
        for cmd in ("pip install -r requirements.txt", "streamlit run app.py", "pytest"):
            if cmd not in readme:
                problems.append(f"README.md 缺少运行/测试命令：{cmd}")
        if "__TEST_COUNT__" in readme:
            problems.append("README.md 中仍存在未替换的 __TEST_COUNT__ 占位符")

    if problems:
        print("[FAIL] 一致性离线核验未通过：")
        for item in problems:
            print(f"  - {item}")
        return 1

    n_strings = len(bm["check_strings"])
    print(
        f"[OK] benchmark_results.json、4 张 PNG、benchmarks.md 与 README 中 {n_strings} 个基准校验项完全一致。"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="导出项目 5 基准图与基准快照，或执行离线一致性核验")
    parser.add_argument(
        "--check", action="store_true", help="只读核验模式：不重写任何文件，失败返回非零退出码"
    )
    args = parser.parse_args()

    if args.check:
        bm = run_full_benchmark()
        return _check_against(bm)
    return export()


if __name__ == "__main__":
    raise SystemExit(main())
