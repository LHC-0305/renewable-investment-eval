"""Hard-rule consistency tests: core/UI separation, dependency honesty, docstrings and README benchmark lock."""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TEST_COUNT = 146


class _MiniToml:
    """仅解析本项目 pyproject.toml 所需 [project] 字段的最小 TOML 读取器（供 Python 3.10 回退使用）。"""

    @staticmethod
    def loads(text: str) -> dict:
        m = re.search(r"(?ms)^dependencies\s*=\s*\[(.*?)\]", text)
        deps = re.findall(r'"([^"]+)"', m.group(1)) if m else []
        v = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
        rp = re.search(r'^requires-python\s*=\s*"([^"]+)"', text, re.M)
        return {
            "project": {
                "dependencies": deps,
                "version": v.group(1) if v else "",
                "requires-python": rp.group(1) if rp else "",
            }
        }


try:
    import tomllib  # Python >= 3.11 标准库
except ModuleNotFoundError:  # Python 3.10 纯标准库回退（无需额外安装 tomli 包）
    tomllib = _MiniToml()  # type: ignore[assignment]


def _deep_close(a, b, rel_tol: float = 1e-10, abs_tol: float = 1e-6) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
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


def _norm_dep(s: str) -> str:
    return re.split(r"[><=~!\[]", s, maxsplit=1)[0].strip().lower().replace("-", "_")


def test_python310_toml_fallback_parser_matches_pyproject():
    txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    parsed = _MiniToml.loads(txt)
    assert parsed["project"]["version"] == "1.0.0"
    assert len(parsed["project"]["dependencies"]) == 6
    assert parsed["project"]["requires-python"] == ">=3.10"
    if sys.version_info >= (3, 11):
        import tomllib as std_tomllib

        full_proj = std_tomllib.loads(txt)["project"]
        assert parsed["project"] == {k: full_proj[k] for k in ("dependencies", "version", "requires-python")}


def test_core_package_never_imports_streamlit_and_public_docstrings_complete():
    pkg_dir = ROOT / "renew_eval"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) == 10
    missing_docs: list[str] = []
    for p in py_files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        if not ast.get_docstring(tree):
            missing_docs.append(f"{p.name}:<module>")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "streamlit", f"{p.name} 违规 import 了 streamlit"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "streamlit", f"{p.name} 违规 from streamlit import"
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not node.name.startswith("_") and not ast.get_docstring(node):
                    missing_docs.append(f"{p.name}:{node.name}")
    assert not missing_docs, f"公开接口缺少 docstring：{missing_docs}"


def test_declared_dependencies_match_actual_third_party_imports():
    """反向核验：声明的依赖必须与代码真实 import 的第三方包一致（无冗余 scipy、无未声明暗依赖）。"""
    reqs = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#") and not line.startswith("-")
    ]
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    py_deps = proj["project"]["dependencies"]
    assert {_norm_dep(d) for d in reqs} == {_norm_dep(d) for d in py_deps}
    assert proj["project"]["version"] == "1.0.0" and len(py_deps) == 6

    stdlib = sys.stdlib_module_names
    local_pkg = "renew_eval"
    core_third_party: set[str] = set()
    app_third_party: set[str] = set()
    for p in list((ROOT / "renew_eval").glob("*.py")) + [ROOT / "app.py"]:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module.split(".")[0]]
            for m in mods:
                if m not in stdlib and m != local_pkg and not m.startswith("_"):
                    target = core_third_party if p.parent.name == "renew_eval" else app_third_party
                    target.add(m)

    allowed_mapped = {_norm_dep(d) for d in py_deps}
    assert core_third_party <= allowed_mapped, f"核心包使用了未声明依赖：{core_third_party - allowed_mapped}"
    assert core_third_party <= {
        "numpy",
        "pandas",
        "matplotlib",
        "openpyxl",
    }  # 离线渲染/导出允许；UI 库禁止入核心
    assert "streamlit" not in core_third_party and "plotly" not in core_third_party
    assert app_third_party <= allowed_mapped, f"app.py 使用了未声明依赖：{app_third_party - allowed_mapped}"
    assert "openpyxl" in app_third_party or "openpyxl" in core_third_party


def test_readme_locks_all_benchmark_numbers_tables_and_badges():
    from renew_eval.benchmark import run_full_benchmark
    from renew_eval.config import DEMO_PARAM_BADGE, FINANCE_BADGE

    live = run_full_benchmark()
    doc = json.loads((ROOT / "docs" / "benchmark_results.json").read_text(encoding="utf-8"))
    assert _deep_close(doc, {k: live[k] for k in doc.keys()}), "docs/benchmark_results.json 与当前实跑不一致"
    assert (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8") == live["benchmarks_md"]

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "__TEST_COUNT__" not in readme and "__EXPECTED" not in readme
    assert "__" + "TOKEN" not in readme  # generic template residue guard
    for token in ("__TABLE_", "__MM_", "__UTIL_", "__PRESET_PARAMS_", "__RECON_"):
        assert token not in readme, f"README 残留未替换模板占位符：{token}"

    collected = int(os.environ.get("P5_COLLECTED_TEST_COUNT", "0"))
    assert EXPECTED_TEST_COUNT > 100
    assert collected == EXPECTED_TEST_COUNT, (
        f"当前收集到 {collected} 项测试，README 声明 {EXPECTED_TEST_COUNT} 项；请同步更新"
    )
    assert f"{EXPECTED_TEST_COUNT} 项" in readme

    # All 54 benchmark check strings + 6 full tables + 7 reconciliation strings must appear verbatim
    assert len(live["check_strings"]) == 54
    for s in live["check_strings"]:
        assert s in readme, f"README 未同步基准校验串：{s[:80]}"
    for tbl in live["tables"].values():
        assert tbl in readme, "README 缺少完整基准 Markdown 表（含表头）"
    for line in live["formatted"].values():
        assert line in readme, f"README 缺少对账字符串：{line[:60]}"

    # Required commands, images, provenance badges and honest boundary statements
    for cmd in ("pip install -r requirements.txt", "streamlit run app.py", "pytest"):
        assert cmd in readme
    for fn in live["png_files"]:
        assert (ROOT / "docs" / "images" / fn).stat().st_size > 10_000
        assert (
            f"docs/images/{fn}" in readme and (ROOT / "docs" / fn).exists() is False
        )  # lives in docs/images
    assert DEMO_PARAM_BADGE in readme and FINANCE_BADGE in readme
    assert "未在本机" in readme and "Docker" in readme  # Docker 镜像未实测的诚实声明
    assert "税前" in readme and "不计" in readme  # 税务口径边界声明


def test_export_script_offline_check_cli_exit_zero():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_readme_figures.py"), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg"},
    )
    assert res.returncode == 0, f"--check 失败：\n{res.stdout}\n{res.stderr}"
    assert "[OK]" in res.stdout


def test_examples_run_cleanly_from_any_cwd_without_writing_files(tmp_path):
    scripts = sorted((ROOT / "examples").glob("*.py"))
    assert len(scripts) == 2
    for script in scripts:
        work = tmp_path / script.stem
        work.mkdir()
        res = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(work),
            capture_output=True,
            text=True,
            timeout=180,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg"},
        )
        assert res.returncode == 0, f"{script.name} 退出码非 0：\n{res.stdout}\n{res.stderr}"
        assert "Traceback" not in res.stderr
        assert list(work.iterdir()) == [], f"{script.name} 向工作目录写入了未声明文件"


def test_repo_no_secret_files_and_no_local_windows_user_paths():
    forbidden_names = {".env", "secrets.toml"}
    forbidden_suffixes = {".pem", ".key", ".pfx"}
    win_user = re.compile(r"[A-Za-z]:" + chr(92) * 2 + r"Users" + chr(92) * 2)
    posix_user = re.compile(r"/" + "Users" + r"/[A-Za-z0-9_]+/")
    skip_dirs = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
    text_exts = {
        ".py",
        ".md",
        ".toml",
        ".txt",
        ".yml",
        ".yaml",
        ".json",
        ".cfg",
        ".ini",
        ".sh",
        ".bat",
        ".ps1",
    }

    for p in ROOT.rglob("*"):
        if set(p.relative_to(ROOT).parts) & skip_dirs:
            continue
        if not p.is_file():
            continue
        assert p.name not in forbidden_names, f"发现敏感配置文件：{p}"
        assert p.suffix.lower() not in forbidden_suffixes, f"发现密钥文件：{p}"
        if p.suffix.lower() in text_exts or p.name in {
            ".gitignore",
            ".gitattributes",
            "LICENSE",
            "Dockerfile",
        }:
            try:
                txt = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            assert not win_user.search(txt), f"{p.name} 含本机 Windows 用户绝对路径"
            assert not posix_user.search(txt), f"{p.name} 含本机 POSIX 用户绝对路径"
