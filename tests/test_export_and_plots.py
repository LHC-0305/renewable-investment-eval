"""Export safety/determinism tests (CSV/Excel/HTML), PNG chunk inspection and plotting font checks."""

from __future__ import annotations

import base64
import html
import io
import json
import re
import struct
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import openpyxl
import pandas as pd
import pytest

from renew_eval.config import DEMO_PARAM_BADGE, FINANCE_BADGE
from renew_eval.metrics import evaluate
from renew_eval.montecarlo import MonteCarloConfig, run_monte_carlo
from renew_eval.plots import PNG_METADATA, render_all_figures
from renew_eval.reporting import (
    build_excel_export,
    build_html_report,
    build_reconciliation_lines,
    to_csv_bytes,
)
from renew_eval.sensitivity import compute_tornado

ROOT = Path(__file__).resolve().parents[1]


def _inspect_png(raw: bytes) -> tuple[list[bytes], list[bytes]]:
    """Walk real PNG chunk headers (length, type, payload, CRC) without scanning compressed IDAT bytes.

    Returns (chunk_types, tEXt_payloads). Guarantees deterministic verification of metadata.
    """
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", "不是合法 PNG 文件头"
    pos = 8
    types: list[bytes] = []
    texts: list[bytes] = []
    while pos < len(raw):
        (length,) = struct.unpack(">I", raw[pos : pos + 4])
        ctype = raw[pos + 4 : pos + 8]
        payload = raw[pos + 8 : pos + 8 + length]
        types.append(ctype)
        if ctype == b"tEXt":
            texts.append(payload)
        pos += 12 + length
        if ctype == b"IEND":
            break
    return types, texts


def test_to_csv_bytes_utf8_bom_roundtrip_and_injection_guard():
    df = pd.DataFrame(
        {
            "名称": ["=1+1", "+SUM(A1:A5)", "-2+3", "@危险", "正常文本甲", "普通说明"],
            "数值": [100, 200, -300, 400, 500, 600],
        }
    )
    raw = to_csv_bytes(df)
    assert raw.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for native Excel Chinese support
    back = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    assert len(back) == len(df)
    assert back["数值"].tolist() == [100, 200, -300, 400, 500, 600]

    decoded_lines = raw.decode("utf-8-sig").splitlines()
    assert decoded_lines[1].startswith("'=1+1,")
    assert decoded_lines[2].startswith("'+SUM")
    assert decoded_lines[3].startswith("'-2+3,")
    assert decoded_lines[4].startswith("'@")
    assert decoded_lines[5].startswith("正常文本甲,")
    # Deterministic bytes for identical input
    assert to_csv_bytes(df) == raw


def test_excel_export_six_sheets_numeric_cells_and_reconciliation(pv_cfg, pv_res, mc_base):
    tor = compute_tornado(pv_cfg)
    xlsx = build_excel_export(pv_res, tor, mc_base, project_title="手算验收测试项目")
    wb = openpyxl.load_workbook(io.BytesIO(xlsx), data_only=True)
    expected_sheets = [
        "核心评价指标",
        "现金流与融资计划表",
        "敏感性分析",
        "蒙特卡洛统计摘要",
        "蒙特卡洛样本明细",
        "参数与口径说明",
    ]
    assert wb.sheetnames == expected_sheets
    for name in wb.sheetnames:
        ws = wb[name]
        assert len(name) <= 31
        assert ws.freeze_panes == "A2", f"{name} 未冻结首行"
        assert all(d.width >= 11 for d in ws.column_dimensions.values() if d.width is not None)

    # 1) Core metrics sheet keeps numeric values numeric (not stringified)
    ws1 = wb["核心评价指标"]
    found_npv = False
    for row in ws1.iter_rows(min_row=2, values_only=True):
        if row[0] == "全投资 NPV":
            assert isinstance(row[1], (int, float)) and not isinstance(row[1], bool)
            assert row[1] == pytest.approx(round(pv_res.metrics["project_npv_wan"], 4), abs=1e-9)
            found_npv = True
    assert found_npv

    # 2) Cashflow & debt sheet reconciles undiscounted sums
    ws2 = wb["现金流与融资计划表"]
    headers = [c.value for c in ws2[1]]
    assert "全投资净现金流(元)" in headers and "资本金净现金流(元)" in headers
    i_p = headers.index("全投资净现金流(元)")
    i_e = headers.index("资本金净现金流(元)")
    rows2 = list(ws2.iter_rows(min_row=2, values_only=True))
    assert len(rows2) == pv_cfg.life_years + 1
    sum_p = sum(float(r[i_p]) for r in rows2 if r[i_p] is not None)
    sum_e = sum(float(r[i_e]) for r in rows2 if r[i_e] is not None)
    assert sum_e == pytest.approx(sum_p - pv_res.metrics["total_interest_wan"] * 1e4, abs=1e-3)

    # 3) MC sample sheet row count matches N
    assert wb["蒙特卡洛样本明细"].max_row == mc_base.mc_cfg.n_samples + 1

    # 4) Parameter & provenance sheet carries badges and custom title
    all_text = " ".join(
        str(cell)
        for row in wb["参数与口径说明"].iter_rows(values_only=True)
        for cell in row
        if cell is not None
    )
    assert DEMO_PARAM_BADGE in all_text and FINANCE_BADGE in all_text and "手算验收测试项目" in all_text


def test_html_report_xss_safe_embedded_png_and_byte_identical(pv_res, mc_base):
    tor = compute_tornado(pv_res.cfg)
    n_before_figs = set(plt.get_fignums())

    h1 = build_html_report(pv_res, tor, mc_base, project_title="50MW光伏投资评价演示")
    h2 = build_html_report(pv_res, tor, mc_base, project_title="50MW光伏投资评价演示")
    assert h1 == h2, "相同输入两次生成的 HTML 报告必须字节级完全一致（无时间戳/随机 ID）"

    # No matplotlib figure memory leak: all figures closed in finally blocks
    assert set(plt.get_fignums()) == n_before_figs

    text = h1.decode("utf-8")
    assert text.lstrip().startswith("<!DOCTYPE html>")
    assert text.count("data:image/png;base64,") == 4

    b64s = re.findall(r"data:image/png;base64,([A-Za-z0-9+/=]+)", text)
    assert len(b64s) == 4
    for b64 in b64s:
        png_bytes = base64.b64decode(b64)
        types, texts = _inspect_png(png_bytes)
        assert b"IEND" in types and b"IDAT" in types
        assert b"tIME" not in types, "PNG 不得包含 tIME 时间戳数据块"
        assert any(b"renewable-investment-eval" in t for t in texts)

    # Reconciliation numbers embedded in HTML come from the exact same generator strings
    mc_small = run_monte_carlo(pv_res.cfg, MonteCarloConfig(n_samples=200, seed=42))
    tor_small = compute_tornado(pv_res.cfg)
    hs = build_html_report(pv_res, tor_small, mc_small).decode("utf-8")
    for line in build_reconciliation_lines(pv_res, mc_small).values():
        assert html.escape(line) in hs

    # XSS injection in project title is neutralized by html.escape
    evil = '</title><script>alert("xss")</script><img src=x onerror="alert(1)">'
    hx = build_html_report(pv_res, tor, mc_base, project_title=evil).decode("utf-8")
    assert "<script>" not in hx and 'onerror="alert(1)"' not in hx and "</title><script>" not in hx
    assert "&lt;script&gt;" in hx


def test_committed_pngs_and_benchmark_json_provenance():
    doc = json.loads((ROOT / "docs" / "benchmark_results.json").read_text(encoding="utf-8"))
    assert len(doc["png_files"]) == 4
    assert doc["raw"]["presets"][0]["metrics"]["project_npv_wan"] == pytest.approx(5887.7562, abs=1e-4)
    for fn in doc["png_files"]:
        p = ROOT / "docs" / "images" / fn
        assert p.exists() and p.stat().st_size > 30_000
        types, texts = _inspect_png(p.read_bytes())
        assert b"IEND" in types and b"tIME" not in types
        assert any(b"renewable-investment-eval" in t for t in texts)
    assert "示例测算参数" in (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")


def test_plots_render_zero_missing_glyphs_for_pv_bess_and_zero_debt(pv_cfg, stress_cfg, bess_cfg):
    cases = [
        (pv_cfg, MonteCarloConfig(n_samples=250, seed=1)),
        (stress_cfg, MonteCarloConfig(n_samples=250, seed=1)),
        (bess_cfg, MonteCarloConfig(n_samples=250, seed=1)),
        (pv_cfg.with_updates(debt_ratio=0.0), MonteCarloConfig(n_samples=250, seed=1)),  # 全资本金分支
    ]
    expected_keys = [
        "01_cashflow_overview.png",
        "02_financing_dscr.png",
        "03_sensitivity_tornado.png",
        "04_monte_carlo_distribution.png",
    ]
    baseline_figs = set(plt.get_fignums())
    for cfg, mc_cfg in cases:
        res = evaluate(cfg)
        tor = compute_tornado(cfg)
        mc_res = run_monte_carlo(cfg, mc_cfg)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            figs = render_all_figures(res, tor, mc_res)
            try:
                for name in expected_keys:
                    buf = io.BytesIO()
                    figs[name].savefig(buf, format="png", dpi=100, metadata=PNG_METADATA)
                    types, _ = _inspect_png(buf.getvalue())
                    assert b"IEND" in types and buf.tell() > 20_000
            finally:
                for f in figs.values():
                    plt.close(f)
        missing = [
            str(w.message) for w in caught if "Glyph" in str(w.message) and "missing" in str(w.message)
        ]
        assert not missing, f"{cfg.asset_type} 图表出现字体缺字警告：{missing}"
    assert set(plt.get_fignums()) == baseline_figs
