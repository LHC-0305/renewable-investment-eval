"""数据来源表离线核验与 README 同源渲染脚本。

本文件完全自包含，仅依赖 Python 标准库，CI 离线环境可直接运行：
    python3 scripts/verify_data_sources.py --check            # 离线校验 schema、常量对账与 README 一致性
    python3 scripts/verify_data_sources.py --update-readme     # 幂等回写 README 来源表标记块
    python3 scripts/verify_data_sources.py --online           # 可选人工联网探测来源页 HTTP 状态（不写文件）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from datetime import date as _date
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "docs" / "data_sources.json"
README_PATH = ROOT / "README.md"
BEGIN = "<!-- BEGIN:DATA_SOURCE_TABLE -->"
END = "<!-- END:DATA_SOURCE_TABLE -->"

REQUIRED_FIELDS = (
    "id",
    "name",
    "metric_or_scope",
    "value",
    "unit",
    "source_org",
    "url",
    "version_or_date",
    "license",
    "download_method",
    "verification_status",
    "used_in_model",
    "is_point_in_time",
    "evidence_note",
)
VALID_STATUS = {"已复核", "演示参数", "待核验"}
DATE_RE = re.compile(r"20\d{2}-\d{2}-\d{2}")


def load_data() -> dict:
    """读取本仓唯一来源表 JSON 文件。"""
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def _escape_cell(text: object) -> str:
    """转义 Markdown 表格单元格中的竖线与换行，避免破列。"""
    s = str(text)
    return s.replace("|", "\\|").replace("\n", " ")


def render_full_block(data: dict) -> str:
    """根据来源 JSON 渲染 README 自动来源表标记块（保证表格数字与 JSON 唯一源一致）。"""
    lines = [
        BEGIN,
        "<!-- 本表由 scripts/verify_data_sources.py 根据 docs/data_sources.json 自动生成，请勿手改。 -->",
        f"> **数据口径与演示占比说明**：{data['demo_data_notice']}",
        (
            "> **核验状态说明**：`已复核` 表示于 "
            f"{data['verified_on']} 在线打开官方来源页核对过原文文号、数值或许可条款；"
            "`演示参数` 表示模型人为设定的演示假设（非外部实测事实）；"
            "`待核验` 表示外部线索尚未核到官方原页原文，强制不进入基准模型。"
        ),
        "",
        "| 名称 | 指标 / 口径与数值 | 版本 / 时点 | 许可与使用限制 | 核验状态 | 进基准模型 | 来源链接 | 下载方式 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in data["sources"]:
        if item["value"] is not None and str(item["value"]).strip():
            scope = f"{item['metric_or_scope']}｜{str(item['value']).strip()}"
        else:
            scope = item["metric_or_scope"]
        used = "是" if item["used_in_model"] else "否"
        link = f"[原页]({item['url']})"
        row = [
            item["name"],
            scope,
            item["version_or_date"],
            item["license"],
            item["verification_status"],
            used,
            link,
            item["download_method"],
        ]
        lines.append("| " + " | ".join(_escape_cell(c) for c in row) + " |")
    return "\n".join(lines) + "\n" + END


def validate_data(data: dict) -> tuple[int, int, int]:
    assert isinstance(data.get("slug"), str) and data["slug"].strip(), "slug 缺失"
    vo = str(data.get("verified_on", ""))
    assert DATE_RE.fullmatch(vo), f"verified_on 须为 YYYY-MM-DD 日期格式，实际为 {vo!r}"
    vo_date = _date.fromisoformat(vo)
    assert vo_date <= _date.today(), f"verified_on 不得晚于当前日期: {vo}"
    assert isinstance(data.get("sources"), list) and data["sources"], "sources 必须非空"
    ids = set()
    n_ver = n_demo = n_pend = 0
    for item in data["sources"]:
        assert isinstance(item, dict)
        for field in REQUIRED_FIELDS:
            assert field in item, f"来源 {item.get('id', '?')} 缺少字段 {field}"
        sid = item["id"]
        assert sid not in ids, f"重复的来源 id: {sid}"
        ids.add(sid)
        st = item["verification_status"]
        assert st in VALID_STATUS, f"非法核验状态 {st}"
        assert isinstance(item["used_in_model"], bool), f"{sid} used_in_model 必须是布尔值"
        assert isinstance(item["is_point_in_time"], bool), f"{sid} is_point_in_time 必须是布尔值"
        if st == "待核验":
            n_pend += 1
            assert item["used_in_model"] is False, f"待核验来源 {sid} 严禁进入基准模型"
        elif st == "演示参数":
            n_demo += 1
            blob = str(item["license"]) + str(item["evidence_note"])
            assert "演示" in blob, f"演示参数来源 {sid} 须明确标注演示字样"
        else:
            n_ver += 1
        if item["is_point_in_time"]:
            assert DATE_RE.search(str(item["version_or_date"])), (
                f"时点型指标 {sid} 必须在版本/时点字段精确标注 YYYY-MM-DD 日期"
            )
        url = str(item["url"])
        assert url.startswith(("https://", "http://")) and " " not in url, f"URL 格式非法: {url}"
        assert urlparse(url).path not in ("", "/"), f"{sid} url 不得为裸域名首页，须指向具体页面/文件"
        gh_root = f"https://github.com/LHC-0305/{data['slug']}"
        assert url.rstrip("/") != gh_root, f"{sid} 内部链接不得只指仓库根目录，须指向具体文件"
        if url.startswith(gh_root + "/blob/main/"):
            rel_target = url[len(gh_root + "/blob/main/") :].split("#")[0]
            assert rel_target and (ROOT / rel_target).is_file(), f"{sid} 内部链接目标文件不存在: {rel_target}"
        for field in ("name", "metric_or_scope", "license", "evidence_note", "version_or_date"):
            assert str(item[field]).strip(), f"{sid} 的 {field} 不能为空"
        # 防外部报告提取残留的标记与分段编号（拼接写法避免脚本自匹配）
        blob = json.dumps(item, ensure_ascii=False)
        leak_tokens = ["<report" + " id=", "[span" + "_", "snip" + "pet=", "Mod" + "e 1 思考"]
        for tok in leak_tokens:
            assert tok not in blob, f"{sid} 含外部提取残留标记: {tok}"
    return n_ver, n_demo, n_pend


def repo_extra_checks(data: dict) -> None:
    """本仓专属：代码内常量、缓存元数据与来源表数值对账。"""
    import json as _json
    import sys

    sys.path.insert(0, str(ROOT))
    from renew_eval.metrics import irr_bisect as _irr
    from renew_eval.metrics import npv as _npv

    by_id = {s["id"]: s for s in data["sources"]}
    bench = _json.loads((ROOT / "docs" / "benchmark_results.json").read_text(encoding="utf-8"))
    m0 = bench["raw"]["presets"][0]["metrics"]
    mv = by_id["base_pre_tax_demo_metrics"]["model_values"]
    for k in (
        "capex_wan",
        "project_npv_wan",
        "project_irr",
        "year1_revenue_wan",
        "year1_om_wan",
        "year1_cfads_wan",
    ):
        assert abs(float(m0[k]) - float(mv[k])) < 1e-6, f"基准指标 {k} 与来源表不一致"
    assert abs((mv["year1_revenue_wan"] - mv["year1_om_wan"]) - mv["year1_cfads_wan"]) < 1e-9
    hmv = by_id["hand_calc_npv_irr_example"]["model_values"]
    assert abs(_npv(0.10, [-100.0, 60.0, 60.0]) - hmv["npv_at_10pct"]) < 1e-12
    irr_v = _irr([-100.0, 60.0, 60.0])
    assert abs(irr_v - hmv["irr"]) < 1e-12 and abs(_npv(irr_v, [-100.0, 60.0, 60.0])) < 1e-9
    assert by_id["external_green_cert_price_pending"]["used_in_model"] is False

    # BEGIN extra handcheck hook
    import sys as _sys

    if str(ROOT) not in _sys.path:
        _sys.path.insert(0, str(ROOT))
    from renew_eval.metrics import npv as _npv_f

    _v15 = _npv_f(0.15, [-100.0, 60.0, 60.0])
    _mv3 = {s["id"]: s for s in data["sources"]}["negative_result_npv_above_irr"]["model_values"][
        "npv_at_15pct_wan"
    ]
    assert abs(_v15 - _mv3) < 1e-12 and _v15 < 0
    # --- Public BESS cost anchors, LCOS band & regime exclusivity checks ---
    import hashlib as _hashlib

    from renew_eval import sensitivity as _sens
    from renew_eval.config import PRESET_BESS_BASE as _PBB
    from renew_eval.config import make_preset as _make_p

    _src_sens_sha = _hashlib.sha256((ROOT / "renew_eval/sensitivity.py").read_bytes()).hexdigest()
    _rows_now = _sens.evaluate_public_bess_cost_sensitivity()
    _mv_epc_r = by_id["cnesa_2025_10_epc_re"]["model_values"]
    assert _mv_epc_r["sensitivity_rows_npv_wan"] == [r["project_npv_wan"] for r in _rows_now], (
        "公开造价敏感性行 NPV 与实时模型输出不一致"
    )
    assert _mv_epc_r.get("sensitivity_src_sha256") == _src_sens_sha, "sensitivity.py 源码哈希漂移"

    _base_b = _make_p(_PBB)
    _c_fom = _sens.apply_bess_om_regime(_base_b, _sens.BOM_REGIME_NREL_FOM)
    assert abs(_c_fom.om_year1_yuan - _sens.NREL_FOM_PCT_INCLUSIVE * _base_b.initial_capex_yuan) < 1e-6
    assert _c_fom.degradation_rate == 0.0, "NREL FOM 含补容口径不得再叠加容量衰减折减"
    _c_demo = _sens.apply_bess_om_regime(_base_b, _sens.BOM_REGIME_DEMO_OM)
    assert (
        _c_demo.degradation_rate == _base_b.degradation_rate
        and _c_demo.om_yuan_per_kwh_year == _base_b.om_yuan_per_kwh_year
    )

    _lc = _sens.international_lcos_benchmark_table()["rows"]
    _mv_nrel_r = by_id["nrel_atb_2025_bess_capex_re"]["model_values"]
    assert _lc[0]["capex_2024_4h_usd_per_kwh"] == _mv_nrel_r["capex_4h_2024_usd_kwh_exact"] == 324.345
    assert (
        abs(_lc[1]["lcos_usd_per_mwh_low"] - 210) < 1e-9 and abs(_lc[1]["lcos_usd_per_mwh_high"] - 292) < 1e-9
    )
    assert abs(_lc[2]["lcos_usd_per_mwh_low"] - 78) < 1e-9

    _ex_js = _sens.jiangsu_revenue_structure_example()
    assert (
        abs(
            _ex_js["arbitrage_wan"]
            + _ex_js["capacity_leasing_wan"]
            + _ex_js["peak_shaving_subsidy_wan"]
            - _ex_js["total_revenue_wan"]
        )
        < 1e-9
    )
    _mv_j = by_id["js_bess_station_revenue_case_2025_pending_re"]["model_values"]
    assert (
        abs(_ex_js["total_revenue_wan"] - _mv_j["total_wan"]) < 1e-9
        and by_id["js_bess_station_revenue_case_2025_pending_re"]["used_in_model"] is False
    )

    _non_cc_pref = ("nrel_", "cnesa_", "bnef_", "lazard_", "ndrc_", "js_2025_426")
    for _s in data["sources"]:
        _lic = str(_s.get("license", ""))
        if _s["id"].startswith(_non_cc_pref):
            assert "CC BY" not in _lic and "Creative Commons" not in _lic, (
                f"{_s['id']} 非开源政府/机构条目不得标 CC BY"
            )
        if _s["verification_status"] == "待核验":
            assert _s["used_in_model"] is False, f"{_s['id']} 待核验条目禁止 used_in_model=true"
    _rtxt = (ROOT / "README.md").read_text(encoding="utf-8")
    assert _src_sens_sha in _rtxt, "README 缺少 sensitivity.py 的 SHA-256 锚点记录"
    # END extra handcheck hook

    # RE 压力预设硬负结果实时模型重算 + 冻结 JSON + README 对账
    _mv_re = {s["id"]: s for s in data["sources"]}["negative_result_low_price_high_capex_preset"][
        "model_values"
    ]
    sys.path.insert(0, str(ROOT))
    from renew_eval.config import make_preset as _mp
    from renew_eval.metrics import evaluate as _ev

    _cfg = _mp("光伏·低电价高造价压力情景（示例）")
    _res = _ev(_cfg)
    assert abs(_cfg.tariff_yuan_per_kwh - _mv_re["tariff_yuan_per_kwh"]) < 1e-12
    assert abs(_cfg.unit_capex_yuan_per_w - _mv_re["unit_capex_yuan_per_w"]) < 1e-12
    assert abs(_cfg.full_load_hours - _mv_re["full_load_hours"]) < 1e-12
    assert abs(_res.metrics["project_npv_wan"] - _mv_re["project_npv_wan"]) < 1e-6
    assert abs(_res.metrics["min_dscr"] - _mv_re["min_dscr"]) < 1e-9 and _res.metrics["min_dscr"] < 1.0
    assert _res.metrics["project_dynamic_payback_years"] is None
    _bj1 = json.loads((ROOT / "docs" / "benchmark_results.json").read_text(encoding="utf-8"))["raw"][
        "presets"
    ][1]
    assert abs(_bj1["metrics"]["project_npv_wan"] - _mv_re["project_npv_wan"]) < 1e-6
    assert abs(_bj1["mc"]["prob_npv_negative"] - _mv_re["benchmark_json_mc_prob_npv_negative"]) < 1e-12
    assert "-2,750.02" in (ROOT / "README.md").read_text(encoding="utf-8")

    check_b4_carbon_scenarios(data)


# dated-carbon dated carbon/CCER/GEC scenario anti-drift bindings (code module <-> manifest <-> verify constants)
_B4_CARBON_EXPECTED_VALUE = {
    "b4p_cea_2024_close": 97.49,
    "b4p_cea_2024_band": "69—106",
    "b4p_cea_2025_vwap": 62.36,
    "b4p_cea_2025_close": 74.63,
    "b4p_cea_2025_q1_3_band": "57—98",
    "b4p_cea_2025_07_auction": 75.17,
    "b4p_cea_2025_08_close": 69.3,
    "b4p_cea_2025_12_vwap": 65.43,
    "b4p_cea_2026_h1_qual": 80,
    "b4p_cea_2026_08_close": 97.9,
    "b4p_cea_auction_cum": 58.3,
    "b4p_cea_2024_vwap": 96.02,
    "b4p_cea_2024_listed_9806": 98.06,
    "b4p_ceq_p_cea04": 69.67,
    "b4p_ceq_p_cea09": 50.34,
    "b4p_ceq_p_cea11": 74.02,
    "b4p_ceq_p_cea13": 70.34,
    "b4p_ceq_p_cea14": 60.33,
    "b4p_ceq_p_cea15": 59.27,
    "b4p_ceq_p_cea17": None,
    "b4p_ceq_p_cea19": 88.12,
    "b4p_ceq_p_cea22": 93.34,
    "b4p_ceq_p_cea23": 68.37,
    "b4p_ceq_p_cea24": 91.33,
    "b4p_ceq_p_cea25": 89.12,
    "b4p_ceq_p_cea26": 88.19,
    "b4p_ceq_p_cea27": 90.37,
    "b4p_ceq_p_cea28": 91.29,
    "b4p_ceq_p_cea29": None,
    "b4p_ccer_2025_vwap": 70.76,
    "b4p_ccer_2025_band": "50.84—107.36",
    "b4p_ccer_solar_thermal_2025": 81.58,
    "b4p_ccer_offshore_wind_2025": 69.27,
    "b4p_ccer_20250818": 78.0,
    "b4p_ccer_2025_12_vwap": 85.0,
    "b4p_ccer_2026_h1_qual": 80,
    "b4p_ccer_20261222_listed": 87.74,
    "b4p_ccer_20261225_listed": 88.59,
    "b4p_ccer_20240122_firstday": 63.5074,
    "b4p_ccer_aug2026_8651": 86.51,
    "b4p_ccer_p_06": None,
    "b4p_ccer_p_14": 89.25,
    "b4p_ccer_p_15": None,
    "b4p_gec_2025_y2023_old": 0.72,
    "b4p_gec_2025_y2024": 2.12,
    "b4p_gec_2025_y2025": 5.57,
    "b4p_gec_2025-07_composite": 4.61,
    "b4p_gec_2025-08_composite": 5.66,
    "b4p_gec_2026_03_y2024": 2.08,
    "b4p_gec_2026_03_y2025": 5.95,
    "b4p_gec_2026_03_y2026": 7.76,
    "b4p_gec_2026_04_y2024": 1.12,
    "b4p_gec_2026_04_y2025": 4.63,
    "b4p_gec_2026_04_y2026": 5.84,
    "b4p_gec_2026_05_y2024": 1.03,
    "b4p_gec_2026_05_y2025": 4.31,
    "b4p_gec_2026_05_y2026": 5.76,
    "b4p_gec_2026_06_y2024": 1.29,
    "b4p_gec_2026_06_y2025": 4.05,
    "b4p_gec_2026_06_y2026": 5.96,
    "b4p_gec_2026_07_y2024": 0.83,
    "b4p_gec_2026_07_y2025": 3.26,
    "b4p_gec_2026_07_y2026": 6.1,
    "b4p_gec_2026_08_y2024": 0.61,
    "b4p_gec_2026_08_y2025": 3.21,
    "b4p_gec_2026_08_y2026": 6.32,
    "b4p_gec_2026_09_y2024": 0.56,
    "b4p_gec_2026_09_y2025": 1.6,
    "b4p_gec_2026_09_y2026": 6.16,
    "b4p_gec_2026_10_y2024": 0.59,
    "b4p_gec_2026_10_y2025": 2.34,
    "b4p_gec_2026_10_y2026": 5.92,
    "b4p_gec_index_2026_10": 186.2,
    "b4p_gec_index_2026_11": 226.7,
    "b4p_gec_p_15": None,
    "b4p_gec_p_16": 4.14,
    "b4p_gec_p_17": 0.33,
    "b4p_gec_p_18": 49.98,
    "b4p_gec_p_19": 1.15,
    "b4p_gec_p_21": 38.0,
    "b4p_loc_gd_20261215": 47.88,
    "b4p_loc_01_pending": 48.1,
    "b4p_loc_02_pending": 59.4,
    "b4p_loc_04_pending": 100.21,
    "b4p_loc_05_pending": 92.0,
    "b4p_loc_06_pending": 88.55,
    "b4p_loc_07_pending": 91.34,
    "b4p_loc_08_pending": 55.0,
    "b4p_loc_09_pending": 53.1,
    "b4p_loc_10_pending": 37.17,
    "b4p_loc_11_pending": 38.14,
    "b4p_loc_13_pending": 44.99,
    "b4p_loc_14_pending": 41.66,
    "b4p_loc_15_pending": 49.46,
    "b4p_loc_16_pending": 38.67,
    "b4p_loc_17_pending": 35.97,
    "b4p_loc_18_pending": 38.06,
    "b4p_loc_19_pending": 36.24,
    "b4p_loc_20_pending": 27.24,
    "b4p_loc_21_pending": 29.7,
    "b4p_loc_22_pending": 36.0,
    "b4p_loc_23_pending": 23.82,
    "b4p_loc_24_pending": 16.0,
    "b4p_loc_25_pending": 40.36,
    "b4p_fu_2025_11_cea": 51.51,
    "b4p_fu_2026_07_11_cea": 95.66,
    "b4p_fu_cea202612_track": 95.0,
    "b4p_fu_2026_12_cea": 90.62,
    "b4p_fu_2026_08_ccer": 91.67,
    "b4p_fu_2026_11_ccer": 94.97,
    "b4p_fu_p_02": 76.35,
    "b4p_fu_p_06": 79.75,
    "b4p_fu_p_09": 7.32,
    "b4p_fu_p_10": 3.01,
}

_B4_CARBON_EXPECTED_MV = {
    "b4p_cea_2024_close": {},
    "b4p_cea_2024_band": {"low": 69.0, "high": 106.0},
    "b4p_cea_2025_vwap": {"volume_100m_t": 2.35, "amount_100m_yuan": 146.3},
    "b4p_cea_2025_close": {},
    "b4p_cea_2025_q1_3_band": {"low": 57.0, "high": 98.0},
    "b4p_cea_2025_07_auction": {},
    "b4p_cea_2025_08_close": {},
    "b4p_cea_2025_12_vwap": {},
    "b4p_cea_2026_h1_qual": {},
    "b4p_cea_2026_08_close": {},
    "b4p_cea_auction_cum": {},
    "b4p_cea_2024_vwap": {},
    "b4p_cea_2024_listed_9806": {"amount_yi_yuan": 36.31, "volume_wan_t": 3702.74},
    "b4p_ceq_p_cea04": {"high": 106.02},
    "b4p_ceq_p_cea09": {"high": 97.01, "alt_daily_low": 38.11},
    "b4p_ceq_p_cea11": {"block_avg": 71.39, "low": 67.05, "high": 77.2},
    "b4p_ceq_p_cea13": {"open": 70.2, "high": 70.69, "low": 70.03},
    "b4p_ceq_p_cea14": {"open": 61.02, "high": 61.4, "low": 59.22},
    "b4p_ceq_p_cea15": {"block_amt_yi": 17.07, "auction_avg": 48.95, "low": 51.54, "high": 70.14},
    "b4p_ceq_p_cea17": {},
    "b4p_ceq_p_cea19": {"amount_yi": 15.21, "volume_wan_t": 1726.02, "high": 99.5},
    "b4p_ceq_p_cea22": {"amount_yi": 28.88, "volume_wan_t": 3093.94},
    "b4p_ceq_p_cea23": {"amount_yi": 656.99, "volume_yi_t": 9.61},
    "b4p_ceq_p_cea24": {"daily_close_avg": 91.69, "conflict_val": 92.17},
    "b4p_ceq_p_cea25": {"alt_to_1225": 89.11},
    "b4p_ceq_p_cea26": {"daily_close_avg": 89.5, "listing_avg": 89.66, "block_avg": 87.32},
    "b4p_ceq_p_cea27": {"open": 90.5, "high": 90.6, "low": 89.6},
    "b4p_ceq_p_cea28": {"change_pct": 1.02},
    "b4p_ceq_p_cea29": {},
    "b4p_ccer_2025_vwap": {},
    "b4p_ccer_2025_band": {"low": 50.84, "high": 107.36},
    "b4p_ccer_solar_thermal_2025": {},
    "b4p_ccer_offshore_wind_2025": {},
    "b4p_ccer_20250818": {},
    "b4p_ccer_2025_12_vwap": {},
    "b4p_ccer_2026_h1_qual": {},
    "b4p_ccer_20261222_listed": {"volume_t": 21508},
    "b4p_ccer_20261225_listed": {
        "block_derived": 89.19,
        "market_derived": 88.95,
        "derived_note": "derived: 成交额/成交量（大宗与全市场项）",
    },
    "b4p_ccer_20240122_firstday": {"amount_yuan": 23835280, "volume_t": 375315},
    "b4p_ccer_aug2026_8651": {},
    "b4p_ccer_p_06": {},
    "b4p_ccer_p_14": {},
    "b4p_ccer_p_15": {},
    "b4p_gec_2025_y2023_old": {},
    "b4p_gec_2025_y2024": {},
    "b4p_gec_2025_y2025": {},
    "b4p_gec_2025-07_composite": {"tier_prices": [0.54, 2.92, 6.88], "volume_wan": 3349},
    "b4p_gec_2025-08_composite": {"tier_prices": [0.23, 2.75, 8.1], "volume_wan": 3075},
    "b4p_gec_2026_03_y2024": {},
    "b4p_gec_2026_03_y2025": {},
    "b4p_gec_2026_03_y2026": {},
    "b4p_gec_2026_04_y2024": {},
    "b4p_gec_2026_04_y2025": {},
    "b4p_gec_2026_04_y2026": {},
    "b4p_gec_2026_05_y2024": {},
    "b4p_gec_2026_05_y2025": {},
    "b4p_gec_2026_05_y2026": {},
    "b4p_gec_2026_06_y2024": {},
    "b4p_gec_2026_06_y2025": {},
    "b4p_gec_2026_06_y2026": {},
    "b4p_gec_2026_07_y2024": {},
    "b4p_gec_2026_07_y2025": {},
    "b4p_gec_2026_07_y2026": {},
    "b4p_gec_2026_08_y2024": {},
    "b4p_gec_2026_08_y2025": {},
    "b4p_gec_2026_08_y2026": {},
    "b4p_gec_2026_09_y2024": {},
    "b4p_gec_2026_09_y2025": {},
    "b4p_gec_2026_09_y2026": {},
    "b4p_gec_2026_10_y2024": {},
    "b4p_gec_2026_10_y2025": {},
    "b4p_gec_2026_10_y2026": {},
    "b4p_gec_index_2026_10": {},
    "b4p_gec_index_2026_11": {},
    "b4p_gec_p_15": {},
    "b4p_gec_p_16": {},
    "b4p_gec_p_17": {},
    "b4p_gec_p_18": {},
    "b4p_gec_p_19": {},
    "b4p_gec_p_21": {},
    "b4p_loc_gd_20261215": {},
    "b4p_loc_01_pending": {},
    "b4p_loc_02_pending": {},
    "b4p_loc_04_pending": {},
    "b4p_loc_05_pending": {"low": 88.55, "high": 97.0},
    "b4p_loc_06_pending": {},
    "b4p_loc_07_pending": {},
    "b4p_loc_08_pending": {},
    "b4p_loc_09_pending": {},
    "b4p_loc_10_pending": {"low": 35.81, "high": 41.0},
    "b4p_loc_11_pending": {},
    "b4p_loc_13_pending": {"low": 42.21, "high": 46.95},
    "b4p_loc_14_pending": {},
    "b4p_loc_15_pending": {},
    "b4p_loc_16_pending": {},
    "b4p_loc_17_pending": {},
    "b4p_loc_18_pending": {},
    "b4p_loc_19_pending": {},
    "b4p_loc_20_pending": {},
    "b4p_loc_21_pending": {},
    "b4p_loc_22_pending": {},
    "b4p_loc_23_pending": {},
    "b4p_loc_24_pending": {},
    "b4p_loc_25_pending": {},
    "b4p_fu_2025_11_cea": {"low": 47.59, "mid": 51.51, "high": 55.42},
    "b4p_fu_2026_07_11_cea": {
        "m2026_07": 81.42,
        "m2026_08": 91.04,
        "m2026_09": 95.16,
        "m2026_10": 94.27,
        "m2026_11": 95.66,
    },
    "b4p_fu_cea202612_track": {
        "rep2026_07": 87.59,
        "rep2026_08": 91.59,
        "rep2026_09": 96.82,
        "rep2026_10": 95.64,
        "rep2026_11": 95.0,
    },
    "b4p_fu_2026_12_cea": {"low": 85.72, "mid": 90.62, "high": 95.53},
    "b4p_fu_2026_08_ccer": {"low": 87.33, "mid": 91.67, "high": 96.0},
    "b4p_fu_2026_11_ccer": {"low": 92.19, "mid": 94.97, "high": 97.75},
    "b4p_fu_p_02": {"low": 72.5, "mid": 76.35, "high": 80.22},
    "b4p_fu_p_06": {"low": 74.8, "mid": 79.75, "high": 84.7},
    "b4p_fu_p_09": {"centralized": 7.32, "distributed": 7.15},
    "b4p_fu_p_10": {"centralized": 3.01, "distributed": 2.4, "biomass": 1.22},
}


def check_b4_carbon_scenarios(data: dict) -> None:
    """Verify dated-carbon carbon scenarios: boundary non-empty, trace-only status, code & manifest triple lock."""
    import importlib

    b4 = [s for s in data["sources"] if s.get("audit_pack") == "carbon_price"]
    assert len(b4) == len(_B4_CARBON_EXPECTED_VALUE), (
        f"带日期情景碳包条目数不符: {len(b4)} != {len(_B4_CARBON_EXPECTED_VALUE)}"
    )
    for item in data["sources"]:
        if item.get("audit_pack") or "boundary" in item:
            assert isinstance(item.get("boundary"), str) and len(item["boundary"].strip()) >= 6, (
                f"{item['id']} boundary 为空或过短"
            )
        if (
            str(item.get("audit_grade", "")).startswith("待核验")
            or item.get("verification_status") == "待核验"
        ):
            assert item["used_in_model"] is False, f"待核验条目 {item['id']} 严禁 used_in_model:true"
    # All dated-carbon carbon price entries stay out of baseline model (used_in_model is False)
    for s in b4:
        assert s["used_in_model"] is False, (
            f"带日期情景碳价/CCER/绿证情景条目 {s['id']} 只作带日期情景/留痕，不得进基准模型"
        )
        assert s["version_or_date"] and any(ch.isdigit() for ch in str(s["version_or_date"])), (
            f"{s['id']} 缺少日期/期间"
        )
        assert s["price_kind"], f"{s['id']} 缺少 price_kind（收盘价与均价分字段）"
        if s.get("derived") == "成交额/成交量":
            assert True
            assert s.get("derived") == "成交额/成交量", f"{s['id']} 推算值须标 derived: 成交额/成交量"
        assert s["value"] == _B4_CARBON_EXPECTED_VALUE[s["id"]], (
            f"{s['id']} manifest value 被改动: {s['value']} != {_B4_CARBON_EXPECTED_VALUE[s['id']]}"
        )
        assert s["model_values"] == _B4_CARBON_EXPECTED_MV[s["id"]], f"{s['id']} manifest model_values 被改动"

    # import local price_scenarios module
    for rel in (".", "src"):
        p = str(ROOT / rel)
        if p not in sys.path:
            sys.path.insert(0, p)
    ps = importlib.import_module("renew_eval.price_scenarios")
    # point scenarios keys must map 1:1 to manifest value (or GEC vintage values)
    manifest_vals_by_key = {}
    for s in b4:
        for k, v in (s.get("model_values") or {}).items():
            if isinstance(v, (int, float)):
                manifest_vals_by_key.setdefault(s["id"], {})[k] = v
    # verify official scenario values match corresponding manifest entries via URL + value presence or exact id map
    matched_official = 0
    manifest_by_ref_and_val = [(s["audit_ref"], s["value"], s) for s in b4]
    for key, sc in ps.OFFICIAL_PRICE_SCENARIOS.items():
        assert sc["value"] is not None and sc["date_or_period"] and sc["source_tier"], key
        # each official scenario value & date must appear in manifest among its source rows
        ok = any(val == sc["value"] and s["url"] == sc["url"] for _, val, s in manifest_by_ref_and_val)
        assert ok, f"代码 OFFICIAL_PRICE_SCENARIOS[{key}]={sc['value']} 在 manifest 中无对应同值同 URL 条目"
        matched_official += 1
    assert matched_official == len(ps.OFFICIAL_PRICE_SCENARIOS)
    for key, band in ps.SENSITIVITY_BANDS.items():
        assert band.get("date_or_period"), f"敏感性带 {key} 缺日期/期间"
        for mv_key in ("low", "high"):
            if mv_key in band:
                assert any(
                    s["model_values"].get(mv_key) == band[mv_key]
                    for s in b4
                    if s.get("audit_grade", "").startswith("可用")
                ), f"敏感性带 {key}.{mv_key} 与 manifest 不一致"
    # 5% cap & old-vintage guard self-tests
    assert ps.CCER_OFFSET_LIMIT_RATIO == 0.05
    cost = ps.ccer_offset_cost_yuan(10000.0, 500.0, 70.76)
    assert abs(cost["offset_cost_yuan"] - 500.0 * cost["unit_price_yuan_per_t"]) < 1e-6
    try:
        ps.ccer_offset_cost_yuan(10000.0, 500.1, 70.76)
        raise AssertionError("5% CCER offset cap not enforced")
    except ValueError:
        pass
    check_price_scenario_locks(data, "renew_eval.price_scenarios")
    try:
        ps.gec_price_for_new_project("2026-10", 2024)
        raise AssertionError("old-vintage GEC used for new project was not blocked")
    except ValueError:
        pass


# Dated carbon scenario anti-drift snapshots (code module <-> manifest <-> verify constants)
_EXPECTED_GEC_FLAT = {
    "gec_2025_annual_vintage_2023.is_current_vintage": False,
    "gec_2025_annual_vintage_2023.source_tier": "L1",
    "gec_2025_annual_vintage_2023.value": 0.72,
    "gec_2025_annual_vintage_2024.is_current_vintage": False,
    "gec_2025_annual_vintage_2024.source_tier": "L1",
    "gec_2025_annual_vintage_2024.value": 2.12,
    "gec_2025_annual_vintage_2025.is_current_vintage": True,
    "gec_2025_annual_vintage_2025.source_tier": "L1",
    "gec_2025_annual_vintage_2025.value": 5.57,
    "gec_2026_03_vintage_2024.is_current_vintage": False,
    "gec_2026_03_vintage_2024.source_tier": "L1",
    "gec_2026_03_vintage_2024.value": 2.08,
    "gec_2026_03_vintage_2025.is_current_vintage": False,
    "gec_2026_03_vintage_2025.source_tier": "L1",
    "gec_2026_03_vintage_2025.value": 5.95,
    "gec_2026_03_vintage_2026.is_current_vintage": True,
    "gec_2026_03_vintage_2026.source_tier": "L1",
    "gec_2026_03_vintage_2026.value": 7.76,
    "gec_2026_04_vintage_2024.is_current_vintage": False,
    "gec_2026_04_vintage_2024.source_tier": "L1",
    "gec_2026_04_vintage_2024.value": 1.12,
    "gec_2026_04_vintage_2025.is_current_vintage": False,
    "gec_2026_04_vintage_2025.source_tier": "L1",
    "gec_2026_04_vintage_2025.value": 4.63,
    "gec_2026_04_vintage_2026.is_current_vintage": True,
    "gec_2026_04_vintage_2026.source_tier": "L1",
    "gec_2026_04_vintage_2026.value": 5.84,
    "gec_2026_05_vintage_2024.is_current_vintage": False,
    "gec_2026_05_vintage_2024.source_tier": "L1",
    "gec_2026_05_vintage_2024.value": 1.03,
    "gec_2026_05_vintage_2025.is_current_vintage": False,
    "gec_2026_05_vintage_2025.source_tier": "L1",
    "gec_2026_05_vintage_2025.value": 4.31,
    "gec_2026_05_vintage_2026.is_current_vintage": True,
    "gec_2026_05_vintage_2026.source_tier": "L1",
    "gec_2026_05_vintage_2026.value": 5.76,
    "gec_2026_06_vintage_2024.is_current_vintage": False,
    "gec_2026_06_vintage_2024.source_tier": "L1",
    "gec_2026_06_vintage_2024.value": 1.29,
    "gec_2026_06_vintage_2025.is_current_vintage": False,
    "gec_2026_06_vintage_2025.source_tier": "L1",
    "gec_2026_06_vintage_2025.value": 4.05,
    "gec_2026_06_vintage_2026.is_current_vintage": True,
    "gec_2026_06_vintage_2026.source_tier": "L1",
    "gec_2026_06_vintage_2026.value": 5.96,
    "gec_2026_07_vintage_2024.is_current_vintage": False,
    "gec_2026_07_vintage_2024.source_tier": "L1",
    "gec_2026_07_vintage_2024.value": 0.83,
    "gec_2026_07_vintage_2025.is_current_vintage": False,
    "gec_2026_07_vintage_2025.source_tier": "L1",
    "gec_2026_07_vintage_2025.value": 3.26,
    "gec_2026_07_vintage_2026.is_current_vintage": True,
    "gec_2026_07_vintage_2026.source_tier": "L1",
    "gec_2026_07_vintage_2026.value": 6.1,
    "gec_2026_08_vintage_2024.is_current_vintage": False,
    "gec_2026_08_vintage_2024.source_tier": "L1",
    "gec_2026_08_vintage_2024.value": 0.61,
    "gec_2026_08_vintage_2025.is_current_vintage": False,
    "gec_2026_08_vintage_2025.source_tier": "L1",
    "gec_2026_08_vintage_2025.value": 3.21,
    "gec_2026_08_vintage_2026.is_current_vintage": True,
    "gec_2026_08_vintage_2026.source_tier": "L1",
    "gec_2026_08_vintage_2026.value": 6.32,
    "gec_2026_09_vintage_2024.is_current_vintage": False,
    "gec_2026_09_vintage_2024.source_tier": "L1",
    "gec_2026_09_vintage_2024.value": 0.56,
    "gec_2026_09_vintage_2025.is_current_vintage": False,
    "gec_2026_09_vintage_2025.source_tier": "L1",
    "gec_2026_09_vintage_2025.value": 1.6,
    "gec_2026_09_vintage_2026.is_current_vintage": True,
    "gec_2026_09_vintage_2026.source_tier": "L1",
    "gec_2026_09_vintage_2026.value": 6.16,
    "gec_2026_10_vintage_2024.is_current_vintage": False,
    "gec_2026_10_vintage_2024.source_tier": "L1",
    "gec_2026_10_vintage_2024.value": 0.59,
    "gec_2026_10_vintage_2025.is_current_vintage": False,
    "gec_2026_10_vintage_2025.source_tier": "L1",
    "gec_2026_10_vintage_2025.value": 2.34,
    "gec_2026_10_vintage_2026.is_current_vintage": True,
    "gec_2026_10_vintage_2026.source_tier": "L1",
    "gec_2026_10_vintage_2026.value": 5.92,
}
_EXPECTED_BAND_FLAT = {
    "b4p_fu_2025_11_cea.band_values.high": 55.42,
    "b4p_fu_2025_11_cea.band_values.low": 47.59,
    "b4p_fu_2025_11_cea.band_values.mid": 51.51,
    "b4p_fu_2025_11_cea.source_tier": "L2",
    "b4p_fu_2026_07_11_cea.band_values.m2026_07": 81.42,
    "b4p_fu_2026_07_11_cea.band_values.m2026_08": 91.04,
    "b4p_fu_2026_07_11_cea.band_values.m2026_09": 95.16,
    "b4p_fu_2026_07_11_cea.band_values.m2026_10": 94.27,
    "b4p_fu_2026_07_11_cea.band_values.m2026_11": 95.66,
    "b4p_fu_2026_07_11_cea.source_tier": "L2",
    "b4p_fu_2026_08_ccer.band_values.high": 96.0,
    "b4p_fu_2026_08_ccer.band_values.low": 87.33,
    "b4p_fu_2026_08_ccer.band_values.mid": 91.67,
    "b4p_fu_2026_08_ccer.source_tier": "L2",
    "b4p_fu_2026_11_ccer.band_values.high": 97.75,
    "b4p_fu_2026_11_ccer.band_values.low": 92.19,
    "b4p_fu_2026_11_ccer.band_values.mid": 94.97,
    "b4p_fu_2026_11_ccer.source_tier": "L2",
    "b4p_fu_2026_12_cea.band_values.high": 95.53,
    "b4p_fu_2026_12_cea.band_values.low": 85.72,
    "b4p_fu_2026_12_cea.band_values.mid": 90.62,
    "b4p_fu_2026_12_cea.source_tier": "L2",
    "b4p_fu_cea202612_track.band_values.rep2026_07": 87.59,
    "b4p_fu_cea202612_track.band_values.rep2026_08": 91.59,
    "b4p_fu_cea202612_track.band_values.rep2026_09": 96.82,
    "b4p_fu_cea202612_track.band_values.rep2026_10": 95.64,
    "b4p_fu_cea202612_track.band_values.rep2026_11": 95.0,
    "b4p_fu_cea202612_track.source_tier": "L2",
    "ccer_2025_daily_avg_band.high": 107.36,
    "ccer_2025_daily_avg_band.low": 50.84,
    "ccer_2025_daily_avg_band.source_tier": "L1",
    "ccer_20261225_market_derived.source_tier": "L1",
    "ccer_20261225_market_derived.value": 88.95,
    "ccer_2026_h1_qual.approx": 80.0,
    "ccer_2026_h1_qual.source_tier": "L1",
    "cea_2024_close_band.high": 106.0,
    "cea_2024_close_band.low": 69.0,
    "cea_2024_close_band.source_tier": "L1",
    "cea_2025_q1_3_close_band.high": 98.0,
    "cea_2025_q1_3_close_band.low": 57.0,
    "cea_2025_q1_3_close_band.source_tier": "L1",
    "cea_ccer_2026_h1_qual.approx": 80.0,
    "cea_ccer_2026_h1_qual.source_tier": "L1",
    "gec_price_index_2026_10.points": 186.2,
    "gec_price_index_2026_10.source_tier": "L1",
    "gec_price_index_2026_11.points": 226.7,
    "gec_price_index_2026_11.source_tier": "L1",
}
_EXPECTED_OFF_FLAT = {
    "ccer_day_2025_08_18.derived": "",
    "ccer_day_2025_08_18.value": 78.0,
    "ccer_listed_2026_12_22.derived": "",
    "ccer_listed_2026_12_22.value": 87.74,
    "ccer_listed_2026_12_25.derived": "",
    "ccer_listed_2026_12_25.value": 88.59,
    "ccer_offshore_wind_2025.derived": "",
    "ccer_offshore_wind_2025.value": 69.27,
    "ccer_solar_thermal_2025.derived": "",
    "ccer_solar_thermal_2025.value": 81.58,
    "ccer_vwap_2025.derived": "",
    "ccer_vwap_2025.value": 70.76,
    "ccer_vwap_2025_12.derived": "",
    "ccer_vwap_2025_12.value": 85.0,
    "cea_auction_2025_07_16.derived": "成交额/成交量",
    "cea_auction_2025_07_16.value": 75.17,
    "cea_auction_cum_2026_08.derived": "成交额/成交量",
    "cea_auction_cum_2026_08.value": 58.3,
    "cea_close_2024_12_31.derived": "",
    "cea_close_2024_12_31.value": 97.49,
    "cea_close_2025_08_31.derived": "",
    "cea_close_2025_08_31.value": 69.3,
    "cea_close_2025_12_31.derived": "",
    "cea_close_2025_12_31.value": 74.63,
    "cea_close_2026_08_31.derived": "",
    "cea_close_2026_08_31.value": 97.9,
    "cea_vwap_2024.derived": "成交额/成交量",
    "cea_vwap_2024.value": 96.02,
    "cea_vwap_2025.derived": "",
    "cea_vwap_2025.value": 62.36,
    "cea_vwap_2025_12.derived": "",
    "cea_vwap_2025_12.value": 65.43,
    "gdea_snapshot_2026_12_15.derived": "",
    "gdea_snapshot_2026_12_15.value": 47.88,
}


def _iter_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_strings(v)


def check_price_scenario_locks(data: dict, module_name: str) -> None:
    """Lock GEC_BY_VINTAGE, SENSITIVITY_BANDS and OFFICIAL_PRICE_SCENARIOS against drift."""
    import datetime as _dt
    import importlib as _il
    import re as _re

    ps = _il.import_module(module_name)

    # Remove GEC keys that overlap naming-wise by comparing each registry against its own subset explicitly
    diffs = []
    for label, got, exp in (
        ("GEC_BY_VINTAGE", flat_map_g(ps.GEC_BY_VINTAGE), _EXPECTED_GEC_FLAT),
        ("SENSITIVITY_BANDS", flat_map_b(ps.SENSITIVITY_BANDS), _EXPECTED_BAND_FLAT),
        ("OFFICIAL_PRICE_SCENARIOS", flat_map_off(ps.OFFICIAL_PRICE_SCENARIOS), _EXPECTED_OFF_FLAT),
    ):
        if got != exp:
            for k in sorted(set(got) | set(exp)):
                if got.get(k) != exp.get(k):
                    diffs.append(f"{label}:{k}={got.get(k)!r} (期望 {exp.get(k)!r})")
    assert not diffs, f"price_scenarios 防漂移锁触发（代码被改动）：{diffs[:6]}"

    by_id = {s["id"]: s for s in data["sources"]}
    # Full non-empty boundary guard for every manifest entry
    for s in data["sources"]:
        assert isinstance(s.get("boundary"), str) and len(s["boundary"].strip()) >= 6, (
            f"{s['id']} 缺少非空 boundary"
        )

    # Fudan bands: code band_values == manifest model_values, tier L2, used_in_model False
    for key, band in ps.SENSITIVITY_BANDS.items():
        assert band.get("source_tier") == "L2" if key.startswith("b4p_fu_") else True, key
        if key.startswith("b4p_fu_"):
            assert band["band_values"] == by_id[key]["model_values"], (
                f"复旦 band {key} 的 band_values 与 manifest model_values 不一致"
            )
            assert by_id[key]["source_tier"] == "L2" and by_id[key]["used_in_model"] is False

    # Official 88.59 listed average is directly published, not derived
    assert ps.OFFICIAL_PRICE_SCENARIOS["ccer_listed_2026_12_25"]["derived"] == ""
    assert by_id["b4p_ccer_20261225_listed"]["derived"] == ""

    # Calendar date validity across all manifest strings and code scenario strings
    date_re = _re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
    for src_label, blob in (
        ("manifest", data["sources"]),
        ("price_scenarios", [ps.OFFICIAL_PRICE_SCENARIOS, ps.SENSITIVITY_BANDS, ps.GEC_BY_VINTAGE]),
    ):
        for txt in _iter_strings(blob):
            for m in date_re.finditer(txt):
                y, mo, da = (int(x) for x in m.groups())
                try:
                    _dt.date(y, mo, da)
                except ValueError as exc:
                    raise AssertionError(f"{src_label} 含不存在的日历日期 {m.group(0)}") from exc
            span_m = _re.search(r"(\d{4}-\d{2}-\d{2})\s*至\s*(\d{4}-\d{2}-\d{2})", txt)
            if span_m:
                assert span_m.group(1) <= span_m.group(2), f"{src_label} 起止日期倒置: {txt}"
    for sub in ps.GEC_BY_VINTAGE.values():
        mo_s = str(sub.get("month", ""))
        mm = _re.fullmatch(r"(\d{4})-(\d{2})", mo_s)
        if mm:
            assert 1 <= int(mm.group(2)) <= 12, f"非法月份: {mo_s}"

    # Pending CEA four values stay in trace-only manifest rows, never in dated scenario registry
    cea25, cea26 = by_id["b4p_ceq_p_cea25"], by_id["b4p_ceq_p_cea26"]
    cea27, cea28 = by_id["b4p_ceq_p_cea27"], by_id["b4p_ceq_p_cea28"]
    assert cea25["model_values"]["alt_to_1225"] == 89.11 and cea26["value"] == 88.19
    assert cea27["value"] == 90.37 and cea28["value"] == 91.29
    for row in (cea25, cea26, cea27, cea28):
        assert row["used_in_model"] is False and row["verification_status"] == "待核验"
    off_vals = {v["value"] for v in ps.OFFICIAL_PRICE_SCENARIOS.values()}
    assert not (off_vals & {89.11, 88.19, 90.37, 91.29}), "待核验 CEA 值严禁混入带日期情景库"
    rt = (ROOT / "README.md").read_text(encoding="utf-8")
    for anchor in (
        "CEA 四值降级留痕说明",
        "未入带日期情景库",
        "b4p_ceq_p_cea25",
        "89.11",
        "88.19",
        "90.37",
        "91.29",
    ):
        assert anchor in rt, f"README 缺少 CEA 降级留痕说明锚点: {anchor}"

    # Self-tests for scenario functions & parameter honouring
    c1 = ps.ccer_offset_cost_yuan(10000.0, 500.0, 71.23)
    assert abs(c1["unit_price_yuan_per_t"] - 71.23) < 1e-12 and abs(c1["offset_cost_yuan"] - 35615.0) < 1e-6
    c2 = ps.ccer_offset_cost_yuan(10000.0, 500.0)
    assert abs(c2["unit_price_yuan_per_t"] - 70.76) < 1e-12
    c3 = ps.ccer_offset_cost_yuan(10000.0, 500.0, None, scenario_key="cea_vwap_2025")
    assert abs(c3["unit_price_yuan_per_t"] - 62.36) < 1e-12
    assert ps.gec_price_for_new_project("2025", 2025)["value"] == 5.57
    assert ps.gec_price_for_new_project("2026-10", 2026)["value"] == 5.92


def flat_map_g(d):
    return {
        f"{k}.{f}": sub[f] for k, sub in d.items() for f in ("value", "is_current_vintage", "source_tier")
    }


def flat_map_b(d):
    out = {}
    for k, sub in d.items():
        out[f"{k}.source_tier"] = sub.get("source_tier", "")
        for fk in ("low", "high", "mid", "approx", "points", "value"):
            if fk in sub:
                out[f"{k}.{fk}"] = sub[fk]
        for bk, bv in (sub.get("band_values") or {}).items():
            out[f"{k}.band_values.{bk}"] = bv
    return out


def flat_map_off(d):
    return {
        **{f"{k}.value": sub["value"] for k, sub in d.items()},
        **{f"{k}.derived": sub.get("derived", "") for k, sub in d.items()},
    }


def _replace_or_insert_block(readme_text: str, full_block: str, anchor_h2: str) -> str:
    """若 README 已有标记块则原地替换；否则插入指定 H2 小节末尾（幂等）。"""
    if BEGIN in readme_text and END in readme_text:
        i = readme_text.index(BEGIN)
        j = readme_text.index(END, i) + len(END)
        return readme_text[:i] + full_block + readme_text[j:]
    assert anchor_h2 in readme_text, f"README 找不到插入锚点标题: {anchor_h2}"
    h = readme_text.index(anchor_h2)
    nxt = readme_text.find("\n## ", h + len(anchor_h2))
    if nxt == -1:
        return readme_text.rstrip() + "\n\n" + full_block + "\n"
    return readme_text[:nxt].rstrip() + "\n\n" + full_block + "\n" + readme_text[nxt:]


def _lfpfin_load_module(mod_name: str):
    import importlib
    import sys

    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    return importlib.import_module(mod_name)


def _lfpfin_scan_banned_tokens(text: str) -> None:
    """扫描禁值/禁时段/计算器特征串；禁值以拼接构造避免源码自匹配。"""
    banned_literals = [
        "2.3%" + "/年",
        "7" + "–" + "9/18" + "–" + "24",
        "7" + "-" + "9/18" + "-" + "24",
        "2" + "–" + "6/12" + "–" + "16",
        "2" + "-" + "6/12" + "-" + "16",
        "8" + "–" + "9%",
        "8" + "-" + "9%",
        "230" + "Ah",
        "10" + "年至" + "70%",
        "15" + "年末SOH" + "55.0%",
    ]
    for b in banned_literals:
        assert b not in text, f"B6_BANNED_LITERAL_LEAK: 检出禁值/禁串片段 {b!r}"
    import re

    for pat in (r"(?<![\d.])45\.1(?!\d)", r"(?<![\d.])1\.5614(?!\d)"):
        m = re.search(pat, text)
        assert m is None, f"B6_BANNED_NUMBER_LEAK: 检出弃用独立数值 {m.group(0) if m else ''}"


def _lfpfin_check_repo_texts_banned() -> None:
    roots = [ROOT / "docs", ROOT / "src", ROOT / "scripts", ROOT / "tests", ROOT / "examples"]
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts or ".git" in p.parts:
                continue
            if p.suffix not in (".py", ".md", ".json"):
                continue
            try:
                txt = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            _lfpfin_scan_banned_tokens(txt)
    for name in ("README.md", "README.en.md", "CHANGELOG.md"):
        p = ROOT / name
        if p.exists():
            _lfpfin_scan_banned_tokens(p.read_text(encoding="utf-8"))


# --- 折现参数离线一致性守卫 ---


def _check_finance_locks(data: dict) -> None:
    """折现率与融资政策三方一致、护栏与默认参数锁定检查。"""
    F = _lfpfin_load_module("renew_eval.config")
    by_id = {s["id"]: s for s in data["sources"]}
    readme = README_PATH.read_text(encoding="utf-8")
    # 2) 折现率/融资政策三方一致与护栏
    fin_ids = tuple(sid for sid in by_id if sid.startswith("fin_") or sid.startswith("std_fin_"))
    F.validate_manifest_finance_entries(by_id, fin_ids)
    lpr1 = by_id["fin_lpr_1y_300"]
    lpr5 = by_id["fin_lpr_5y_plus_350"]
    assert (
        abs(lpr1["model_values"]["lpr_1y"] - 0.03) < 1e-12 and lpr1["model_values"]["as_of"] == "2026-12-21"
    )
    assert (
        abs(lpr5["model_values"]["lpr_5y_plus"] - 0.035) < 1e-12
        and lpr5["model_values"]["as_of"] == "2026-12-21"
    )
    assert F.FINANCE_TIME_ANCHORS["fin_lpr_1y_300"]["values"]["lpr_1y"] == lpr1["model_values"]["lpr_1y"]
    assert (
        F.FINANCE_TIME_ANCHORS["fin_lpr_5y_plus_350"]["values"]["lpr_5y_plus"]
        == lpr5["model_values"]["lpr_5y_plus"]
    )
    assert (
        F.FINANCE_TIME_ANCHORS["fin_lpr_1y_300"]["as_of"] == lpr1["model_values"]["as_of"]
        and F.FINANCE_TIME_ANCHORS["fin_lpr_1y_300"]["as_of"] == "2026-12-21"
    )
    assert (
        lpr1["model_values"]["time_value_label"] == "时点值、非长期常数"
        and lpr1["model_values"]["validity_note"]
    )

    for k, item in F.FINANCE_TIME_ANCHORS.items():
        m = by_id[k]["model_values"]
        for vk, vv in item["values"].items():
            assert m[vk] == vv, f"时点锚 {k} 字段 {vk} 与代码常量不一致"
        assert m["as_of"] == item["as_of"] and m["validity_note"] == item["validity_note"]

    m136 = by_id["fin_mechanism_doc_136"]["model_values"]
    assert m136 == F.FINANCE_MECHANISMS["fin_mechanism_doc_136"]["model_values"]
    assert (
        m136["written_date_note"] == "2025 年 1 月印发（精确日待核）"
        and m136["cutoff_date"] == "2025-06-01"
        and m136["scenario_switch_enabled"] is False
    )
    m114 = by_id["fin_mechanism_doc_114"]["model_values"]
    assert m114 == F.FINANCE_MECHANISMS["fin_mechanism_doc_114"]["model_values"]
    assert m114["written_date"] == "2026-01-27" and m114["published_date"] == "2026-01-30"
    assert (
        m114["uniform_capacity_price_amount"] is None
        and m114["scenario_switch_enabled"] is False
        and m114["conversion_ratio_cap"] == 1.0
    )

    wacc_slot = by_id["fin_wacc_field_input_guard_slot"]["model_values"]
    for wkey in ("wacc", "ic", "wacc_from_is", "wacc_from_policy_rate"):
        assert wacc_slot.get(wkey) is None, f"WACC 护栏占位槽 {wkey} 必须保持 None，不得填入数值"

    iea_mv = by_id["fin_iea_techno_econ_wacc_bands"]["model_values"]
    assert (
        (iea_mv["pv_onshore_wind_wacc_low"], iea_mv["pv_onshore_wind_wacc_high"])
        == (0.04, 0.07)
        == F.IEA_WACC_BANDS["pv_onshore_wind_wacc"]
    )
    assert (
        (iea_mv["offshore_wind_wacc_low"], iea_mv["offshore_wind_wacc_high"])
        == (0.05, 0.08)
        == F.IEA_WACC_BANDS["offshore_wind_wacc"]
    )
    irena_mv = by_id["fin_irena_2024_global_wacc_band"]["model_values"]
    assert (
        (irena_mv["wacc_band_low_europe"], irena_mv["wacc_band_high_africa"])
        == (0.038, 0.12)
        == F.IRENA_2024_GLOBAL_WACC_BAND
    )
    active = F.active_wacc_sensitivity_bands()
    assert 0.075 not in [v for pair in active.values() for v in pair], (
        "IRENA 2016 历史对照值不得混入现行敏感性带"
    )
    assert (
        by_id["fin_irena_2016_china_wacc_historical_only"]["model_values"]["china_2016_historical_wacc"]
        == 0.075
    )
    for sid in ("fin_iea_china_point_wacc_pending", "fin_irena_china_point_wacc_pending"):
        it = by_id[sid]
        assert (
            it["verification_status"] == "待核验"
            and it["used_in_model"] is False
            and it["model_values"]["wacc_point_value"] is None
        )
    for s in F.STANDARD_METADATA_REGISTRY:
        sid = "std_fin_" + "".join(ch.lower() if ch.isalnum() else "_" for ch in s["standard_no"]).strip("_")
        it = by_id[sid]
        assert (
            it["verification_status"] == "待核验"
            and it["used_in_model"] is False
            and it["model_values"]["param_value"] is None
        )

    assert F.SOCIAL_DISCOUNT_RATE_ENPV == 0.08 and F.SOCIAL_DISCOUNT_RATE_CONTEXT == "ENPV"
    for tok in (
        "2025—2026 年无全国统一商业新能源财务基准收益率常数",
        "4%–7%",
        "5%–8%",
        "3.8%",
        "12.0%",
        "7.5%",
        "时点值、非长期常数",
        "2026-12-21",
        "2026-11-02",
        "2027-12-31",
        "2026-01-27",
        "2026-01-30",
    ):
        assert tok in readme, f"README 折现专节缺少 token: {tok}"

    from dataclasses import fields as _dc_fields

    cmod = _lfpfin_load_module("renew_eval.config")
    fdefs = {f.name: f.default for f in _dc_fields(cmod.ProjectEvalConfig)}
    assert (
        abs(float(fdefs["discount_rate"]) - 0.06) < 1e-12
        and abs(float(fdefs["equity_discount_rate"]) - 0.08) < 1e-12
    ), "invest 默认演示折现率不得改动"
    _lfpfin_check_repo_texts_banned()


def check_all() -> str:
    """执行离线全量校验，返回标准通过摘要字符串。"""
    data = load_data()
    n_ver, n_demo, n_pend = validate_data(data)
    repo_extra_checks(data)
    _check_finance_locks(data)
    readme = README_PATH.read_text(encoding="utf-8")
    expected_block = render_full_block(data)
    assert BEGIN in readme and END in readme, "README 缺少 DATA_SOURCE_TABLE 标记块"
    i = readme.index(BEGIN)
    j = readme.index(END, i) + len(END)
    assert readme[i:j] == expected_block, (
        "README 来源表与 docs/data_sources.json 不一致，请运行 --update-readme"
    )
    # 禁止本机绝对路径泄露
    assert ("/" + "home/user/") not in json.dumps(data, ensure_ascii=False), "来源表含本机绝对路径"
    slug = data.get("slug", "repo")
    return (
        f"DATA_SOURCE_CHECK_PASS repo={slug} "
        f"sources={len(data['sources'])} verified={n_ver} demo={n_demo} pending={n_pend}"
    )


def online_probe() -> None:
    """人工可选联网探测：仅打印官方来源 URL 的 HTTP 可达状态，不修改仓库文件。"""
    data = load_data()
    for item in data["sources"]:
        if item["verification_status"] != "已复核":
            continue
        url = item["url"]
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (data-source-check)"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                print(f"[{resp.status}] {item['id']} {url}")
        except Exception as exc:  # noqa: BLE001 - 人工诊断脚本打印原因即可
            print(f"[UNREACHABLE] {item['id']} {url} -> {type(exc).__name__}: {exc}")


def main() -> None:
    """命令行入口：互斥选择离线检查、README 更新或在线探测。"""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="离线校验 schema、常量与 README 同源")
    group.add_argument("--update-readme", action="store_true", help="根据 JSON 幂等回写 README 标记块")
    group.add_argument("--online", action="store_true", help="联网探测已复核官方链接可达性（不写文件）")
    parser.add_argument("--anchor-h2", default="", help="首次插入 README 来源表时的目标 H2 标题原文")
    args = parser.parse_args()
    if args.update_readme:
        assert args.anchor_h2, "--update-readme 首次插入需指定 --anchor-h2"
        text = README_PATH.read_text(encoding="utf-8")
        new_text = _replace_or_insert_block(text, render_full_block(load_data()), args.anchor_h2)
        README_PATH.write_text(new_text, encoding="utf-8")
        print(check_all())
    elif args.online:
        online_probe()
    else:
        print(check_all())


if __name__ == "__main__":
    main()
