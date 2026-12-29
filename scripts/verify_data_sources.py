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
            val_unit = str(item["value"])
            if item["unit"] and str(item["unit"]) not in val_unit:
                val_unit = f"{val_unit} {item['unit']}".strip()
            scope = f"{item['metric_or_scope']}（{val_unit}）"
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


def check_all() -> str:
    """执行离线全量校验，返回标准通过摘要字符串。"""
    data = load_data()
    n_ver, n_demo, n_pend = validate_data(data)
    repo_extra_checks(data)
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
