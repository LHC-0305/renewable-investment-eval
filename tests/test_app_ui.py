"""Streamlit AppTest end-to-end checks (real script execution, fresh handles after every run)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from renew_eval.config import (
    PRESET_BESS_BASE,
    PRESET_PV_BASE,
    PRESET_PV_STRESS,
    ProjectEvalConfig,
)
from renew_eval.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app.py"


def _vals(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def _selectbox(at: AppTest, label: str):
    return next(s for s in at.selectbox if s.label == label)


def _slider_prefix(at: AppTest, prefix: str):
    return next(s for s in at.slider if s.label.startswith(prefix))


def test_app_default_pv_kpis_tabs_and_exports(pv_cfg: ProjectEvalConfig):
    at = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert not at.exception, [str(e) for e in at.exception]
    vals = _vals(at)
    assert vals["初始投资 CAPEX"] == "16,000.00 万元"
    assert vals["全投资 NPV"] == "+5,887.76 万元"
    assert vals["全投资 IRR"] == "9.73%"
    assert vals["LCOE"] == "0.2429 元/kWh"
    assert vals["静态 / 动态回收期"] == "9.09 / 13.70 年"
    assert vals["最小 DSCR"] == "1.26 倍"
    assert vals["MC NPV 均值"] == "5,809.09 万元"
    assert vals["解析期望 E[NPV]"] == "5,781.09 万元"
    assert vals["亏损概率 P(NPV<0)"] == "0.00%"
    assert vals["5σ 收敛一致性"] == "通过"

    assert len(at.tabs) == 5
    assert len(at.download_button) == 9
    btn_text = " ".join(b.label for b in at.download_button)
    for kw in ("CSV", "Excel", "HTML", "JSON"):
        assert kw in btn_text

    all_text = " ".join(x.value for x in list(at.caption) + list(at.markdown) + list(at.info))
    assert "示例测算参数" in all_text and "示例融资参数" in all_text
    assert "1,800.00 万元" in all_text  # 首年 CFADS 手算字符串渲染在页面上


def test_app_financing_changes_never_move_unlevered_npv_or_irr(pv_cfg: ProjectEvalConfig):
    at = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert not at.exception

    # 1) Change tariff to 0.30 -> NPV moves by exact linear PV delta, LCOE unchanged
    _slider_prefix(at, "上网电价").set_value(0.30).run()
    assert not at.exception
    v1 = _vals(at)
    expected_npv = evaluate(pv_cfg.with_updates(tariff_yuan_per_kwh=0.30)).metrics["project_npv_wan"]
    assert v1["全投资 NPV"] == f"{expected_npv:+,.2f} 万元"
    assert v1["全投资 NPV"] == "+4,359.98 万元"
    assert v1["全投资 IRR"] == "8.80%"
    assert v1["LCOE"] == "0.2429 元/kWh"  # cost metric independent of tariff
    npv_str, irr_str = v1["全投资 NPV"], v1["全投资 IRR"]

    # 2) Change debt ratio 70% -> 0% -> unlevered NPV/IRR untouched, DSCR becomes N/A
    _slider_prefix(at, "贷款比例").set_value(0.0).run()
    assert not at.exception
    v2 = _vals(at)
    assert v2["全投资 NPV"] == npv_str and v2["全投资 IRR"] == irr_str
    assert v2["最小 DSCR"] == "不适用（无贷款）"

    # 3) Switch repayment method to equal principal -> project NPV/IRR still untouched
    _selectbox(at, "还款方式").set_value("等额本金").run()
    assert not at.exception
    v3 = _vals(at)
    assert v3["全投资 NPV"] == npv_str and v3["全投资 IRR"] == irr_str


def test_app_preset_switches_bess_stress_and_reset_back():
    at = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert not at.exception

    # PV base -> C&I BESS (fresh handle lookup on at every time!)
    _selectbox(at, "预设情景（示例参数）").set_value(PRESET_BESS_BASE).run()
    assert not at.exception, [str(e) for e in at.exception]
    vb = _vals(at)
    assert vb["初始投资 CAPEX"] == "2,400.00 万元"
    assert vb["全投资 NPV"] == "+611.10 万元"
    assert vb["全投资 IRR"] == "9.93%"
    assert vb["LCOS"] == "0.9148 元/kWh" and "LCOE" not in vb
    assert vb["最小 DSCR"] == "1.42 倍"
    assert vb["亏损概率 P(NPV<0)"] == "3.50%"

    # BESS -> stress PV
    _selectbox(at, "预设情景（示例参数）").set_value(PRESET_PV_STRESS).run()
    assert not at.exception, [str(e) for e in at.exception]
    vs = _vals(at)
    assert vs["初始投资 CAPEX"] == "17,500.00 万元"
    assert vs["全投资 NPV"] == "-2,750.02 万元"
    assert vs["全投资 IRR"] == "4.24%"
    assert vs["LCOE"] == "0.2781 元/kWh"
    assert vs["静态 / 动态回收期"] == "14.99 / 未收回 年"
    assert vs["最小 DSCR"] == "0.78 倍"
    assert vs["亏损概率 P(NPV<0)"] == "96.60%"

    # Stress PV -> back to PV base restores all defaults cleanly
    _selectbox(at, "预设情景（示例参数）").set_value(PRESET_PV_BASE).run()
    assert not at.exception, [str(e) for e in at.exception]
    v0 = _vals(at)
    assert v0["全投资 NPV"] == "+5,887.76 万元" and v0["最小 DSCR"] == "1.26 倍"


def test_app_zero_interest_rate_and_max_loan_years_run_cleanly():
    at = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert not at.exception
    _slider_prefix(at, "贷款年利率").set_value(0.0)
    _slider_prefix(at, "贷款期限").set_value(25)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    v = _vals(at)
    # Principal per year = 16,000*0.7/25 = 448 万元, DSCR ~ CFADS/448 -> all positive ~4.02 down to ~3.4
    dscr_val = float(v["最小 DSCR"].replace(" 倍", ""))
    assert 3.0 < dscr_val < 5.0
    assert v["全投资 NPV"] == "+5,887.76 万元"  # unlevered NPV still independent of loan terms


def test_app_monte_carlo_normal_cv_zero_and_seed_change():
    at = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert not at.exception

    # Change seed via number_input to 123 -> different MC sample mean from default seed 42
    ni = next(n for n in at.number_input if "随机种子" in n.label)
    ni.set_value(123).run()
    assert not at.exception
    assert _vals(at)["MC NPV 均值"] != "5,809.09 万元"

    # Switch to normal distribution and zero all CVs -> deterministic limit in live UI
    _selectbox(at, "乘数抽样分布").set_value("正态分布").run()
    assert not at.exception
    for label in ("电价 CV (%)", "电量 CV (%)", "造价 CV (%)"):
        next(s for s in at.slider if s.label == label).set_value(0.0)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    v = _vals(at)
    assert v["MC NPV 均值"] == v["全投资 NPV"].replace("+", "") == "5,887.76 万元"
    assert v["亏损概率 P(NPV<0)"] == "0.00%"
    assert v["5σ 收敛一致性"] == "通过"


def test_app_2d_same_row_and_col_shows_warning_without_exception():
    at = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert not at.exception
    _selectbox(at, "列参数").set_value("tariff_yuan_per_kwh").run()
    assert not at.exception, [str(e) for e in at.exception]
    assert len(at.warning) >= 1
    assert any("行参数与列参数不能相同" in w.value for w in at.warning)


def test_app_tax_copula_tab_tax_zero_copula_and_real_option_exports():
    """第 5 页签：税率 0% 实时退化为税前 NPV、Copula/实物期权滑块联动与 3 个新增导出按钮非空。"""
    at = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert len(at.tabs) == 5

    next(s for s in at.slider if s.label == "所得税税率（深化页 %）").set_value(0.0)
    next(s for s in at.slider if s.label == "量价相关系数 ρ(电价,电量)").set_value(0.5).run()
    assert not at.exception, [str(e) for e in at.exception]

    vals = _vals(at)
    assert vals["税后全投资 NPV（深化）"].replace("+", "") == vals["全投资 NPV"].replace("+", "")
    assert len(at.download_button) == 9
    labels = [b.label for b in at.download_button]
    for kw in ("深化页税后 CSV", "深化页多表 Excel", "深化页 Markdown 报告"):
        assert any(kw in lb for lb in labels)
