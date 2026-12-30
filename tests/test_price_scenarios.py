"""Dedicated tests for the dated carbon/CCER/GEC scenario module (trace-only, never in cashflows)."""

import pytest

from renew_eval import price_scenarios as ps


def test_official_scenarios_and_88_59_derivation_flag():
    assert ps.get_price_scenario("cea_vwap_2025")["value"] == 62.36
    assert ps.OFFICIAL_PRICE_SCENARIOS["ccer_listed_2026_12_25"]["derived"] == ""
    assert len(ps.list_official_scenarios()) >= 17
    with pytest.raises(KeyError):
        ps.get_price_scenario("bad_key")


def test_ccer_offset_cap_and_explicit_price_override():
    c1 = ps.ccer_offset_cost_yuan(10000.0, 500.0, 71.25)
    assert c1["unit_price_yuan_per_t"] == 71.25 and abs(c1["offset_cost_yuan"] - 35625.0) < 1e-9
    c2 = ps.ccer_offset_cost_yuan(10000.0, 500.0, None, scenario_key="cea_vwap_2025")
    assert c2["unit_price_yuan_per_t"] == 62.36
    with pytest.raises(ValueError):
        ps.ccer_offset_cost_yuan(10000.0, 500.1, 70.76)


def test_gec_annual_and_monthly_lookup_with_old_vintage_guard():
    assert ps.gec_price_for_new_project("2025", 2025)["value"] == 5.57
    assert ps.gec_price_for_new_project("2026-10", 2026)["value"] == 5.92
    with pytest.raises(ValueError):
        ps.gec_price_for_new_project("2025", 2024)
    with pytest.raises(ValueError):
        ps.gec_price_for_new_project("2026-10", 2024)


def test_fudan_bands_l2_and_date_validity():
    fu_keys = [k for k in ps.SENSITIVITY_BANDS if k.startswith("b4p_fu_")]
    assert fu_keys and all(ps.SENSITIVITY_BANDS[k]["source_tier"] == "L2" for k in fu_keys)
    assert "b4p_fu_ccer_dec_ref_band" not in ps.SENSITIVITY_BANDS
    for sub in ps.GEC_BY_VINTAGE.values():
        assert "04-31" not in str(sub) and "06-31" not in str(sub) and "09-31" not in str(sub)
