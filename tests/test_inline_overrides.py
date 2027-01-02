import ast
from pathlib import Path

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_py_parses_cleanly():
    source = APP_PATH.read_text(encoding="utf-8")
    ast.parse(source)


def test_app_has_single_sim_form_and_calibration_controls():
    source = APP_PATH.read_text(encoding="utf-8")

    # Active main() is the final def main() -> None: definition in app.py
    main_idx = source.rindex("def main() -> None:")
    main_src = source[main_idx:]

    assert main_src.count("st.form(key=form_key)") == 1
    assert 'form_key = f"sim_form_{primary_geoid}_{widget_rev_tag}"' in main_src
    assert 'st.expander(\n                    "Calibrate Project Inputs & Sensitivity"' in main_src
    assert '"Capital Investment ($M)"' in main_src
    assert '"Direct Jobs"' in main_src
    assert '"Multiplier Scale"' in main_src
    assert '"Local Capture Share (%)"' in main_src
    assert '"Municipal Tax Abatement (%)"' in main_src
    assert '"Abatement Term (Years)"' in main_src
    assert '"Upfront Job Creation Grant ($)"' in main_src
    assert '"Paid-For Infrastructure Outlay ($)"' in main_src
    assert '"Public Incentive & Net Fiscal ROI"' in main_src
    assert '"Show Low / Base / High Sensitivity Band"' in main_src
    assert '"Reset to Preset Defaults"' in main_src
    assert "st.session_state.tract_input_overrides = {}" in main_src
    assert "overrides=active_tract_overrides" in main_src
    assert "tract_input_overrides=st.session_state.tract_input_overrides" in main_src

    # Preserve existing impact tabs alongside Scenario Comparison
    assert '"Local Host Impact"' in main_src
    assert '"Regional Halo Impact"' in main_src
    assert '"Temporal Impact Horizon"' in main_src

    # Unreachable tract_input_overrides session-state init outside active main() must not exist
    before_main = source[:main_idx]
    assert "st.session_state.tract_input_overrides = {}" not in before_main


def test_app_preserves_overrides_across_snapshot_load_and_url_sync():
    source = APP_PATH.read_text(encoding="utf-8")
    main_idx = source.rindex("def main() -> None:")
    main_src = source[main_idx:]

    # Snapshot load restores overrides and bumps global calibration revision to reset widget state
    assert "include_overrides=True" in main_src
    assert "st.session_state.tract_input_overrides = loaded_overrides" in main_src
    assert 'st.session_state["_cal_global_rev"]' in main_src
    for prefix in (
        "cal_capex_",
        "cal_direct_",
        "cal_mult_",
        "cal_local_cap_",
        "cal_abatement_pct_",
        "cal_abatement_years_",
        "cal_job_grant_",
        "cal_infra_outlay_",
        "cal_sens_toggle_",
        "sim_anchors_",
    ):
        assert f'f"{prefix}{{primary_geoid}}_{{widget_rev_tag}}"' in main_src

    # URL hydration & GEOID validation restore overrides and sensitivity toggle
    assert (
        'st.session_state["tract_input_overrides"] = hydrated["tract_input_overrides"]' in main_src
    )
    assert (
        'st.session_state["show_sensitivity_band"] = bool(hydrated["show_sensitivity_band"])'
        in main_src
    )
    assert "st.session_state.tract_input_overrides = validated_overrides" in main_src

    # Both encode_scenario_url_state calls pass overrides and show_sensitivity_band
    assert main_src.count("show_sensitivity_band=bool(st.session_state.show_sensitivity_band)") >= 2
