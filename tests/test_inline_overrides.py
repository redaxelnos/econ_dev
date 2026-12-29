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

    assert main_src.count('st.form(key=f"sim_form_{primary_geoid}")') == 1
    assert 'st.expander(\n                    "Calibrate Project Inputs & Sensitivity"' in main_src
    assert '"Capital Investment ($M)"' in main_src
    assert '"Direct Jobs"' in main_src
    assert '"Multiplier Scale"' in main_src
    assert '"Local Capture Share (%)"' in main_src
    assert '"Show Low / Base / High Sensitivity Band"' in main_src
    assert '"Reset to Preset Defaults"' in main_src
    assert "st.session_state.tract_input_overrides = {}" in main_src
    assert "overrides=active_tract_overrides" in main_src
    assert "tract_input_overrides=st.session_state.tract_input_overrides" in main_src

    # Preserve existing 3-tab layout unchanged
    assert 'st.tabs(["Local Host Impact", "Regional Halo Impact", "Temporal Impact Horizon"])' in main_src

    # Unreachable tract_input_overrides fragment outside active main() must be removed
    before_main = source[:main_idx]
    assert 'st.session_state.tract_input_overrides = {}' not in before_main
    assert "tot_direct_pre = float(override_dict[\"direct\"])" not in before_main
