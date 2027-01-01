import ast
import hashlib
import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock

import folium
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

a11y_helpers = importlib.import_module("a11y_helpers")


def test_build_heading_html_decouples_semantic_and_visual_levels():
    html_out = a11y_helpers.build_heading_html("Tract Inspector", level=2, visual_level=3)
    assert html_out == '<h2 class="a11y-heading a11y-h3">Tract Inspector</h2>'

    phase_out = a11y_helpers.build_heading_html("Phase 1", level=3, visual_level=4)
    assert phase_out == '<h3 class="a11y-heading a11y-h4">Phase 1</h3>'


def test_live_region_polite_announcement():
    fake_placeholder = MagicMock()
    fake_container = MagicMock()
    fake_container.empty.return_value = fake_placeholder

    region = a11y_helpers.mount_live_region(
        "econ-sim-status", politeness="polite", container=fake_container
    )
    region.announce("Simulation loaded for tract 42003010300 with 2 deployed anchor(s).")
    rendered = fake_placeholder.markdown.call_args.args[0]
    assert 'role="status"' in rendered
    assert 'aria-live="polite"' in rendered
    assert 'aria-atomic="true"' in rendered
    assert "42003010300" in rendered


def test_econ_dev_uses_shared_helpers_and_valid_heading_outline():
    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    assert "from a11y_helpers import" in source
    assert "### 📍" not in source
    assert "### 📊" not in source
    assert "#### 🎯" not in source
    assert "#### Phase " not in source
    assert 'mount_live_region("econ-sim-status"' in source
    assert 'mount_live_region("econ-kpi-status"' in source
    assert 'mount_live_region("econ-alert-status"' in source

    heading_levels = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "render_heading"
        ):
            heading_levels.extend(
                kw.value.value
                for kw in node.keywords
                if kw.arg == "level" and isinstance(kw.value, ast.Constant)
            )
    assert 2 in heading_levels
    assert 3 in heading_levels
    assert 4 not in heading_levels


def test_decorative_icon_hides_emoji_from_assistive_tech():
    rendered = a11y_helpers.decorative_icon("📍")
    assert 'aria-hidden="true"' in rendered
    assert "📍" in rendered


def test_build_accessible_table_html_formats_econ_metrics():
    df = pd.DataFrame(
        [
            {
                "GEOID": "42003010300",
                "job_growth": 42,
                "baseline_home_value": 245000,
                "Investment_Rating": "High Opportunity Hub | Net job change: +42 | High-Wage change: +18.",
            }
        ]
    )
    markup = a11y_helpers.build_accessible_table_html(
        df,
        caption="Filtered Pennsylvania Census Tracts",
        columns=["GEOID", "job_growth", "baseline_home_value", "Investment_Rating"],
        formatters={
            "job_growth": lambda v: f"{int(v):+d}",
            "baseline_home_value": lambda v: f"${int(v):,}",
        },
    )
    assert "<caption>Filtered Pennsylvania Census Tracts</caption>" in markup
    assert "+42" in markup
    assert "$245,000" in markup
    assert '<th scope="col">GEOID</th>' in markup


def test_econ_dev_marker_includes_alt_text_and_keyboard_selector():
    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "alt=marker_desc" in source
    assert "econ_keyboard_tract_selector" in source
    assert "render_viz_summary(" in source
    assert "render_accessible_table(" in source

    # Verify Folium renders alt text into Leaflet marker options
    m = folium.Map(location=[40.44, -79.99], zoom_start=12)
    marker_desc = "Simulated intervention marker for Census Tract 42003010300: Hospital"
    folium.Marker(
        location=[40.44, -79.99],
        popup="Tract 42003010300: Hospital",
        tooltip=marker_desc,
        alt=marker_desc,
        icon=folium.Icon(color="green", icon="industry", prefix="fa"),
    ).add_to(m)
    rendered = m._repr_html_()
    assert "Simulated intervention marker for Census Tract 42003010300: Hospital" in rendered


def test_a11y_helpers_has_single_inject_and_heading_definitions():
    helper_source = (REPO_ROOT / "a11y_helpers.py").read_text(encoding="utf-8")
    tree = ast.parse(helper_source)
    func_names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert func_names.count("inject_a11y_styles") == 1
    assert func_names.count("render_heading") == 1

    for theme in ("light", "dark"):
        fake_st = MagicMock()
        orig_st = a11y_helpers.st
        try:
            a11y_helpers.st = fake_st
            a11y_helpers.inject_a11y_styles(theme=theme)
        finally:
            a11y_helpers.st = orig_st
        css = fake_st.markdown.call_args.args[0]
        assert ".a11y-sr-only" in css
        assert ".a11y-h-compact" in css


def test_render_accessible_chart_renders_chart_summary_and_table():
    df = pd.DataFrame(
        {"Jobs": [10, 25]},
        index=pd.Index(["Direct", "Indirect"], name="Category"),
    )
    rendered_charts = []
    summaries = []
    tables = []

    orig_summary = a11y_helpers.render_viz_summary
    orig_table = a11y_helpers.render_accessible_table
    try:
        a11y_helpers.render_viz_summary = lambda title, summary, **kw: summaries.append(
            (title, summary, kw)
        )
        a11y_helpers.render_accessible_table = lambda data, **kw: tables.append((data.copy(), kw))
        a11y_helpers.render_accessible_chart(
            lambda: rendered_charts.append(df.copy()),
            df,
            title="Job Impact Summary",
            summary_text="Direct: 10; Indirect: 25.",
            table_caption="Job Impact Breakdown",
            key_prefix="test_chart",
            expander_label=None,
        )
    finally:
        a11y_helpers.render_viz_summary = orig_summary
        a11y_helpers.render_accessible_table = orig_table

    assert len(rendered_charts) == 1
    assert len(summaries) == 1
    assert summaries[0][0] == "Job Impact Summary"
    assert len(tables) == 1
    table_df, table_kw = tables[0]
    assert "Category" in table_df.columns
    assert table_kw["caption"] == "Job Impact Breakdown"


def test_queue_and_flush_live_announcement_across_rerun():
    fake_state = {}
    fake_placeholder = MagicMock()
    fake_container = MagicMock()
    fake_container.empty.return_value = fake_placeholder

    orig_st = a11y_helpers.st
    try:
        a11y_helpers.st = MagicMock(session_state=fake_state)
        a11y_helpers.queue_live_announcement(
            "econ_pending_sim_status", "All interventions cleared."
        )
        assert fake_state["econ_pending_sim_status"] == "All interventions cleared."

        region = a11y_helpers.mount_live_region(
            "econ-sim-status", politeness="polite", container=fake_container
        )
        flushed = a11y_helpers.flush_live_announcement(region, "econ_pending_sim_status")
        assert flushed == "All interventions cleared."
        assert "econ_pending_sim_status" not in fake_state
        rendered = fake_placeholder.markdown.call_args.args[0]
        assert 'role="status"' in rendered
        assert "All interventions cleared." in rendered
    finally:
        a11y_helpers.st = orig_st


def test_econ_dev_primary_app_a11y_wiring_and_altair_encoding():
    import altair as alt

    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    primary_end = source.index('if __name__ == "__main__":')
    primary = source[:primary_end]
    tree = ast.parse(primary)

    # Headings: no skipped #### markdown headings in primary app
    for skipped in ("#### 1.", "#### 2.", "#### 📊", "#### 📈", "#### 📅", "#### 📋", "#### 🗂️"):
        assert skipped not in primary

    # Visible labels for scenario controls
    assert 'key="new_scenario_name_input"' in primary
    assert 'key="manage_scenario_select"' in primary
    assert 'label_visibility="collapsed"' not in primary

    # Accessible charts, tables, and live regions wired
    assert "render_accessible_chart(" in primary
    assert 'key_prefix="econ_sources_table"' in primary
    assert 'key_prefix="econ_io_profiles_table"' in primary
    assert 'key_prefix="econ_scenario_comparison_table"' in primary
    assert 'key_prefix=f"econ_tract_breakdown_{scen_idx}"' in primary
    assert 'key_prefix="econ_io_breakdown_chart"' in primary
    assert 'key_prefix="econ_halo_breakdown_chart"' in primary
    assert 'key_prefix="econ_phase_timeline_chart"' in primary
    assert 'mount_live_region("econ-filter-status"' in primary
    assert '"econ_pending_sim_status"' in primary
    assert "queue_live_announcement(" in primary

    # Execute build_phase_timeline_chart from primary AST and verify multi-channel Altair spec
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "build_phase_timeline_chart"
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns = {"alt": alt, "pd": pd}
    exec(compile(mod, "<app.py>", "exec"), ns)

    tl_df = pd.DataFrame(
        {
            "Year": ["Year 1", "Year 2", "Year 3"],
            "Direct Jobs": [10, 20, 30],
            "Indirect Jobs": [5, 10, 15],
            "Induced Jobs": [3, 6, 9],
        }
    )
    chart = ns["build_phase_timeline_chart"](tl_df)
    spec = chart.to_dict()
    assert "layer" in spec and len(spec["layer"]) >= 3
    layer_marks = [
        layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]
        for layer in spec["layer"]
    ]
    assert "line" in layer_marks
    assert "point" in layer_marks
    assert "text" in layer_marks
    line_layer = next(
        layer
        for layer in spec["layer"]
        if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "line"
    )
    point_layer = next(
        layer
        for layer in spec["layer"]
        if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "point"
    )
    assert "strokeDash" in line_layer["encoding"]
    assert "shape" in point_layer["encoding"]
    assert "color" in line_layer["encoding"]


def _relative_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _linearize(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _linearize(r) + 0.7152 * _linearize(g) + 0.0722 * _linearize(b)


def _contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_econ_dev_contrast_tokens_and_click_popup_compliance():
    light_css = a11y_helpers.get_a11y_css(theme="light")
    assert "#d1d5db" not in light_css
    assert "#6c757d" in light_css
    assert _contrast_ratio("#6c757d", "#f8f9fa") >= 3.0
    assert _contrast_ratio("#6c757d", "#ffffff") >= 3.0
    assert _contrast_ratio("#1f6feb", "#ffffff") >= 3.0

    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "folium.features.GeoJsonTooltip(" not in source
    assert "folium.features.GeoJsonPopup(" in source
    assert "font-size: 12px" not in source
    assert "font-size: 0.75rem" in source
    assert "border: 1px solid rgba(0, 0, 0, 0.2)" not in source
    assert "border: 1px solid #595959" in source
    assert "linear-gradient(to right, #B2182B, #767676, #2166AC)" in source
    assert _contrast_ratio("#595959", "#f8f9fa") >= 3.0
    assert _contrast_ratio("#767676", "#f8f9fa") >= 3.0

    # Verify GeoJsonPopup renders cleanly in Folium with rem styling
    m = folium.Map(location=[40.44, -79.99], zoom_start=12)
    geojson_data = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [[-80.0, 40.4], [-79.9, 40.4], [-79.9, 40.5], [-80.0, 40.5], [-80.0, 40.4]]
                    ],
                },
                "properties": {
                    "tract_tooltip_label": "Census Tract 103 (Allegheny)",
                    "job_growth": 42,
                },
            }
        ],
    }
    folium.GeoJson(
        geojson_data,
        popup=folium.features.GeoJsonPopup(
            fields=["tract_tooltip_label", "job_growth"],
            aliases=["Census Tract:", "Total Job Growth:"],
            style="background-color: white; color: #333333; font-family: arial; font-size: 0.75rem; line-height: 1.4; padding: 0.625rem;",
        ),
    ).add_to(m)
    rendered = m._repr_html_()
    assert "bindPopup" in rendered
    assert "font-size: 0.75rem" in rendered


def test_sensitivity_tables_have_accessible_companions():
    import simulation_utils

    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert 'key_prefix="econ_local_sensitivity_table"' in source
    assert 'key_prefix="econ_halo_sensitivity_table"' in source

    sample_projection = {
        "local_jobs_created": 240.0,
        "halo_total_jobs": 115.0,
        "host_tax_lift": 1_800_000.0,
        "halo_tax_lift": 620_000.0,
    }
    for focus, caption in (
        ("local", "Local Host Impact Sensitivity Band (0.8x / 1.0x / 1.2x)"),
        ("halo", "Regional Halo Impact Sensitivity Band (0.8x / 1.0x / 1.2x)"),
    ):
        df = simulation_utils.build_sensitivity_summary_df(sample_projection, focus=focus)
        markup = a11y_helpers.build_accessible_table_html(df, caption=caption)
        assert f"<caption>{caption}</caption>" in markup
        for col in ("Metric", "Low (0.8x)", "Base (1.0x)", "High (1.2x)"):
            assert f'<th scope="col">{col}</th>' in markup


def _extract_top_level_def(source: str, func_name: str) -> str:
    lines = source.splitlines(keepends=True)
    start_idx = next(i for i, line in enumerate(lines) if line.startswith(f"def {func_name}("))
    end_idx = len(lines)
    for i in range(start_idx + 1, len(lines)):
        line = lines[i]
        if line.startswith(("def ", "class ", "@", "if __name__")):
            end_idx = i
            break
    return "".join(lines[start_idx:end_idx])


def test_phase_timeline_chart_labels_meet_wcag_aa_contrast():
    import altair as alt

    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    fn_src = _extract_top_level_def(source, "build_phase_timeline_chart")
    ns = {"alt": alt, "pd": pd}
    exec(compile(ast.parse(fn_src), "<app.py>", "exec"), ns)

    tl_df = pd.DataFrame(
        {
            "Year": ["Year 1", "Year 2", "Year 3"],
            "Construction Jobs (Temporary)": [400, 200, 0],
            "Direct Permanent Jobs": [0, 150, 300],
            "Indirect, Induced & Halo Jobs": [0, 90, 210],
        }
    )
    spec = ns["build_phase_timeline_chart"](tl_df).to_dict()
    text_layer = next(
        layer
        for layer in spec["layer"]
        if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "text"
    )
    line_layer = next(
        layer
        for layer in spec["layer"]
        if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "line"
    )
    point_layer = next(
        layer
        for layer in spec["layer"]
        if (layer["mark"] if isinstance(layer["mark"], str) else layer["mark"]["type"]) == "point"
    )
    assert "strokeDash" in line_layer["encoding"]
    assert "shape" in point_layer["encoding"]
    color_range = text_layer["encoding"]["color"]["scale"]["range"]
    assert color_range == ["#0072B2", "#007556", "#B34700"]
    for color in color_range:
        assert _contrast_ratio(color, "#ffffff") >= 4.5


def test_shareable_link_strip_uses_native_responsive_layout_and_high_contrast_border():
    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    build_src = _extract_top_level_def(source, "_build_shareable_url")
    render_src = _extract_top_level_def(source, "_render_shareable_link_strip")
    assert "components.html" not in render_src
    assert "height=96" not in render_src
    assert "#bec9c7" not in render_src
    assert 'st.container(key="shareable_link_strip")' in render_src
    assert "wrap_lines=True" in render_src
    assert "mount_live_region(" in render_src

    light_css = a11y_helpers.get_a11y_css(theme="light")
    assert ".st-key-shareable_link_strip" in light_css
    assert _contrast_ratio("#6c757d", "#ffffff") >= 3.0
    assert _contrast_ratio("#6c757d", "#f9f9ff") >= 3.0

    # Execute _build_shareable_url and _render_shareable_link_strip with mocked st
    fake_st = MagicMock()
    fake_st.context.headers = {"Host": "econ.example.com", "X-Forwarded-Proto": "https"}
    fake_container = MagicMock()
    fake_st.container.return_value.__enter__.return_value = fake_container
    fake_region = MagicMock()
    fake_mount = MagicMock(return_value=fake_region)

    ns = {
        "st": fake_st,
        "logger": MagicMock(),
        "mount_live_region": fake_mount,
    }
    exec(compile(ast.parse(build_src + "\n" + render_src), "<app.py>", "exec"), ns)

    ns["_render_shareable_link_strip"]("?region=Pittsburgh&tract=42003010300", None)
    fake_st.container.assert_called_once_with(key="shareable_link_strip")
    fake_st.code.assert_called_once_with(
        "https://econ.example.com/?region=Pittsburgh&tract=42003010300",
        language=None,
        wrap_lines=True,
    )
    fake_mount.assert_called_once_with("econ-share-link-status", politeness="polite")
    fake_region.announce.assert_called_once()

    # Fallback when headers are unavailable
    fake_st.context.headers = {}
    assert ns["_build_shareable_url"]("?region=Pittsburgh") == "?region=Pittsburgh"


def test_render_heading_clamps_out_of_range_levels():
    cases = [
        (0, "h1"),
        (-2, "h1"),
        (2, "h2"),
        (7, "h6"),
        (99, "h6"),
    ]
    for raw_level, expected_tag in cases:
        fake_container = MagicMock()
        a11y_helpers.render_heading("Section Title", level=raw_level, container=fake_container)
        fake_container.markdown.assert_called_once()
        rendered, kwargs = (
            fake_container.markdown.call_args.args[0],
            fake_container.markdown.call_args.kwargs,
        )
        assert rendered.startswith(f"<{expected_tag} ")
        assert rendered.endswith(f"</{expected_tag}>")
        assert kwargs.get("unsafe_allow_html") is True


def test_a11y_helpers_matches_synced_checksum():
    checksum_path = REPO_ROOT / "a11y_helpers.sha256"
    expected = checksum_path.read_text(encoding="utf-8").strip().split()[0]
    actual = hashlib.sha256((REPO_ROOT / "a11y_helpers.py").read_bytes()).hexdigest()
    assert actual == expected, (
        f"a11y_helpers.py checksum mismatch: expected {expected}, got {actual}. "
        "Synchronize a11y_helpers.py and a11y_helpers.sha256 across both "
        "econ_dev and national_grid_simulator."
    )
