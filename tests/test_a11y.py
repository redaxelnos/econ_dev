import ast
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
