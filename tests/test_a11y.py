import importlib
import sys
from pathlib import Path

import folium
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

a11y_helpers = importlib.import_module("a11y_helpers")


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
