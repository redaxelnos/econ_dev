import ast
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import a11y_helpers


def test_build_heading_html_decouples_semantic_and_visual_levels():
    html_out = a11y_helpers.build_heading_html("Tract Inspector", level=2, visual_level=3)
    assert html_out == '<h2 class="a11y-heading a11y-h3">Tract Inspector</h2>'

    phase_out = a11y_helpers.build_heading_html("Phase 1", level=3, visual_level=4)
    assert phase_out == '<h3 class="a11y-heading a11y-h4">Phase 1</h3>'


def test_live_region_polite_announcement():
    fake_placeholder = MagicMock()
    fake_container = MagicMock()
    fake_container.empty.return_value = fake_placeholder

    region = a11y_helpers.mount_live_region("econ-sim-status", politeness="polite", container=fake_container)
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
    assert "mount_live_region(\"econ-sim-status\"" in source
    assert "mount_live_region(\"econ-kpi-status\"" in source
    assert "mount_live_region(\"econ-alert-status\"" in source

    heading_levels = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "render_heading":
            for kw in node.keywords:
                if kw.arg == "level" and isinstance(kw.value, ast.Constant):
                    heading_levels.append(kw.value.value)
    assert 2 in heading_levels
    assert 3 in heading_levels
    assert 4 not in heading_levels
