import ast
from pathlib import Path

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _parse_app():
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            main_source = ast.get_source_segment(source, node) or source
            return main_source, node
    return source, tree


def test_layer_control_is_collapsed_by_default():
    _, tree = _parse_app()
    layer_control_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "LayerControl":
                layer_control_calls.append(node)

    # PR #23 intentionally removes the duplicate non-persistent Folium LayerControl
    # from the map canvas in favor of a single persistent sidebar Map Overlays panel.
    assert len(layer_control_calls) == 0


def test_overlay_layer_names_are_concise():
    source = APP_PATH.read_text(encoding="utf-8")
    module_tree = ast.parse(source)
    target_funcs = {
        "build_cached_base_folium_map",
        "build_cached_permits_heatmap_group",
        "build_dynamic_session_feature_groups",
        "main",
    }
    layer_names = []
    for node in module_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in target_funcs:
            for call in ast.walk(node):
                if not isinstance(call, ast.Call):
                    continue
                func = call.func
                func_name = (
                    func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
                )
                if func_name in {"GeoJson", "FeatureGroup", "HeatMap"}:
                    for kw in call.keywords:
                        if (
                            kw.arg == "name"
                            and isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, str)
                            and kw.value.value != "Trade-Area Ring"
                        ):
                            if kw.value.value not in layer_names:
                                layer_names.append(kw.value.value)
                elif func_name == "build_cached_overlay_feature_group" and len(call.args) >= 2:
                    arg = call.args[1]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if arg.value not in layer_names:
                            layer_names.append(arg.value)

    assert len(layer_names) == 7
    for name in layer_names:
        assert len(name) <= 30, f"Overlay layer name too long ({len(name)} chars): {name}"


def test_colormap_is_rendered_in_responsive_expander_instead_of_map_canvas():
    source, _ = _parse_app()
    assert "colormap.add_to(m)" not in source
    assert "st.expander(" in source
    assert "max-width: 100%" in source
    assert "Absolute Statewide Scale" not in source
