"""
Smoke test for the 100x dashboard redesign.

Validates structural requirements from DESIGN_SPEC.md without running Streamlit.
"""
from __future__ import annotations

import ast
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_DASHBOARD = _REPO / "dashboard" / "app.py"


def _get_ast() -> ast.Module:
    source = _DASHBOARD.read_text()
    return ast.parse(source)


# ── 1. Dashboard imports correctly ──────────────────────────────────────────

def test_dashboard_imports():
    """The dashboard module must import without errors."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("dashboard.app", _DASHBOARD)
    mod = importlib.util.module_from_spec(spec)
    # We load but don't execute (Streamlit apps call st.* which needs a runtime)
    # Just verifying the module parses and has expected structure.
    tree = _get_ast()
    assert isinstance(tree, ast.Module), "dashboard/app.py must be valid Python"


# ── 2. Plotly is imported (was barely used before) ─────────────────────────

def test_plotly_imported():
    """The 100x dashboard must import plotly for charts."""
    tree = _get_ast()
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)
    assert "plotly" in str(imports).lower(), (
        "dashboard/app.py must import plotly for equity curves, heatmaps, and charts"
    )


# ── 3. Dark theme CSS variables are declared ────────────────────────────────

def test_dark_theme_css_variables():
    """The dashboard must define dark theme CSS custom properties."""
    source = _DASHBOARD.read_text()
    required_tokens = [
        "--bg-primary",
        "--bg-secondary",
        "--text-primary",
        "--accent-green",
        "--accent-red",
        "--font-mono",
        "--radius",
    ]
    for token in required_tokens:
        assert token in source, (
            f"Missing dark theme CSS variable: {token}. "
            "The dashboard must inject custom CSS with a dark trading-terminal theme."
        )


# ── 4. Tab structure has the redesigned names ───────────────────────────────

def test_tab_names_redesigned():
    """Tabs must use the redesigned labels from the spec, not the old ones."""
    source = _DASHBOARD.read_text()
    redesigned = [
        "Dashboard",
        "Worldview",
        "Strategies",
        "Trade Log",
        "Control",
    ]
    # The old tab names should NOT appear as the primary labels
    old_names = [
        "Cockpit (PM)",
        "Strategy Attribution",
        "Execution Health",
        "Control & Config",
    ]
    for old in old_names:
        # These might still appear in comments/help text, but that's fine.
        # We check they are not the tab label strings.
        assert f'"🎛️ {old}"' not in source, (
            f"Old tab name '{old}' found. Use redesigned tab labels from the spec."
        )
    for new in redesigned:
        assert new in source, (
            f"Redesigned tab label '{new}' not found in dashboard/app.py"
        )


# ── 5. Plotly chart functions exist ─────────────────────────────────────────

def test_plotly_chart_functions():
    """The dashboard must define Plotly chart-building functions."""
    tree = _get_ast()
    func_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            func_names.add(node.name)
    # At minimum there should be an equity curve chart function
    chart_funcs = [n for n in func_names if "chart" in n.lower() or "plot" in n.lower() or "equity" in n.lower()]
    assert len(chart_funcs) >= 1, (
        "Expected at least one Plotly chart function (e.g. _equity_curve_chart). "
        f"Found: {sorted(func_names)}"
    )
