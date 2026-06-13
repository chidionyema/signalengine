"""T-BND — determinism boundary guard (spec Part 7, hard rule #1).

The numeric backtest/validation core never calls an LLM live. This test statically scans the
numeric-core packages and asserts none of them import an LLM/agent client. Enforced
mechanically so the rule cannot erode silently.

This is a source-level AST scan (no imports executed), so it runs even before deps install.
"""

from __future__ import annotations

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PKG = _REPO_ROOT / "signal_engine"

# Packages that MUST stay deterministic — no live LLM calls.
NUMERIC_CORE = [
    "features",
    "strategies",
    "costs",
    "validation",
    "portfolio",
    "signals",
]

# Import roots that signal a live LLM / agent client.
FORBIDDEN_PREFIXES = (
    "openai",
    "anthropic",
    "google.generativeai",
    "google.genai",
    "genai",
    "mistralai",
    "cohere",
    "ollama",
    "langchain",
    "litellm",
    "signal_engine.agents",  # the future build-time/run-time agent clients live here
)


def _imported_names(source: str) -> set[str]:
    names: set[str] = set()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def _numeric_core_files() -> list[Path]:
    files: list[Path] = []
    for sub in NUMERIC_CORE:
        d = _PKG / sub
        if d.exists():
            files.extend(d.rglob("*.py"))
    return files


def test_numeric_core_has_no_llm_imports() -> None:
    offenders: list[str] = []
    for path in _numeric_core_files():
        for name in _imported_names(path.read_text()):
            if name.startswith(FORBIDDEN_PREFIXES):
                offenders.append(f"{path.relative_to(_REPO_ROOT)} imports {name!r}")
    assert not offenders, "Determinism boundary violated:\n" + "\n".join(offenders)
