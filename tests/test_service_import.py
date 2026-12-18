from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SERVICE_PATH = REPO_ROOT / "src" / "ragkb" / "service.py"


def test_service_module_source_compiles() -> None:
    source = SERVICE_PATH.read_text(encoding="utf-8")
    compile(source, str(SERVICE_PATH), "exec")


def test_service_module_does_not_eagerly_import_langgraph() -> None:
    source = SERVICE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    top_level_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.add(node.module)

    assert "ragkb.graph.workflow" not in top_level_imports
