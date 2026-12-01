"""Every module must import on a plain ``pip install rag-integration``, without any extra."""

from __future__ import annotations

from mloda.testing.import_isolation import assert_imports_with_base_deps, base_import_names


def test_every_module_imports_with_base_dependencies_only() -> None:
    assert_imports_with_base_deps("rag_integration", base_import_names("rag-integration"))
