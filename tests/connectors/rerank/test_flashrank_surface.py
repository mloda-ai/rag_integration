"""Honest-surface lock for :class:`FlashRankReranker`.

Imports the class only (no FlashRank model, no network), so it always runs on
CI: it pins the backend's honest surface, that it advertises no model option it
would then ignore. The model-running contract test lives in
``test_flashrank_reranker.py`` and is CI-skipped on model download.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rag_integration.feature_groups.connectors.rerank.flashrank_reranker import FlashRankReranker


def test_no_model_option_advertised() -> None:
    """The model is fixed to ``DEFAULT_MODEL``; no model option is exposed, so the
    backend never advertises a knob it cannot honor (the base ``_rank`` contract
    passes no options)."""
    advertised = {key for key in FlashRankReranker.PROPERTY_MAPPING if "model" in key.lower()}
    assert not advertised, f"FlashRankReranker must not advertise a model option: {advertised}"
    assert FlashRankReranker.DEFAULT_MODEL == "ms-marco-TinyBERT-L-2-v2"


def test_flashrank_uses_the_user_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first load selects the per-user model directory. Later calls reuse the ranker."""
    ranker = Mock()
    monkeypatch.setitem(sys.modules, "flashrank", SimpleNamespace(Ranker=ranker))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(FlashRankReranker, "_ranker", None)

    assert FlashRankReranker._get_ranker() is FlashRankReranker._get_ranker()
    ranker.assert_called_once_with(
        model_name=FlashRankReranker.DEFAULT_MODEL, cache_dir=str(tmp_path / "rag_integration" / "flashrank")
    )
