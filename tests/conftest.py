"""
Shared pytest fixtures.

Backend modules use flat imports (``from config import ...``), so both
``backend`` and ``backend/src`` are added to ``sys.path``. Heavy optional
dependencies that are irrelevant for unit tests (Vietnamese tokenizer,
Streamlit) are replaced by lightweight stubs.
"""

import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Deterministic configuration: set before any module reads config.py so tests
# never depend on a developer's .env or on reachable external services.
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")
os.environ.setdefault("QDRANT_API_KEY", "test-qdrant-key")

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"

for path in (str(BACKEND), str(BACKEND / "src"), str(ROOT / "chatbot-ui")):
    if path not in sys.path:
        sys.path.insert(0, path)


def _install_underthesea_stub() -> None:
    if "underthesea" in sys.modules:
        return
    module = types.ModuleType("underthesea")

    def word_tokenize(text, format=None):
        tokens = text.split()
        return " ".join(tokens) if format == "text" else tokens

    module.word_tokenize = word_tokenize
    sys.modules["underthesea"] = module


def _install_streamlit_stub() -> None:
    if "streamlit" in sys.modules:
        return
    module = MagicMock(name="streamlit")
    module.session_state = MagicMock()
    sys.modules["streamlit"] = module


_install_underthesea_stub()
_install_streamlit_stub()


@pytest.fixture
def docs():
    """Three reranked documents as produced by the retrieval pipeline."""
    return [
        {
            "chunk_id": "c1",
            "law_title": "Nghị định 10/2020/NĐ-CP",
            "path": "Điều 5 Khoản 1",
            "content": "Nội dung điều luật 1",
            "url": "https://example.vn/nd10",
            "rerank_score": 0.91,
        },
        {
            "chunk_id": "c2",
            "law_title": "Nghị định 44/2016/NĐ-CP",
            "path": "Điều 13 Khoản 2",
            "content": "Nội dung điều luật 2",
            "url": "https://example.vn/nd44",
            "rerank_score": 0.55,
        },
        {
            "chunk_id": "c3",
            "law_title": "Luật Hôn nhân và Gia đình",
            "path": "Điều 8",
            "content": "Nội dung điều luật 3",
            "url": "https://example.vn/hngd",
            "rerank_score": 0.12,
        },
    ]
