import pytest

from search_document import reranking


class FakeResponse:
    def __init__(self, payload=None, error=None):
        self._payload = payload or {}
        self._error = error

    def raise_for_status(self):
        if self._error is not None:
            raise self._error

    def json(self):
        return self._payload


@pytest.fixture
def reranker():
    return reranking.BGEReranker()


def test_init_uses_configured_api_url(reranker):
    assert reranker.api_url == reranking.BGE_API_URL


def test_rerank_without_docs_skips_api_call(monkeypatch, reranker):
    monkeypatch.setattr(
        reranking.requests, "post",
        lambda *a, **k: pytest.fail("API must not be called for empty docs"),
    )
    assert reranker.rerank("query", []) == []


def test_rerank_orders_by_api_result_and_attaches_scores(monkeypatch, reranker):
    docs = [
        {"chunk_id": "c1", "content": "A"},
        {"chunk_id": "c2", "content": "B"},
        {"chunk_id": "c3", "content": "C"},
    ]
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured.update(url=url, json=json, timeout=timeout)
        return FakeResponse({"results": [
            {"document": "C", "score": 0.93},
            {"document": "A", "score": 0.41},
        ]})

    monkeypatch.setattr(reranking.requests, "post", fake_post)
    result = reranker.rerank("query", docs, top_k=2)

    assert [d["chunk_id"] for d in result] == ["c3", "c1"]
    assert [d["rerank_score"] for d in result] == [0.93, 0.41]
    assert captured["url"] == f"{reranker.api_url}/rerank"
    assert captured["json"] == {"query": "query", "documents": ["A", "B", "C"], "top_k": 2}
    assert captured["timeout"] == 60


def test_rerank_does_not_mutate_input_docs(monkeypatch, reranker):
    docs = [{"chunk_id": "c1", "content": "A"}]
    monkeypatch.setattr(
        reranking.requests, "post",
        lambda *a, **k: FakeResponse({"results": [{"document": "A", "score": 0.7}]}),
    )
    reranker.rerank("query", docs)
    assert "rerank_score" not in docs[0]


def test_rerank_unknown_document_yields_score_only_entry(monkeypatch, reranker):
    docs = [{"chunk_id": "c1", "content": "A"}]
    monkeypatch.setattr(
        reranking.requests, "post",
        lambda *a, **k: FakeResponse({"results": [{"document": "unseen", "score": 0.3}]}),
    )
    result = reranker.rerank("query", docs)
    assert result == [{"rerank_score": 0.3}]


def test_rerank_propagates_http_error(monkeypatch, reranker):
    monkeypatch.setattr(
        reranking.requests, "post",
        lambda *a, **k: FakeResponse(error=RuntimeError("503")),
    )
    with pytest.raises(RuntimeError):
        reranker.rerank("query", [{"chunk_id": "c1", "content": "A"}])
