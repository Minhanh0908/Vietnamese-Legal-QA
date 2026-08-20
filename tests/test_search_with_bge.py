import pytest

from search_document import search_with_bge


class FakeResponse:
    def __init__(self, payload=None, error=None):
        self._payload = payload or {}
        self._error = error

    def raise_for_status(self):
        if self._error is not None:
            raise self._error

    def json(self):
        return self._payload


class FakeQdrant:
    def __init__(self, points=()):
        self.points = list(points)
        self.calls = []

    def query_points(self, collection, **kwargs):
        self.calls.append((collection, kwargs))
        return type("Result", (), {"points": self.points})


def _point(score, **payload):
    return type("Point", (), {"score": score, "payload": payload})


@pytest.fixture
def searcher(monkeypatch):
    monkeypatch.setattr(
        search_with_bge, "QdrantClient",
        lambda url=None, api_key=None: FakeQdrant(),
    )
    return search_with_bge.BGESearch()


def test_init_uses_configured_collection_and_api(searcher):
    assert searcher.collection == search_with_bge.QDRANT_COLLECTION
    assert searcher.api_url == search_with_bge.BGE_API_URL


def test_encode_returns_dense_and_sparse_vectors(monkeypatch, searcher):
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured.update(url=url, json=json, timeout=timeout)
        return FakeResponse({
            "dense": [0.1, 0.2],
            "sparse_indices": [3, 7],
            "sparse_values": [0.5, 0.8],
        })

    monkeypatch.setattr(search_with_bge.requests, "post", fake_post)
    dense, indices, values = searcher._encode("câu hỏi")

    assert (dense, indices, values) == ([0.1, 0.2], [3, 7], [0.5, 0.8])
    assert captured["url"] == f"{searcher.api_url}/embed"
    assert captured["json"] == {"query": "câu hỏi"}
    assert captured["timeout"] == 30


def test_encode_propagates_http_error(monkeypatch, searcher):
    monkeypatch.setattr(
        search_with_bge.requests, "post",
        lambda *a, **k: FakeResponse(error=RuntimeError("502")),
    )
    with pytest.raises(RuntimeError):
        searcher._encode("câu hỏi")


def test_search_maps_points_and_passes_limit(monkeypatch, searcher):
    searcher.client = FakeQdrant([
        _point(0.9, chunk_id="c1", law_title="ND 10", path_string="Điều 5",
               content="Nội dung", url="https://a.vn"),
        _point(0.4, chunk_id="c2"),
    ])
    monkeypatch.setattr(
        searcher, "_encode",
        lambda q: ([0.1], [1], [0.5]),
    )

    results = searcher.search("câu hỏi", limit=11)

    assert [r["rank"] for r in results] == [1, 2]
    assert results[0] == {
        "rank": 1, "score": 0.9, "chunk_id": "c1", "law_title": "ND 10",
        "path": "Điều 5", "content": "Nội dung", "url": "https://a.vn",
    }
    assert results[1]["law_title"] == ""

    collection, kwargs = searcher.client.calls[0]
    assert collection == searcher.collection
    assert kwargs["limit"] == 11
    assert len(kwargs["prefetch"]) == 2
    assert kwargs["with_payload"] is True


def test_search_returns_empty_list_when_no_points(monkeypatch, searcher):
    searcher.client = FakeQdrant([])
    monkeypatch.setattr(searcher, "_encode", lambda q: ([0.1], [1], [0.5]))
    assert searcher.search("câu hỏi") == []
