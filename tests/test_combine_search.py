import pytest

from search_document import combine_search


class FakeBGE:
    def __init__(self, results=(), error=None):
        self.results = list(results)
        self.error = error
        self.calls = []

    def search(self, query, limit=30):
        self.calls.append((query, limit))
        if self.error is not None:
            raise self.error
        return self.results


@pytest.fixture(autouse=True)
def reset_singleton():
    combine_search._bge_instance = None
    yield
    combine_search._bge_instance = None


@pytest.fixture
def retriever(monkeypatch):
    """CombinedSearch with a stubbed BGE backend and a no-op BM25 backend."""
    monkeypatch.setattr(combine_search, "BGESearch", FakeBGE)
    monkeypatch.setattr(combine_search, "search_bm25", lambda query, top_k=100: [])
    return combine_search.CombinedSearch()


def _result(chunk_id, score):
    return {"chunk_id": chunk_id, "score": score, "content": f"doc {chunk_id}"}


def test_get_bge_returns_cached_singleton(monkeypatch):
    monkeypatch.setattr(combine_search, "BGESearch", FakeBGE)
    assert combine_search._get_bge() is combine_search._get_bge()


def test_normalize_maps_scores_to_unit_range():
    results = [_result("a", 2.0), _result("b", 4.0), _result("c", 6.0)]
    normalized = combine_search.CombinedSearch._normalize(results)
    assert [r["norm"] for r in normalized] == [0.0, 0.5, 1.0]


def test_normalize_identical_scores_become_one():
    results = [_result("a", 3.0), _result("b", 3.0)]
    assert [r["norm"] for r in combine_search.CombinedSearch._normalize(results)] == [1.0, 1.0]


def test_normalize_empty_list():
    assert combine_search.CombinedSearch._normalize([]) == []


def test_default_alpha(retriever):
    assert retriever.alpha == 0.7


def test_search_passes_query_to_both_backends(monkeypatch):
    monkeypatch.setattr(combine_search, "BGESearch", FakeBGE)
    bm25_calls = []

    def fake_bm25(query, top_k=100):
        bm25_calls.append((query, top_k))
        return []

    monkeypatch.setattr(combine_search, "search_bm25", fake_bm25)
    retriever = combine_search.CombinedSearch()
    retriever.search("thủ tục đăng ký kết hôn")

    assert retriever.bge.calls == [("thủ tục đăng ký kết hôn", 100)]
    assert bm25_calls == [("thủ tục đăng ký kết hôn", 100)]


def test_search_fuses_scores_of_shared_chunks(monkeypatch):
    monkeypatch.setattr(combine_search, "BGESearch", FakeBGE)
    monkeypatch.setattr(
        combine_search, "search_bm25",
        lambda query, top_k=100: [_result("shared", 10.0), _result("bm25_only", 5.0)],
    )
    retriever = combine_search.CombinedSearch(alpha=0.5)
    retriever.bge.results = [_result("shared", 0.8), _result("bge_only", 0.4)]

    results = retriever.search("q")
    by_id = {r["chunk_id"]: r for r in results}

    assert by_id["shared"]["final_score"] == pytest.approx(1.0)
    assert by_id["bge_only"]["final_score"] == pytest.approx(0.0)
    assert by_id["bm25_only"]["final_score"] == pytest.approx(0.0)
    assert len(results) == 3


def test_search_applies_alpha_weighting(monkeypatch):
    monkeypatch.setattr(combine_search, "BGESearch", FakeBGE)
    monkeypatch.setattr(
        combine_search, "search_bm25",
        lambda query, top_k=100: [_result("bm25_only", 1.0)],
    )
    retriever = combine_search.CombinedSearch(alpha=0.7)
    retriever.bge.results = [_result("bge_only", 1.0)]

    by_id = {r["chunk_id"]: r for r in retriever.search("q")}
    assert by_id["bge_only"]["final_score"] == pytest.approx(0.7)
    assert by_id["bm25_only"]["final_score"] == pytest.approx(0.3)


def test_search_sorts_descending_and_truncates_to_top_k(monkeypatch):
    monkeypatch.setattr(combine_search, "BGESearch", FakeBGE)
    monkeypatch.setattr(combine_search, "search_bm25", lambda query, top_k=100: [])
    retriever = combine_search.CombinedSearch()
    retriever.bge.results = [_result(f"c{i}", float(i)) for i in range(5)]

    results = retriever.search("q", top_k=3)
    scores = [r["final_score"] for r in results]

    assert [r["chunk_id"] for r in results] == ["c4", "c3", "c2"]
    assert scores == sorted(scores, reverse=True)


def test_search_survives_bge_failure(monkeypatch):
    monkeypatch.setattr(combine_search, "BGESearch", FakeBGE)
    monkeypatch.setattr(
        combine_search, "search_bm25",
        lambda query, top_k=100: [_result("bm25_only", 1.0)],
    )
    retriever = combine_search.CombinedSearch()
    retriever.bge.error = RuntimeError("qdrant down")

    results = retriever.search("q")
    assert [r["chunk_id"] for r in results] == ["bm25_only"]


def test_search_survives_bm25_failure(monkeypatch):
    monkeypatch.setattr(combine_search, "BGESearch", FakeBGE)

    def failing_bm25(query, top_k=100):
        raise RuntimeError("elasticsearch down")

    monkeypatch.setattr(combine_search, "search_bm25", failing_bm25)
    retriever = combine_search.CombinedSearch()
    retriever.bge.results = [_result("bge_only", 1.0)]

    results = retriever.search("q")
    assert [r["chunk_id"] for r in results] == ["bge_only"]


def test_search_returns_empty_when_both_backends_fail(monkeypatch):
    monkeypatch.setattr(combine_search, "BGESearch", FakeBGE)

    def failing_bm25(query, top_k=100):
        raise RuntimeError("elasticsearch down")

    monkeypatch.setattr(combine_search, "search_bm25", failing_bm25)
    retriever = combine_search.CombinedSearch()
    retriever.bge.error = RuntimeError("qdrant down")

    assert retriever.search("q") == []
