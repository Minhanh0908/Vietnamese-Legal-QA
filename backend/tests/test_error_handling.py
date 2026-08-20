import pytest

import history
from brain import _parse_llm_response, detect_route
from errors import LLMError, RetrievalError
from history import get_or_create_conversation_id, load_recent_messages, save_message
from search_document import combine_search
from search_document.reranking import BGEReranker


def test_bm25_uses_query_signature_and_reaches_fusion(monkeypatch):
    class FakeBGE:
        def search(self, query, limit):
            return [{"chunk_id": "bge", "score": 0.8}]

    calls = []

    def fake_bm25(query, top_k):
        calls.append((query, top_k))
        return [{"chunk_id": "bm25", "score": 0.9}]

    monkeypatch.setattr(combine_search, "_get_bge", lambda: FakeBGE())
    monkeypatch.setattr(combine_search, "search_bm25", fake_bm25)

    results = combine_search.CombinedSearch().search("question", top_k=2)

    assert calls == [("question", 100)]
    assert {result["chunk_id"] for result in results} == {"bge", "bm25"}


def test_fusion_raises_when_both_legs_fail(monkeypatch):
    class BrokenBGE:
        def search(self, query, limit):
            raise RuntimeError("bge down")

    def broken_bm25(query, top_k):
        raise RuntimeError("bm25 down")

    monkeypatch.setattr(combine_search, "_get_bge", lambda: BrokenBGE())
    monkeypatch.setattr(combine_search, "search_bm25", broken_bm25)

    with pytest.raises(RetrievalError):
        combine_search.CombinedSearch().search("question")


def test_fusion_degrades_when_one_leg_fails(monkeypatch):
    class FakeBGE:
        def search(self, query, limit):
            return [{"chunk_id": "bge", "score": 0.8}]

    def broken_bm25(query, top_k):
        raise RuntimeError("bm25 down")

    monkeypatch.setattr(combine_search, "_get_bge", lambda: FakeBGE())
    monkeypatch.setattr(combine_search, "search_bm25", broken_bm25)

    results = combine_search.CombinedSearch().search("question")

    assert [result["chunk_id"] for result in results] == ["bge"]


def test_reranker_skips_unmatched_results(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "results": [
                    {"document": "known", "score": 0.9},
                    {"document": "unknown", "score": 0.8},
                ]
            }

    monkeypatch.setattr(
        "search_document.reranking.requests.post",
        lambda *args, **kwargs: FakeResponse(),
    )

    results = BGEReranker().rerank(
        "question",
        [{"content": "known", "chunk_id": "chunk-1"}],
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk-1"
    assert results[0]["rerank_score"] == 0.9


def test_parse_llm_response_good_json():
    answer, used_docs = _parse_llm_response(
        '{"answer": "valid", "used_chunks": [1]}',
        [{"chunk_id": "one"}, {"chunk_id": "two"}],
    )

    assert answer == "valid"
    assert used_docs == [{"chunk_id": "one"}]


@pytest.mark.parametrize(
    "raw",
    ['["not", "an", "object"]', '{"used_chunks": [1]}'],
)
def test_parse_llm_response_invalid_shape_falls_back(raw):
    docs = [{"chunk_id": "one"}]

    answer, used_docs = _parse_llm_response(raw, docs)

    assert answer == raw
    assert used_docs == docs


def test_parse_llm_response_ignores_bad_used_chunks():
    answer, used_docs = _parse_llm_response(
        '{"answer": "valid", "used_chunks": [1, 0, 3, "2", true]}',
        [{"chunk_id": "one"}, {"chunk_id": "two"}],
    )

    assert answer == "valid"
    assert used_docs == [{"chunk_id": "one"}]


def test_detect_route_defaults_to_legal_on_router_failure(monkeypatch):
    def broken_openai(*args, **kwargs):
        raise LLMError("offline")

    monkeypatch.setattr(
        "brain._call_openai", broken_openai,
    )

    assert detect_route([], "legal question") == "legal"


def test_detect_route_defaults_to_chitchat_on_unparseable_output(monkeypatch):
    monkeypatch.setattr("brain._call_openai", lambda *args, **kwargs: "unclear")

    assert detect_route([], "hello") == "chitchat"


class BrokenCollection:
    def find(self, *args, **kwargs):
        raise history.PyMongoError("mongo down")

    def insert_one(self, doc):
        raise history.PyMongoError("mongo down")


def test_history_load_degrades_on_mongo_failure(monkeypatch):
    monkeypatch.setattr(history, "_col", BrokenCollection())

    assert load_recent_messages("conversation") == []


def test_history_save_degrades_on_mongo_failure(monkeypatch):
    monkeypatch.setattr(history, "_col", BrokenCollection())

    assert save_message("conversation", "bot", "user", "message", True) is False


def test_conversation_id_falls_back_on_redis_failure(monkeypatch):
    class BrokenRedis:
        def get(self, key):
            raise history.RedisError("redis down")

    monkeypatch.setattr(history, "_redis", BrokenRedis())

    assert get_or_create_conversation_id("bot", "user")
