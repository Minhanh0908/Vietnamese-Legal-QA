import importlib
import sys
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def app_module():
    """Import app.py with its retriever/reranker singletons stubbed out."""
    with patch("search_document.combine_search.CombinedSearch", MagicMock()), \
         patch("search_document.reranking.BGEReranker", MagicMock()):
        sys.modules.pop("app", None)
        module = importlib.import_module("app")
    yield module
    sys.modules.pop("app", None)


@pytest.fixture
def client(app_module):
    return TestClient(app_module.app)


@pytest.fixture(autouse=True)
def stub_pipeline(app_module, monkeypatch, docs):
    """Neutral stubs for every external call made by the endpoints."""
    app_module._retriever.reset_mock(return_value=True, side_effect=True)
    app_module._reranker.reset_mock(return_value=True, side_effect=True)
    app_module._retriever.search.return_value = docs
    app_module._reranker.rerank.return_value = docs

    saved = []
    monkeypatch.setattr(app_module, "get_or_create_conversation_id", lambda bot, user: "conv1")
    monkeypatch.setattr(
        app_module, "save_message",
        lambda conv, bot, user, message, is_user: saved.append((conv, message, is_user)),
    )
    monkeypatch.setattr(app_module, "load_recent_messages", lambda conv, limit=10: [])
    monkeypatch.setattr(app_module, "detect_route", lambda history, message: "chitchat")
    monkeypatch.setattr(app_module, "rewrite_query", lambda history, message: message)
    monkeypatch.setattr(app_module, "generate_answer", lambda q, d, h: ("Trả lời", d[:1]))
    monkeypatch.setattr(app_module, "chitchat_answer", lambda message: "Chào bạn")
    return saved


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def test_format_source_rounds_score_and_sets_rank(app_module, docs):
    source = app_module._format_source({**docs[0], "rerank_score": 0.123456}, 2)
    assert source["rank"] == 2
    assert source["rerank_score"] == 0.1235
    assert source["chunk_id"] == "c1"
    assert source["url"] == "https://example.vn/nd10"


def test_format_source_defaults_for_missing_fields(app_module):
    source = app_module._format_source({}, 1)
    assert source == {
        "rank": 1, "rerank_score": 0, "chunk_id": "", "law_title": "",
        "path": "", "content": "", "url": "",
    }


# ---------------------------------------------------------------------------
# GET /
# ---------------------------------------------------------------------------

def test_root_health_check(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# POST /retrieval
# ---------------------------------------------------------------------------

def test_retrieval_returns_ranked_results(client, app_module, docs):
    response = client.post("/retrieval", json={"query": "thủ tục", "top_k_search": 7, "top_k_rerank": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "thủ tục"
    assert [r["rank"] for r in body["results"]] == [1, 2, 3]
    assert [r["chunk_id"] for r in body["results"]] == ["c1", "c2", "c3"]
    app_module._retriever.search.assert_called_once_with("thủ tục", top_k=7)
    app_module._reranker.rerank.assert_called_once_with("thủ tục", docs, top_k=2)


def test_retrieval_uses_config_defaults(client, app_module):
    client.post("/retrieval", json={"query": "thủ tục"})
    assert app_module._retriever.search.call_args.kwargs["top_k"] == app_module.TOP_K_SEARCH
    assert app_module._reranker.rerank.call_args.kwargs["top_k"] == app_module.TOP_K_RERANK


def test_retrieval_requires_query(client):
    assert client.post("/retrieval", json={}).status_code == 422


def test_retrieval_returns_500_on_backend_error(client, app_module):
    app_module._retriever.search.side_effect = RuntimeError("elasticsearch down")
    response = client.post("/retrieval", json={"query": "thủ tục"})
    assert response.status_code == 500
    assert "elasticsearch down" in response.json()["detail"]


# ---------------------------------------------------------------------------
# POST /chat/complete
# ---------------------------------------------------------------------------

def test_complete_chitchat_returns_no_sources(client, stub_pipeline):
    response = client.post("/chat/complete", json={"user_id": "u1", "message": "Xin chào"})
    assert response.status_code == 200
    assert response.json() == {"role": "assistant", "content": "Chào bạn", "sources": []}
    assert stub_pipeline == [("conv1", "Xin chào", True), ("conv1", "Chào bạn", False)]


def test_complete_legal_returns_only_used_sources(client, app_module, monkeypatch, docs):
    monkeypatch.setattr(app_module, "detect_route", lambda history, message: "legal")
    monkeypatch.setattr(app_module, "generate_answer", lambda q, d, h: ("Trả lời pháp lý", [d[1]]))

    response = client.post("/chat/complete", json={"user_id": "u1", "message": "Thủ tục kết hôn?"})
    body = response.json()

    assert body["content"] == "Trả lời pháp lý"
    assert [s["chunk_id"] for s in body["sources"]] == ["c2"]
    assert body["sources"][0]["rank"] == 1


def test_complete_legal_uses_rewritten_query_for_retrieval(client, app_module, monkeypatch):
    monkeypatch.setattr(app_module, "detect_route", lambda history, message: "legal")
    monkeypatch.setattr(app_module, "rewrite_query", lambda history, message: "câu hỏi độc lập")

    client.post("/chat/complete", json={"user_id": "u1", "message": "còn thủ tục?"})

    assert app_module._retriever.search.call_args.args[0] == "câu hỏi độc lập"
    assert app_module._reranker.rerank.call_args.args[0] == "câu hỏi độc lập"


def test_complete_drops_current_message_from_history(client, app_module, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        app_module, "load_recent_messages",
        lambda conv, limit=10: [
            {"role": "user", "content": "cũ"},
            {"role": "assistant", "content": "đáp cũ"},
            {"role": "user", "content": "mới"},
        ],
    )

    def fake_route(history, message):
        seen["history"] = history
        return "chitchat"

    monkeypatch.setattr(app_module, "detect_route", fake_route)
    client.post("/chat/complete", json={"user_id": "u1", "message": "mới"})

    assert seen["history"] == [
        {"role": "user", "content": "cũ"},
        {"role": "assistant", "content": "đáp cũ"},
    ]


def test_complete_default_bot_id(client, app_module, monkeypatch):
    seen = {}

    def fake_conversation_id(bot, user):
        seen["bot"] = bot
        return "conv1"

    monkeypatch.setattr(app_module, "get_or_create_conversation_id", fake_conversation_id)
    client.post("/chat/complete", json={"user_id": "u1", "message": "Xin chào"})
    assert seen["bot"] == "bot_Legal_VN"


@pytest.mark.parametrize("payload", [
    {"user_id": "", "message": "Xin chào"},
    {"user_id": "u1", "message": ""},
])
def test_complete_rejects_empty_fields(client, payload):
    response = client.post("/chat/complete", json=payload)
    assert response.status_code == 400
    assert "bắt buộc" in response.json()["detail"]


def test_complete_requires_user_id_field(client):
    assert client.post("/chat/complete", json={"message": "Xin chào"}).status_code == 422


@pytest.mark.parametrize("empty_answer", ["", "   "])
def test_complete_guards_against_empty_answer(client, app_module, monkeypatch, stub_pipeline, empty_answer):
    monkeypatch.setattr(app_module, "chitchat_answer", lambda message: empty_answer)
    response = client.post("/chat/complete", json={"user_id": "u1", "message": "Xin chào"})
    content = response.json()["content"]
    assert "hệ thống đang gặp sự cố" in content.lower()
    assert stub_pipeline[-1] == ("conv1", content, False)
