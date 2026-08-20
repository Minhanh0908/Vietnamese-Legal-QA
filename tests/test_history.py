from datetime import datetime

import pytest

import history


class FakeRedis:
    def __init__(self, initial=None, error=None):
        self.store = dict(initial or {})
        self.error = error
        self.expire_calls = []
        self.set_calls = []

    def get(self, key):
        if self.error is not None:
            raise self.error
        return self.store.get(key)

    def set(self, key, value, ex=None):
        self.set_calls.append((key, value, ex))
        self.store[key] = value

    def expire(self, key, ttl):
        self.expire_calls.append((key, ttl))


class FakeCollection:
    def __init__(self, docs=None):
        self.docs = list(docs or [])
        self.inserted = []
        self.find_filter = None
        self.sort_args = None
        self.limit_arg = None

    def insert_one(self, doc):
        self.inserted.append(doc)

    def find(self, query):
        self.find_filter = query
        return self

    def sort(self, field, direction):
        self.sort_args = (field, direction)
        return self

    def limit(self, n):
        self.limit_arg = n
        return self

    def __iter__(self):
        return iter(self.docs)


@pytest.fixture
def col(monkeypatch):
    collection = FakeCollection()
    monkeypatch.setattr(history, "_col", collection)
    return collection


def test_session_key_format():
    assert history._session_key("bot", "user") == "bot.user"


def test_get_or_create_conversation_id_reuses_and_refreshes_ttl(monkeypatch):
    fake = FakeRedis({"bot.user": "existing-id"})
    monkeypatch.setattr(history, "_redis", fake)

    assert history.get_or_create_conversation_id("bot", "user", ttl=120) == "existing-id"
    assert fake.expire_calls == [("bot.user", 120)]
    assert fake.set_calls == []


def test_get_or_create_conversation_id_creates_and_stores_with_ttl(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(history, "_redis", fake)
    monkeypatch.setattr(history, "generate_request_id", lambda: "new-id")

    assert history.get_or_create_conversation_id("bot", "user") == "new-id"
    assert fake.set_calls == [("bot.user", "new-id", 3600)]


def test_get_or_create_conversation_id_falls_back_when_redis_down(monkeypatch):
    fake = FakeRedis(error=RuntimeError("connection refused"))
    monkeypatch.setattr(history, "_redis", fake)
    monkeypatch.setattr(history, "generate_request_id", lambda: "fallback-id")

    assert history.get_or_create_conversation_id("bot", "user") == "fallback-id"
    assert fake.set_calls == []


def test_save_message_stores_user_document(col):
    history.save_message("conv1", "bot", "user", "câu hỏi", is_user=True)
    doc = col.inserted[0]
    assert doc["conversation_id"] == "conv1"
    assert doc["bot_id"] == "bot"
    assert doc["user_id"] == "user"
    assert doc["role"] == "user"
    assert doc["message"] == "câu hỏi"
    assert isinstance(doc["created_at"], datetime)


def test_save_message_stores_assistant_role(col):
    history.save_message("conv1", "bot", "user", "trả lời", is_user=False)
    assert col.inserted[0]["role"] == "assistant"


def test_load_recent_messages_returns_openai_format(monkeypatch):
    collection = FakeCollection([
        {"role": "user", "message": "hỏi", "created_at": 1},
        {"role": "assistant", "message": "đáp", "created_at": 2},
    ])
    monkeypatch.setattr(history, "_col", collection)

    assert history.load_recent_messages("conv1", limit=5) == [
        {"role": "user", "content": "hỏi"},
        {"role": "assistant", "content": "đáp"},
    ]
    assert collection.find_filter == {"conversation_id": "conv1"}
    assert collection.sort_args == ("created_at", 1)
    assert collection.limit_arg == 5


def test_load_recent_messages_default_limit(col):
    history.load_recent_messages("conv1")
    assert col.limit_arg == 10


def test_load_recent_messages_empty_conversation(col):
    assert history.load_recent_messages("conv1") == []
