"""Unit tests for the Streamlit UI helpers (Streamlit itself is stubbed)."""

import pytest

import chat_interface as ui


class FakeResponse:
    def __init__(self, payload=None, error=None):
        self._payload = payload or {}
        self._error = error

    def raise_for_status(self):
        if self._error is not None:
            raise self._error

    def json(self):
        return self._payload


# ---------------------------------------------------------------------------
# URL helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("url, expected", [
    ("https://www.thuvienphapluat.vn/van-ban/1", "thuvienphapluat.vn"),
    ("https://vanban.chinhphu.vn/abc", "vanban.chinhphu.vn"),
    ("", ""),
    ("not a url", ""),
])
def test_get_domain(url, expected):
    assert ui.get_domain(url) == expected


def test_get_favicon_builds_google_service_url():
    assert ui.get_favicon("https://example.vn/a") == (
        "https://www.google.com/s2/favicons?domain=example.vn&sz=32"
    )


def test_get_favicon_without_domain():
    assert ui.get_favicon("") == "https://www.google.com/s2/favicons?domain=&sz=32"


# ---------------------------------------------------------------------------
# Title / answer formatting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("title, expected", [
    ("nghi_dinh_10", "NGHI DINH 10"),
    ("  luật hôn nhân  ", "LUẬT HÔN NHÂN"),
    ("", "ĐIỀU LUẬT LIÊN QUAN"),
    (None, "ĐIỀU LUẬT LIÊN QUAN"),
])
def test_clean_law_title(title, expected):
    assert ui.clean_law_title(title) == expected


def test_clean_answer_to_markdown_converts_all_sections():
    raw = (
        "[CĂN CỨ PHÁP LÝ]\nTheo Điều 5\n"
        "[NỘI DUNG]\nQuy định...\n"
        "[KẾT LUẬN]\nNhư vậy...\n"
    )
    result = ui.clean_answer_to_markdown(raw)
    assert "### ⚖️ Căn cứ pháp lý" in result
    assert "### 📄 Nội dung" in result
    assert "### ✅ Kết luận" in result
    assert "[CĂN CỨ PHÁP LÝ]" not in result
    assert result == result.strip()


def test_clean_answer_to_markdown_passes_through_plain_text():
    assert ui.clean_answer_to_markdown("  Chào bạn  ") == "Chào bạn"


def test_clean_answer_to_markdown_empty():
    assert ui.clean_answer_to_markdown("") == ""
    assert ui.clean_answer_to_markdown(None) == ""


# ---------------------------------------------------------------------------
# Source dedup
# ---------------------------------------------------------------------------

def test_dedup_sources_keeps_highest_score_per_url():
    sources = [
        {"url": "https://a.vn", "rerank_score": 0.3, "chunk_id": "c1"},
        {"url": "https://a.vn", "rerank_score": 0.9, "chunk_id": "c2"},
        {"url": "https://b.vn", "rerank_score": 0.5, "chunk_id": "c3"},
    ]
    result = ui.dedup_sources(sources)
    assert [s["chunk_id"] for s in result] == ["c2", "c3"]


def test_dedup_sources_keeps_first_when_score_not_higher():
    sources = [
        {"url": "https://a.vn", "rerank_score": 0.9, "chunk_id": "c1"},
        {"url": "https://a.vn", "rerank_score": 0.9, "chunk_id": "c2"},
    ]
    assert [s["chunk_id"] for s in ui.dedup_sources(sources)] == ["c1"]


def test_dedup_sources_groups_missing_urls_together():
    sources = [
        {"rerank_score": 0.1, "chunk_id": "c1"},
        {"url": None, "rerank_score": 0.8, "chunk_id": "c2"},
    ]
    assert [s["chunk_id"] for s in ui.dedup_sources(sources)] == ["c2"]


def test_dedup_sources_empty():
    assert ui.dedup_sources([]) == []


# ---------------------------------------------------------------------------
# Source rendering
# ---------------------------------------------------------------------------

@pytest.fixture
def rendered(monkeypatch):
    calls = []
    monkeypatch.setattr(ui.st, "markdown", lambda html, **kwargs: calls.append(html))
    return calls


def test_render_sources_without_sources_renders_nothing(rendered):
    ui.render_sources([])
    assert rendered == []


def test_render_sources_renders_deduped_cards_as_links(rendered):
    ui.render_sources([
        {"url": "https://a.vn/1", "law_title": "nghi_dinh_10", "rerank_score": 0.2, "path": "Điều 5"},
        {"url": "https://a.vn/1", "law_title": "nghi_dinh_10", "rerank_score": 0.9, "path": "Điều 5"},
        {"url": "https://b.vn/2", "law_title": "luật đất đai", "rerank_score": 0.4, "path": "Điều 8"},
    ])
    header, cards = rendered
    assert "Nguồn trích dẫn (2)" in header
    assert cards.count('<a class="src-card"') == 2
    assert "NGHI DINH 10" in cards
    assert "LUẬT ĐẤT ĐAI" in cards
    assert "a.vn" in cards and "b.vn" in cards


def test_render_sources_without_url_renders_plain_card(rendered):
    ui.render_sources([{"law_title": "nghi_dinh_10", "rerank_score": 0.5, "path": "Điều 5"}])
    cards = rendered[1]
    assert "<a class=" not in cards
    assert '<div class="src-card">' in cards
    assert "src-favicon" not in cards


# ---------------------------------------------------------------------------
# Backend call
# ---------------------------------------------------------------------------

def test_call_chat_posts_to_backend(monkeypatch):
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured.update(url=url, json=json, timeout=timeout)
        return FakeResponse({"content": "Chào bạn", "sources": []})

    monkeypatch.setattr(ui.requests, "post", fake_post)
    monkeypatch.setattr(ui.st.session_state, "user_id", "abc123", raising=False)

    assert ui.call_chat("Xin chào") == {"content": "Chào bạn", "sources": []}
    assert captured["url"] == f"{ui.BACKEND_URL}/chat/complete"
    assert captured["json"]["message"] == "Xin chào"
    assert captured["json"]["bot_id"] == ui.BOT_ID
    assert captured["timeout"] == 120


def test_call_chat_handles_timeout(monkeypatch):
    def fake_post(*args, **kwargs):
        raise ui.requests.Timeout()

    monkeypatch.setattr(ui.requests, "post", fake_post)
    result = ui.call_chat("Xin chào")
    assert "quá lâu" in result["content"]
    assert result["sources"] == []


def test_call_chat_handles_generic_error(monkeypatch):
    def fake_post(*args, **kwargs):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(ui.requests, "post", fake_post)
    result = ui.call_chat("Xin chào")
    assert "Lỗi kết nối" in result["content"]
    assert "connection refused" in result["content"]
    assert result["sources"] == []


def test_call_chat_propagates_http_status_as_error(monkeypatch):
    monkeypatch.setattr(
        ui.requests, "post",
        lambda *a, **k: FakeResponse(error=RuntimeError("500 Server Error")),
    )
    result = ui.call_chat("Xin chào")
    assert "Lỗi kết nối" in result["content"]


def test_now_str_format():
    value = ui.now_str()
    hours, _, minutes = value.partition(":")
    assert len(value) == 5
    assert hours.isdigit() and minutes.isdigit()
