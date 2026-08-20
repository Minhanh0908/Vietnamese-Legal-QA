import json

import pytest

import brain


# ---------------------------------------------------------------------------
# LLM client wrappers
# ---------------------------------------------------------------------------

class _FakeCompletions:
    def __init__(self, content=None, error=None):
        self.content = content
        self.error = error
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error
        message = type("Msg", (), {"content": self.content})
        choice = type("Choice", (), {"message": message})
        return type("Resp", (), {"choices": [choice]})


def _fake_client(monkeypatch, attr, content=None, error=None):
    completions = _FakeCompletions(content=content, error=error)
    client = type("Client", (), {"chat": type("Chat", (), {"completions": completions})})
    monkeypatch.setattr(brain, attr, client)
    return completions


def test_call_openai_strips_content_and_passes_params(monkeypatch):
    completions = _fake_client(monkeypatch, "_openai", content="  hello  ")
    assert brain._call_openai([{"role": "user", "content": "hi"}], max_tokens=42) == "hello"
    assert completions.kwargs["model"] == brain.OPENAI_MODEL
    assert completions.kwargs["max_tokens"] == 42
    assert completions.kwargs["temperature"] == 0.0


def test_call_openai_returns_empty_string_on_error(monkeypatch):
    _fake_client(monkeypatch, "_openai", error=RuntimeError("rate limited"))
    assert brain._call_openai([{"role": "user", "content": "hi"}]) == ""


def test_call_qwen_uses_configured_model_and_temperature(monkeypatch):
    completions = _fake_client(monkeypatch, "_qwen", content="câu trả lời\n")
    assert brain._call_qwen([{"role": "user", "content": "hi"}]) == "câu trả lời"
    assert completions.kwargs["model"] == brain.LLM_MODEL_NAME
    assert completions.kwargs["max_tokens"] == brain.LLM_MAX_TOKENS
    assert completions.kwargs["temperature"] == brain.LLM_TEMPERATURE


def test_call_qwen_returns_empty_string_on_error(monkeypatch):
    _fake_client(monkeypatch, "_qwen", error=RuntimeError("vLLM down"))
    assert brain._call_qwen([{"role": "user", "content": "hi"}]) == ""


# ---------------------------------------------------------------------------
# History formatting
# ---------------------------------------------------------------------------

def test_fmt_history_placeholder_when_empty():
    assert brain._fmt_history([]) == "(không có)"


def test_fmt_history_joins_role_and_content():
    history = [
        {"role": "user", "content": "Xin chào"},
        {"role": "assistant", "content": "Chào bạn"},
    ]
    assert brain._fmt_history(history) == "user: Xin chào\nassistant: Chào bạn"


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("legal", "legal"),
        ("chitchat", "chitchat"),
        ("LEGAL", "legal"),
        ("  legal  ", "legal"),
        ('"legal"', "legal"),
        ("chitchat.", "chitchat"),
        ("Đây là câu hỏi legal về thủ tục", "legal"),
        ("câu này là chitchat vì không liên quan legal", "chitchat"),
        ("có lẽ là chitchat", "chitchat"),
        ("nhãn: legal", "legal"),
        ("không rõ", "chitchat"),
        ("", "chitchat"),
    ],
)
def test_detect_route(monkeypatch, raw, expected):
    monkeypatch.setattr(brain, "_call_openai", lambda *a, **k: raw)
    assert brain.detect_route([], "Thủ tục đăng ký kết hôn?") == expected


def test_detect_route_prompt_includes_history_and_question(monkeypatch):
    captured = {}

    def fake_call(messages, max_tokens=256):
        captured["messages"] = messages
        captured["max_tokens"] = max_tokens
        return "legal"

    monkeypatch.setattr(brain, "_call_openai", fake_call)
    brain.detect_route([{"role": "user", "content": "Trước đó"}], "Còn thủ tục thì sao?")

    prompt = captured["messages"][1]["content"]
    assert "user: Trước đó" in prompt
    assert "Còn thủ tục thì sao?" in prompt
    assert captured["max_tokens"] == 10


# ---------------------------------------------------------------------------
# Query rewrite
# ---------------------------------------------------------------------------

def test_rewrite_query_returns_rewritten(monkeypatch):
    monkeypatch.setattr(brain, "_call_openai", lambda *a, **k: "Thủ tục đăng ký kết hôn là gì?")
    assert brain.rewrite_query([], "còn thủ tục?") == "Thủ tục đăng ký kết hôn là gì?"


def test_rewrite_query_falls_back_to_original_when_llm_empty(monkeypatch):
    monkeypatch.setattr(brain, "_call_openai", lambda *a, **k: "")
    assert brain.rewrite_query([], "còn thủ tục?") == "còn thủ tục?"


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

def test_build_user_prompt_numbers_docs_and_marks_first(docs):
    prompt = brain._build_user_prompt("Câu hỏi?", docs)
    assert "### Điều luật 1 (liên quan nhất)" in prompt
    assert "### Điều luật 2\n" in prompt
    assert "### Điều luật 3\n" in prompt
    assert prompt.rstrip().endswith("## CÂU HỎI\nCâu hỏi?")
    for doc in docs:
        assert doc["law_title"] in prompt
        assert doc["content"] in prompt


def test_build_user_prompt_falls_back_to_chunk_id_for_missing_path():
    prompt = brain._build_user_prompt("Q", [{"chunk_id": "c9", "content": "abc"}])
    assert "- Vị trí  : c9" in prompt


def test_build_user_prompt_with_no_docs_still_contains_question():
    prompt = brain._build_user_prompt("Q", [])
    assert "## CÂU HỎI\nQ" in prompt
    assert "Điều luật" not in prompt


# ---------------------------------------------------------------------------
# LLM response parsing
# ---------------------------------------------------------------------------

def test_parse_llm_response_plain_json(docs):
    raw = json.dumps({"answer": "Trả lời", "used_chunks": [1, 3]}, ensure_ascii=False)
    answer, used = brain._parse_llm_response(raw, docs)
    assert answer == "Trả lời"
    assert used == [docs[0], docs[2]]


def test_parse_llm_response_strips_markdown_fence(docs):
    raw = '```json\n{"answer": "Trả lời", "used_chunks": [2]}\n```'
    answer, used = brain._parse_llm_response(raw, docs)
    assert answer == "Trả lời"
    assert used == [docs[1]]


def test_parse_llm_response_extracts_json_from_surrounding_text(docs):
    raw = 'Đây là kết quả: {"answer": "Trả lời", "used_chunks": [1]} — hết.'
    answer, used = brain._parse_llm_response(raw, docs)
    assert answer == "Trả lời"
    assert used == [docs[0]]


def test_parse_llm_response_ignores_out_of_range_and_non_int_indices(docs):
    raw = json.dumps({"answer": "Trả lời", "used_chunks": [0, 1, 99, "2", None]})
    answer, used = brain._parse_llm_response(raw, docs)
    assert answer == "Trả lời"
    assert used == [docs[0]]


def test_parse_llm_response_accepts_empty_used_chunks(docs):
    answer, used = brain._parse_llm_response('{"answer": "Trả lời", "used_chunks": []}', docs)
    assert answer == "Trả lời"
    assert used == []


def test_parse_llm_response_invalid_json_falls_back_to_raw(docs):
    raw = "Không phải JSON gì cả"
    answer, used = brain._parse_llm_response(raw, docs)
    assert answer == raw
    assert used == docs


def test_parse_llm_response_empty_answer_field_falls_back_to_raw(docs):
    raw = '{"answer": "   ", "used_chunks": [1]}'
    answer, used = brain._parse_llm_response(raw, docs)
    assert answer == raw
    assert used == docs


# ---------------------------------------------------------------------------
# Fallback chain
# ---------------------------------------------------------------------------

def test_call_llm_with_fallback_uses_qwen_when_json_valid(monkeypatch, docs):
    monkeypatch.setattr(
        brain, "_call_qwen",
        lambda *a, **k: '{"answer": "Từ Qwen", "used_chunks": [1]}',
    )
    monkeypatch.setattr(brain, "_call_openai", lambda *a, **k: pytest.fail("must not fall back"))
    answer, used = brain._call_llm_with_fallback([], docs)
    assert answer == "Từ Qwen"
    assert used == [docs[0]]


def test_call_llm_with_fallback_keeps_qwen_raw_text_when_json_invalid(monkeypatch, docs):
    monkeypatch.setattr(brain, "_call_qwen", lambda *a, **k: "Trả lời dạng text thuần")
    monkeypatch.setattr(brain, "_call_openai", lambda *a, **k: pytest.fail("must not fall back"))
    answer, used = brain._call_llm_with_fallback([], docs)
    assert answer == "Trả lời dạng text thuần"
    assert used == docs


def test_call_llm_with_fallback_uses_openai_when_qwen_empty(monkeypatch, docs):
    calls = {}

    def fake_openai(messages, max_tokens=256):
        calls["max_tokens"] = max_tokens
        return '{"answer": "Từ OpenAI", "used_chunks": [2]}'

    monkeypatch.setattr(brain, "_call_qwen", lambda *a, **k: "")
    monkeypatch.setattr(brain, "_call_openai", fake_openai)
    answer, used = brain._call_llm_with_fallback([], docs)
    assert answer == "Từ OpenAI"
    assert used == [docs[1]]
    assert calls["max_tokens"] == 1024


def test_call_llm_with_fallback_error_message_when_both_fail(monkeypatch, docs):
    monkeypatch.setattr(brain, "_call_qwen", lambda *a, **k: "")
    monkeypatch.setattr(brain, "_call_openai", lambda *a, **k: "")
    answer, used = brain._call_llm_with_fallback([], docs)
    assert "hệ thống đang gặp sự cố" in answer.lower()
    assert used == docs


# ---------------------------------------------------------------------------
# generate_answer
# ---------------------------------------------------------------------------

def test_generate_answer_without_docs_short_circuits(monkeypatch):
    monkeypatch.setattr(brain, "_call_qwen", lambda *a, **k: pytest.fail("must not call LLM"))
    answer, used = brain.generate_answer("Câu hỏi?", [], [])
    assert answer == "Không tìm thấy tài liệu liên quan để trả lời câu hỏi này."
    assert used == []


def test_generate_answer_builds_messages_with_system_prompt_and_history(monkeypatch, docs):
    captured = {}

    def fake_fallback(messages, docs_arg, source="Qwen"):
        captured["messages"] = messages
        captured["source"] = source
        return "Trả lời", [docs_arg[0]]

    monkeypatch.setattr(brain, "_call_llm_with_fallback", fake_fallback)
    history = [{"role": "user", "content": "Trước đó"}]
    answer, used = brain.generate_answer("Câu hỏi?", docs, history)

    messages = captured["messages"]
    assert messages[0] == {"role": "system", "content": brain.SYSTEM_PROMPT}
    assert messages[1] == history[0]
    assert messages[-1]["role"] == "user"
    assert "## CÂU HỎI\nCâu hỏi?" in messages[-1]["content"]
    assert captured["source"] == "Qwen-legal"
    assert (answer, used) == ("Trả lời", [docs[0]])


def test_generate_answer_returns_no_sources_when_llm_used_none(monkeypatch, docs):
    monkeypatch.setattr(
        brain, "_call_llm_with_fallback",
        lambda messages, docs_arg, source="Qwen": ("Trả lời không trích dẫn", []),
    )
    answer, used = brain.generate_answer("Câu hỏi?", docs, [])
    assert answer == "Trả lời không trích dẫn"
    assert used == []


# ---------------------------------------------------------------------------
# Chitchat
# ---------------------------------------------------------------------------

def test_chitchat_answer_prefers_qwen(monkeypatch):
    monkeypatch.setattr(brain, "_call_qwen", lambda *a, **k: "Chào bạn từ Qwen")
    monkeypatch.setattr(brain, "_call_openai", lambda *a, **k: pytest.fail("must not fall back"))
    assert brain.chitchat_answer("Xin chào") == "Chào bạn từ Qwen"


def test_chitchat_answer_falls_back_to_openai(monkeypatch):
    monkeypatch.setattr(brain, "_call_qwen", lambda *a, **k: "")
    monkeypatch.setattr(brain, "_call_openai", lambda *a, **k: "Chào bạn từ OpenAI")
    assert brain.chitchat_answer("Xin chào") == "Chào bạn từ OpenAI"


@pytest.mark.parametrize(
    "question, expected_key",
    [
        ("Xin chào bạn", "xin chào"),
        ("CHÀO", "chào"),
        ("hello there", "hello"),
        ("Cảm ơn bạn", "cảm ơn"),
        ("thanks!", "thanks"),
    ],
)
def test_chitchat_answer_hardcoded_fallback(monkeypatch, question, expected_key):
    monkeypatch.setattr(brain, "_call_qwen", lambda *a, **k: "")
    monkeypatch.setattr(brain, "_call_openai", lambda *a, **k: "")
    assert brain.chitchat_answer(question) == brain._CHITCHAT_FALLBACK[expected_key]


def test_chitchat_answer_fallback_matches_keyword_as_substring(monkeypatch):
    """Keys are matched as substrings, so 'hi' inside a word wins by dict order."""
    monkeypatch.setattr(brain, "_call_qwen", lambda *a, **k: "")
    monkeypatch.setattr(brain, "_call_openai", lambda *a, **k: "")
    assert brain.chitchat_answer("Cảm ơn nhiều") == brain._CHITCHAT_FALLBACK["hi"]


def test_chitchat_answer_default_fallback_for_unknown_question(monkeypatch):
    monkeypatch.setattr(brain, "_call_qwen", lambda *a, **k: "")
    monkeypatch.setattr(brain, "_call_openai", lambda *a, **k: "")
    assert brain.chitchat_answer("Hôm nay trời thế nào?") == brain._CHITCHAT_DEFAULT
