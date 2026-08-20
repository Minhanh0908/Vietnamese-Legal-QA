
# """
# brain.py
# --------
# Logic LLM:
# - detect_route()    : OpenAI phân loại 'legal' / 'chitchat'
# - rewrite_query()   : OpenAI viết lại query thành standalone question
# - generate_answer() : Qwen2.5-7B sinh câu trả lời có cấu trúc + trả về
#                       các chunk_id LLM thực sự dùng (để UI chỉ hiển thị
#                       sources liên quan)
# - chitchat_answer() : Qwen2.5-7B trả lời câu hỏi thông thường,
#                       fallback OpenAI nếu Qwen lỗi
# """

# import json
# import logging
# import re
# from typing import List, Dict, Tuple

# from openai import OpenAI
# from config import (
#     OPENAI_API_KEY, OPENAI_MODEL,
#     LLM_BASE_URL, LLM_API_KEY, LLM_MODEL_NAME, LLM_MAX_TOKENS, LLM_TEMPERATURE,
# )

# logger = logging.getLogger(__name__)

# # --- OpenAI client: router + query rewrite + chitchat fallback ---
# _openai = OpenAI(api_key=OPENAI_API_KEY)

# # --- Qwen client: answer generation (vLLM, OpenAI-compatible) ---
# _qwen = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)


# # ---------------------------------------------------------------------------
# # Internal LLM callers
# # ---------------------------------------------------------------------------

# def _call_openai(messages: list, max_tokens: int = 256) -> str:
#     try:
#         r = _openai.chat.completions.create(
#             model=OPENAI_MODEL,
#             messages=messages,
#             max_tokens=max_tokens,
#             temperature=0.0,
#         )
#         return r.choices[0].message.content.strip()
#     except Exception as e:
#         logger.error("OpenAI error: %s", e)
#         return ""


# def _call_qwen(messages: list, max_tokens: int = LLM_MAX_TOKENS) -> str:
#     try:
#         r = _qwen.chat.completions.create(
#             model=LLM_MODEL_NAME,
#             messages=messages,
#             max_tokens=max_tokens,
#             temperature=LLM_TEMPERATURE,
#         )
#         return r.choices[0].message.content.strip()
#     except Exception as e:
#         logger.error("Qwen error: %s", e)
#         return ""


# def _fmt_history(history: list) -> str:
#     return "\n".join(f"{m['role']}: {m['content']}" for m in history) if history else "(không có)"


# # ---------------------------------------------------------------------------
# # 1. Router  — OpenAI
# # ---------------------------------------------------------------------------

# _ROUTE_PROMPT = """Phân loại câu hỏi sau vào đúng 1 nhãn.

# NHÃN:
# - legal    : câu hỏi liên quan pháp luật, quy định, thủ tục hành chính Việt Nam
# - chitchat : câu chào hỏi, hỏi thăm, chuyện phiếm, KHÔNG liên quan pháp luật

# Ví dụ chitchat : "Xin chào", "Bạn là ai?", "Hôm nay thế nào?", "Cảm ơn", "Hello"
# Ví dụ legal    : "Thủ tục đăng ký kết hôn?", "Mức phạt vi phạm giao thông?"

# Lịch sử:
# {history}

# Câu hỏi: {question}

# QUAN TRỌNG: Chỉ trả về đúng 1 từ duy nhất, không giải thích, không thêm bất cứ thứ gì:
# - Nếu liên quan pháp luật → trả về: legal
# - Nếu không liên quan     → trả về: chitchat"""


# def detect_route(history: list, question: str) -> str:
#     prompt = _ROUTE_PROMPT.format(history=_fmt_history(history), question=question)
#     result = _call_openai(
#         [{"role": "system", "content": "Bạn là bộ phân loại câu hỏi. Chỉ trả về 1 từ duy nhất."},
#          {"role": "user",   "content": prompt}],
#         max_tokens=10,
#     ).lower().strip()

#     # Log raw để dễ debug
#     logger.info("Router raw='%s' | Q='%s'", result, question[:60])

#     # Bước 1: exact match sau khi strip dấu câu/nháy
#     result_clean = result.strip('"\'.,; ')
#     if result_clean == "legal":
#         route = "legal"
#     elif result_clean == "chitchat":
#         route = "chitchat"
#     else:
#         # Bước 2: fallback — từ nào xuất hiện TRƯỚC thì dùng từ đó
#         # Tránh false positive: "câu này là chitchat vì không liên quan legal"
#         # → "chitchat" xuất hiện trước "legal" → đúng route
#         legal_pos    = result.find("legal")
#         chitchat_pos = result.find("chitchat")

#         if legal_pos == -1 and chitchat_pos == -1:
#             route = "chitchat"      # default an toàn
#         elif legal_pos == -1:
#             route = "chitchat"
#         elif chitchat_pos == -1:
#             route = "legal"
#         else:
#             route = "legal" if legal_pos < chitchat_pos else "chitchat"

#     logger.info("Route='%s' | Q='%s'", route, question[:60])
#     return route


# # ---------------------------------------------------------------------------
# # 2. Query rewrite  — OpenAI
# # ---------------------------------------------------------------------------

# _REWRITE_PROMPT = """Dựa vào lịch sử hội thoại và câu hỏi mới nhất, viết lại câu hỏi \
# thành một câu độc lập, rõ ràng, đầy đủ nghĩa bằng tiếng Việt. \
# Chỉ trả về câu hỏi đã viết lại, không giải thích.

# Lịch sử:
# {history}

# Câu hỏi gốc: {question}

# Câu hỏi viết lại:"""


# def rewrite_query(history: list, question: str) -> str:
#     prompt = _REWRITE_PROMPT.format(history=_fmt_history(history), question=question)
#     rewritten = _call_openai(
#         [{"role": "system", "content": "Bạn là trợ lý hỏi đáp pháp luật Việt Nam."},
#          {"role": "user",   "content": prompt}],
#         max_tokens=256,
#     )
#     result = rewritten or question
#     logger.info("Rewrite: '%s' → '%s'", question, result)
#     return result


# # ---------------------------------------------------------------------------
# # 3. RAG answer  — Qwen2.5-7B
# # ---------------------------------------------------------------------------

# SYSTEM_PROMPT = """Bạn là trợ lý pháp lý chuyên về pháp luật Việt Nam.

# === NHIỆM VỤ ===
# Trả lời câu hỏi DỰA TRÊN các điều luật được cung cấp.

# === QUY TẮC ===
# 1. Chỉ dùng thông tin từ điều luật đã cung cấp. Ưu tiên điều luật số thứ tự nhỏ hơn.
# 2. Không bịa đặt thông tin ngoài nội dung đã cho.
# 3. Nếu không đủ thông tin, ghi rõ trong [NỘI DUNG]: "Các điều luật được cung cấp chưa đủ thông tin để trả lời câu hỏi này."

# === CẤU TRÚC PHẦN "answer" ===
# [CĂN CỨ PHÁP LÝ]
# Liệt kê điều luật đã dùng. Ví dụ: Theo Khoản 2 Điều 13, Nghị định 44/2016/NĐ-CP

# [NỘI DUNG]
# Tóm tắt hoặc trích dẫn nội dung điều luật liên quan.

# [KẾT LUẬN]
# Một đến hai câu trả lời trực tiếp câu hỏi.

# === OUTPUT BẮT BUỘC ===
# Chỉ trả về JSON hợp lệ, KHÔNG thêm bất kỳ text nào ngoài JSON, KHÔNG dùng markdown fence.

# Ví dụ output hợp lệ:
# {"answer": "[CĂN CỨ PHÁP LÝ]\\nTheo Khoản 1 Điều 5, Nghị định 10/2020/NĐ-CP\\n[NỘI DUNG]\\nĐiều luật quy định...\\n[KẾT LUẬN]\\nNhư vậy, người lao động cần...", "used_chunks": [1, 2]}

# Ví dụ used_chunks nếu chỉ dùng điều luật 1 và 3: "used_chunks": [1, 3]"""


# def _build_user_prompt(query: str, docs: List[Dict]) -> str:
#     """Xây dựng user message với các điều luật đã rerank."""
#     lines = ["## CÁC ĐIỀU LUẬT LIÊN QUAN\n"]
#     for i, doc in enumerate(docs, 1):
#         title   = doc.get("law_title", "")
#         path    = doc.get("path", doc.get("chunk_id", ""))
#         content = doc.get("content", "")
#         note    = " (liên quan nhất)" if i == 1 else ""
#         lines.append(
#             f"### Điều luật {i}{note}\n"
#             f"- Văn bản : {title}\n"
#             f"- Vị trí  : {path}\n"
#             f"- Nội dung: {content}\n"
#         )
#     lines.append(f"## CÂU HỎI\n{query}")
#     return "\n".join(lines)


# def _parse_llm_response(raw: str, docs: List[Dict]) -> Tuple[str, List[Dict]]:
#     """
#     Parse JSON response từ LLM.
#     Trả về (answer_text, used_docs).
#     Fallback nếu JSON lỗi: trả về raw text + toàn bộ docs.
#     """
#     cleaned = raw.strip()

#     # Strip mọi dạng markdown code fence (```json, ```JSON, ``` v.v.)
#     cleaned = re.sub(r'^```[\w]*\s*', '', cleaned, flags=re.MULTILINE)
#     cleaned = re.sub(r'\s*```$',      '', cleaned, flags=re.MULTILINE)
#     cleaned = cleaned.strip()

#     # Nếu LLM thêm text trước/sau JSON → trích phần JSON ra
#     match = re.search(r'\{.*\}', cleaned, re.DOTALL)
#     if match:
#         cleaned = match.group(0)

#     try:
#         parsed = json.loads(cleaned)
#         answer = parsed.get("answer", "").strip()
#         used_indices = parsed.get("used_chunks", [])

#         # Filter docs theo index 1-based
#         used_docs = []
#         for idx in used_indices:
#             if isinstance(idx, int) and 1 <= idx <= len(docs):
#                 used_docs.append(docs[idx - 1])

#         if not answer:
#             raise ValueError("Empty answer field")

#         logger.info("Parsed OK | used_chunks=%s", used_indices)
#         return answer, used_docs

#     except Exception as e:
#         logger.warning("JSON parse failed (%s), using raw fallback", e)
#         logger.warning("Cleaned text was: %s", cleaned[:200])
#         return raw, docs


# def generate_answer(
#     question: str,
#     docs: List[Dict],
#     history: list,
# ) -> Tuple[str, List[Dict]]:
#     """
#     Sinh câu trả lời có cấu trúc bằng Qwen2.5-7B.
#     Returns: (answer_text, used_sources)
#     """
#     if not docs:
#         return "Không tìm thấy tài liệu liên quan để trả lời câu hỏi này.", []

#     user_content = _build_user_prompt(question, docs)
#     messages = [
#         {"role": "system", "content": SYSTEM_PROMPT},
#         *history,
#         {"role": "user",   "content": user_content},
#     ]

#     raw = _call_qwen(messages, max_tokens=LLM_MAX_TOKENS)
#     # Log đầy đủ để debug (có thể giảm [:500] xuống [:120] khi production)
#     logger.info("Raw LLM output (len=%d):\n%s", len(raw), raw[:500])

#     answer, used_docs = _parse_llm_response(raw, docs)

#     if not used_docs and "chưa đủ thông tin" not in answer.lower():
#         logger.info("used_docs empty but answer looks valid, keeping all docs as sources")

#     return answer, used_docs


# # ---------------------------------------------------------------------------
# # 4. Chitchat answer  — Qwen2.5-7B, fallback OpenAI nếu Qwen lỗi
# # ---------------------------------------------------------------------------

# _CHITCHAT_SYSTEM = "Bạn là trợ lý thông minh, trả lời thân thiện, ngắn gọn bằng tiếng Việt."

# # Hardcode fallback cuối cùng khi cả Qwen lẫn OpenAI đều lỗi
# _CHITCHAT_FALLBACK: Dict[str, str] = {
#     "xin chào": "Xin chào! Tôi là trợ lý hành chính công. Bạn cần hỗ trợ về thủ tục hành chính hoặc pháp luật Việt Nam không?",
#     "chào":     "Chào bạn! Tôi có thể giúp gì cho bạn hôm nay?",
#     "hello":    "Xin chào! Tôi là trợ lý hành chính công. Bạn cần hỏi gì?",
#     "hi":       "Xin chào! Bạn cần hỗ trợ gì không?",
#     "cảm ơn":   "Không có gì! Nếu bạn cần hỗ trợ thêm, đừng ngại hỏi nhé.",
#     "thanks":   "Không có gì! Nếu bạn cần hỗ trợ thêm, đừng ngại hỏi nhé.",
# }

# _CHITCHAT_DEFAULT = (
#     "Xin chào! Tôi là trợ lý hành chính công, hỗ trợ tra cứu "
#     "thủ tục hành chính và pháp luật Việt Nam. Bạn cần hỏi gì không?"
# )


# def chitchat_answer(question: str) -> str:
#     # 1. Thử Qwen trước
#     result = _call_qwen([
#         {"role": "system", "content": _CHITCHAT_SYSTEM},
#         {"role": "user",   "content": question},
#     ])

#     # 2. Nếu Qwen lỗi (500, timeout...) → fallback sang OpenAI
#     if not result:
#         logger.warning("Qwen failed for chitchat, falling back to OpenAI")
#         result = _call_openai([
#             {"role": "system", "content": _CHITCHAT_SYSTEM},
#             {"role": "user",   "content": question},
#         ], max_tokens=256)

#     # 3. Nếu cả 2 đều lỗi → dùng hardcode theo từ khóa
#     if not result:
#         logger.error("Both Qwen and OpenAI failed for chitchat, using hardcoded fallback")
#         q_lower = question.lower().strip()
#         for key, reply in _CHITCHAT_FALLBACK.items():
#             if key in q_lower:
#                 return reply
#         return _CHITCHAT_DEFAULT

#     return result

"""
brain.py
--------
Logic LLM:
- detect_route()    : OpenAI phân loại 'legal' / 'chitchat'
- rewrite_query()   : OpenAI viết lại query thành standalone question
- generate_answer() : Qwen2.5-7B sinh câu trả lời có cấu trúc + trả về
                      các chunk_id LLM thực sự dùng (để UI chỉ hiển thị
                      sources liên quan)
- chitchat_answer() : Qwen2.5-7B trả lời câu hỏi thông thường,
                      fallback OpenAI nếu Qwen lỗi
"""

import json
import logging
import re
from typing import List, Dict, Tuple

from openai import OpenAI
from config import (
    OPENAI_API_KEY, OPENAI_MODEL,
    LLM_BASE_URL, LLM_API_KEY, LLM_MODEL_NAME, LLM_MAX_TOKENS, LLM_TEMPERATURE,
)
from errors import LLMError

logger = logging.getLogger(__name__)

# --- OpenAI client: router + query rewrite + chitchat fallback ---
_openai = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# --- Qwen client: answer generation (vLLM, OpenAI-compatible) ---
_qwen = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)


def validate_startup_config() -> None:
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY is not configured. Set OPENAI_API_KEY before starting the backend."
        )


# ---------------------------------------------------------------------------
# Internal LLM callers
# ---------------------------------------------------------------------------

def _call_openai(messages: list, max_tokens: int = 256) -> str:
    try:
        if _openai is None:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        r = _openai.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        content = r.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise ValueError("OpenAI response has no non-empty message content")
        return content.strip()
    except Exception as e:
        logger.error("OpenAI error: %s", e, exc_info=True)
        raise LLMError("OpenAI call failed") from e


def _call_qwen(messages: list, max_tokens: int = LLM_MAX_TOKENS) -> str:
    try:
        r = _qwen.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=messages,
            max_tokens=max_tokens,
            temperature=LLM_TEMPERATURE,
        )
        content = r.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Qwen response has no non-empty message content")
        return content.strip()
    except Exception as e:
        logger.error("Qwen error: %s", e, exc_info=True)
        raise LLMError("Qwen call failed") from e


def _fmt_history(history: list) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in history) if history else "(không có)"


# ---------------------------------------------------------------------------
# 1. Router  — OpenAI
# ---------------------------------------------------------------------------

_ROUTE_PROMPT = """Phân loại câu hỏi sau vào đúng 1 nhãn.

NHÃN:
- legal    : câu hỏi liên quan pháp luật, quy định, thủ tục hành chính Việt Nam
- chitchat : câu chào hỏi, hỏi thăm, chuyện phiếm, KHÔNG liên quan pháp luật

Ví dụ chitchat : "Xin chào", "Bạn là ai?", "Hôm nay thế nào?", "Cảm ơn", "Hello"
Ví dụ legal    : "Thủ tục đăng ký kết hôn?", "Mức phạt vi phạm giao thông?"

Lịch sử:
{history}

Câu hỏi: {question}

QUAN TRỌNG: Chỉ trả về đúng 1 từ duy nhất, không giải thích, không thêm bất cứ thứ gì:
- Nếu liên quan pháp luật → trả về: legal
- Nếu không liên quan     → trả về: chitchat"""


def detect_route(history: list, question: str) -> str:
    prompt = _ROUTE_PROMPT.format(history=_fmt_history(history), question=question)
    try:
        result = _call_openai(
            [{"role": "system", "content": "Bạn là bộ phân loại câu hỏi. Chỉ trả về 1 từ duy nhất."},
             {"role": "user",   "content": prompt}],
            max_tokens=10,
        ).lower().strip()
    except LLMError as e:
        logger.error("Router failed, defaulting to legal: %s", e, exc_info=True)
        return "legal"

    # Log raw để dễ debug
    logger.info("Router raw='%s' | Q='%s'", result, question[:60])

    # Bước 1: exact match sau khi strip dấu câu/nháy
    result_clean = result.strip('"\'.,; ')
    if result_clean == "legal":
        route = "legal"
    elif result_clean == "chitchat":
        route = "chitchat"
    else:
        # Bước 2: fallback — từ nào xuất hiện TRƯỚC thì dùng từ đó
        # Tránh false positive: "câu này là chitchat vì không liên quan legal"
        # → "chitchat" xuất hiện trước "legal" → đúng route
        legal_pos    = result.find("legal")
        chitchat_pos = result.find("chitchat")

        if legal_pos == -1 and chitchat_pos == -1:
            route = "chitchat"      # default an toàn
        elif legal_pos == -1:
            route = "chitchat"
        elif chitchat_pos == -1:
            route = "legal"
        else:
            route = "legal" if legal_pos < chitchat_pos else "chitchat"

    logger.info("Route='%s' | Q='%s'", route, question[:60])
    return route


# ---------------------------------------------------------------------------
# 2. Query rewrite  — OpenAI
# ---------------------------------------------------------------------------

_REWRITE_PROMPT = """Dựa vào lịch sử hội thoại và câu hỏi mới nhất, viết lại câu hỏi \
thành một câu độc lập, rõ ràng, đầy đủ nghĩa bằng tiếng Việt. \
Chỉ trả về câu hỏi đã viết lại, không giải thích.

Lịch sử:
{history}

Câu hỏi gốc: {question}

Câu hỏi viết lại:"""


def rewrite_query(history: list, question: str) -> str:
    prompt = _REWRITE_PROMPT.format(history=_fmt_history(history), question=question)
    try:
        rewritten = _call_openai(
            [{"role": "system", "content": "Bạn là trợ lý hỏi đáp pháp luật Việt Nam."},
             {"role": "user",   "content": prompt}],
            max_tokens=256,
        )
        result = rewritten or question
    except LLMError as e:
        logger.warning("Rewrite failed, using original question: %s", e, exc_info=True)
        result = question
    logger.info("Rewrite: '%s' → '%s'", question, result)
    return result


# ---------------------------------------------------------------------------
# 3. RAG answer  — Qwen2.5-7B
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """Bạn là trợ lý pháp lý chuyên về pháp luật Việt Nam.

=== NHIỆM VỤ ===
Trả lời câu hỏi DỰA TRÊN các điều luật được cung cấp.

=== QUY TẮC ===
1. Chỉ dùng thông tin từ điều luật đã cung cấp. Ưu tiên điều luật số thứ tự nhỏ hơn.
2. Không bịa đặt thông tin ngoài nội dung đã cho.
3. Nếu không đủ thông tin, ghi rõ trong [NỘI DUNG]: "Các điều luật được cung cấp chưa đủ thông tin để trả lời câu hỏi này."

=== CẤU TRÚC PHẦN "answer" ===
[CĂN CỨ PHÁP LÝ]
Liệt kê điều luật đã dùng. Ví dụ: Theo Khoản 2 Điều 13, Nghị định 44/2016/NĐ-CP

[NỘI DUNG]
Tóm tắt hoặc trích dẫn nội dung điều luật liên quan.

[KẾT LUẬN]
Một đến hai câu trả lời trực tiếp câu hỏi.

=== OUTPUT BẮT BUỘC ===
Chỉ trả về JSON hợp lệ, KHÔNG thêm bất kỳ text nào ngoài JSON, KHÔNG dùng markdown fence.

Ví dụ output hợp lệ:
{"answer": "[CĂN CỨ PHÁP LÝ]\\nTheo Khoản 1 Điều 5, Nghị định 10/2020/NĐ-CP\\n[NỘI DUNG]\\nĐiều luật quy định...\\n[KẾT LUẬN]\\nNhư vậy, người lao động cần...", "used_chunks": [1, 2]}

Ví dụ used_chunks nếu chỉ dùng điều luật 1 và 3: "used_chunks": [1, 3]"""


def _build_user_prompt(query: str, docs: List[Dict]) -> str:
    """Xây dựng user message với các điều luật đã rerank."""
    lines = ["## CÁC ĐIỀU LUẬT LIÊN QUAN\n"]
    for i, doc in enumerate(docs, 1):
        title   = doc.get("law_title", "")
        path    = doc.get("path", doc.get("chunk_id", ""))
        content = doc.get("content", "")
        note    = " (liên quan nhất)" if i == 1 else ""
        lines.append(
            f"### Điều luật {i}{note}\n"
            f"- Văn bản : {title}\n"
            f"- Vị trí  : {path}\n"
            f"- Nội dung: {content}\n"
        )
    lines.append(f"## CÂU HỎI\n{query}")
    return "\n".join(lines)


def _parse_llm_response(raw: str, docs: List[Dict]) -> Tuple[str, List[Dict]]:
    """
    Parse JSON response từ LLM.
    Trả về (answer_text, used_docs).
    Fallback nếu JSON lỗi: trả về raw text + toàn bộ docs.
    """
    cleaned = raw.strip()

    # Strip mọi dạng markdown code fence (```json, ```JSON, ``` v.v.)
    cleaned = re.sub(r'^```[\w]*\s*', '', cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r'\s*```$',      '', cleaned, flags=re.MULTILINE)
    cleaned = cleaned.strip()

    # Nếu LLM thêm text trước/sau JSON → trích phần JSON ra
    match = re.search(r'\{.*\}', cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)

    try:
        parsed = json.loads(cleaned)
    except (TypeError, ValueError) as e:
        logger.warning("JSON parse failed (%s), using raw fallback", e)
        logger.warning("Cleaned text was: %s", cleaned[:200])
        return raw, docs

    if not isinstance(parsed, dict):
        logger.warning(
            "JSON response validation failed (%s), using raw fallback",
            "parsed JSON is not an object",
        )
        return raw, docs

    answer = parsed.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        logger.warning(
            "JSON response validation failed (%s), using raw fallback",
            "answer is missing or not a non-empty string",
        )
        return raw, docs

    used_indices = parsed.get("used_chunks", [])
    used_docs = []
    invalid_count = 0
    if not isinstance(used_indices, list):
        logger.warning("Ignoring used_chunks because it is not a list")
        used_indices = []
    else:
        for idx in used_indices:
            if isinstance(idx, bool) or not isinstance(idx, int) or not 1 <= idx <= len(docs):
                invalid_count += 1
                continue
            used_docs.append(docs[idx - 1])
    if invalid_count:
        logger.warning("Ignored %d invalid used_chunks entries", invalid_count)

    logger.info("Parsed OK | used_chunks=%s", used_indices)
    return answer.strip(), used_docs


def _call_llm_with_fallback(
    messages: list,
    docs: List[Dict],
    source: str = "Qwen",
) -> Tuple[str, List[Dict]]:
    """
    Gọi LLM theo thứ tự ưu tiên:
      1. Qwen (primary)
      2. OpenAI (fallback khi Qwen lỗi/rỗng)
      3. Trả về thông báo lỗi + toàn bộ docs (last resort)

    Args:
        messages : danh sách messages đã build sẵn
        docs     : danh sách docs để parse used_chunks
        source   : label dùng trong log

    Returns:
        (answer_text, used_docs)
    """
    # 1. Thử Qwen
    qwen_error = None
    try:
        raw = _call_qwen(messages, max_tokens=LLM_MAX_TOKENS)
    except LLMError as e:
        qwen_error = e
        raw = ""
        logger.warning(
            "[%s] Qwen failed, falling back to OpenAI: %s",
            source, e, exc_info=True,
        )
    logger.info("[%s] Raw output (len=%d):\n%s", source, len(raw), raw[:500])

    if raw:
        answer, used_docs = _parse_llm_response(raw, docs)
        # Parse thành công và có answer thực sự
        if answer and answer != raw:
            logger.info("[%s] Qwen OK | used_docs=%d", source, len(used_docs))
            return answer, used_docs
        # Parse thất bại (raw fallback) nhưng raw không rỗng → vẫn dùng
        if answer:
            logger.warning("[%s] Qwen parse failed, using raw text", source)
            return answer, used_docs

    # 2. Qwen trả về rỗng hoặc lỗi → fallback OpenAI
    if qwen_error is None:
        logger.warning(
            "[%s] Qwen returned empty output, falling back to OpenAI for legal answer",
            source,
        )

    # OpenAI dùng max_tokens=1024 để tiết kiệm chi phí
    try:
        raw_fb = _call_openai(messages, max_tokens=1024)
    except LLMError as e:
        logger.error(
            "[%s] OpenAI fallback failed: %s",
            source, e, exc_info=True,
        )
        raw_fb = ""
    logger.info("[OpenAI-fallback] Raw output (len=%d):\n%s", len(raw_fb), raw_fb[:500])

    if raw_fb:
        answer_fb, used_docs_fb = _parse_llm_response(raw_fb, docs)
        if answer_fb:
            logger.info("[OpenAI-fallback] OK | used_docs=%d", len(used_docs_fb))
            return answer_fb, used_docs_fb

    # 3. Cả 2 đều lỗi → trả về thông báo + toàn bộ docs để UI vẫn hiện sources
    logger.error("[%s] Both Qwen and OpenAI failed for legal answer", source)
    return (
        "Xin lỗi, hệ thống đang gặp sự cố khi xử lý câu hỏi. "
        "Vui lòng thử lại sau.",
        docs,   # Trả về toàn bộ docs để UI vẫn hiện nguồn trích dẫn
    )


def generate_answer(
    question: str,
    docs: List[Dict],
    history: list,
) -> Tuple[str, List[Dict]]:
    """
    Sinh câu trả lời có cấu trúc.
    Thứ tự ưu tiên: Qwen2.5-7B → fallback OpenAI → thông báo lỗi.

    Returns:
        (answer_text, used_sources)
        - answer_text  : câu trả lời theo cấu trúc [CĂN CỨ] / [NỘI DUNG] / [KẾT LUẬN]
        - used_sources : chỉ các doc LLM thực sự dùng
    """
    if not docs:
        return "Không tìm thấy tài liệu liên quan để trả lời câu hỏi này.", []

    user_content = _build_user_prompt(question, docs)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *history,
        {"role": "user",   "content": user_content},
    ]

    answer, used_docs = _call_llm_with_fallback(messages, docs, source="Qwen-legal")

    if not used_docs and "chưa đủ thông tin" not in answer.lower():
        logger.info("used_docs empty but answer looks valid, keeping all docs as sources")

    return answer, used_docs


# ---------------------------------------------------------------------------
# 4. Chitchat answer  — Qwen2.5-7B, fallback OpenAI nếu Qwen lỗi
# ---------------------------------------------------------------------------

_CHITCHAT_SYSTEM = "Bạn là trợ lý thông minh, trả lời thân thiện, ngắn gọn bằng tiếng Việt."

# Hardcode fallback cuối cùng khi cả Qwen lẫn OpenAI đều lỗi
_CHITCHAT_FALLBACK: Dict[str, str] = {
    "xin chào": "Xin chào! Tôi là trợ lý hành chính công. Bạn cần hỗ trợ về thủ tục hành chính hoặc pháp luật Việt Nam không?",
    "chào":     "Chào bạn! Tôi có thể giúp gì cho bạn hôm nay?",
    "hello":    "Xin chào! Tôi là trợ lý hành chính công. Bạn cần hỏi gì?",
    "hi":       "Xin chào! Bạn cần hỗ trợ gì không?",
    "cảm ơn":   "Không có gì! Nếu bạn cần hỗ trợ thêm, đừng ngại hỏi nhé.",
    "thanks":   "Không có gì! Nếu bạn cần hỗ trợ thêm, đừng ngại hỏi nhé.",
}

_CHITCHAT_DEFAULT = (
    "Xin chào! Tôi là trợ lý hành chính công, hỗ trợ tra cứu "
    "thủ tục hành chính và pháp luật Việt Nam. Bạn cần hỏi gì không?"
)


def chitchat_answer(question: str) -> str:
    # 1. Thử Qwen trước
    qwen_error = None
    try:
        result = _call_qwen([
            {"role": "system", "content": _CHITCHAT_SYSTEM},
            {"role": "user",   "content": question},
        ])
    except LLMError as e:
        qwen_error = e
        logger.warning("Qwen failed for chitchat, falling back to OpenAI: %s", e, exc_info=True)
        result = ""

    # 2. Nếu Qwen lỗi (500, timeout...) → fallback sang OpenAI
    if not result:
        if qwen_error is None:
            logger.warning("Qwen returned empty output for chitchat, falling back to OpenAI")
        try:
            result = _call_openai([
                {"role": "system", "content": _CHITCHAT_SYSTEM},
                {"role": "user",   "content": question},
            ], max_tokens=256)
        except LLMError as e:
            logger.error("OpenAI fallback failed for chitchat: %s", e, exc_info=True)
            result = ""

    # 3. Nếu cả 2 đều lỗi → dùng hardcode theo từ khóa
    if not result:
        logger.error("Both Qwen and OpenAI failed for chitchat, using hardcoded fallback")
        q_lower = question.lower().strip()
        for key, reply in _CHITCHAT_FALLBACK.items():
            if key in q_lower:
                return reply
        return _CHITCHAT_DEFAULT

    return result