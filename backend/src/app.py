# """
# app.py
# ------
# FastAPI backend — sync, không Celery.

# Endpoints:
#   GET  /              health check
#   POST /retrieval     hybrid search + rerank (test/debug)
#   POST /chat/complete full RAG pipeline
# """

# import logging
# from typing import Optional, List, Dict

# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel

# from utils import setup_logging
# from brain import detect_route, rewrite_query, generate_answer, chitchat_answer
# from search_document.combine_search import CombinedSearch
# from search_document.reranking import BGEReranker
# from history import get_or_create_conversation_id, save_message, load_recent_messages
# from config import TOP_K_SEARCH, TOP_K_RERANK, APP_HOST, APP_PORT

# setup_logging()
# logger = logging.getLogger(__name__)

# # --- Khởi tạo một lần khi server start ---
# _retriever = CombinedSearch()
# _reranker  = BGEReranker()

# app = FastAPI(title="Legal QA API", version="2.0")


# # ---------------------------------------------------------------------------
# # Schemas
# # ---------------------------------------------------------------------------

# class ChatRequest(BaseModel):
#     bot_id: Optional[str] = "bot_Legal_VN"
#     user_id: str
#     message: str


# class RetrievalRequest(BaseModel):
#     query: str
#     top_k_search: int = TOP_K_SEARCH
#     top_k_rerank: int = TOP_K_RERANK


# # ---------------------------------------------------------------------------
# # Helpers
# # ---------------------------------------------------------------------------

# def _format_source(doc: Dict, rank: int) -> Dict:
#     """Chuẩn hóa một doc thành source object trả về UI."""
#     return {
#         "rank":         rank,
#         "rerank_score": round(doc.get("rerank_score", 0), 4),
#         "chunk_id":     doc.get("chunk_id", ""),
#         "law_title":    doc.get("law_title", ""),
#         "path":         doc.get("path", ""),
#         "content":      doc.get("content", ""),
#         "url":          doc.get("url", ""),
#     }


# # ---------------------------------------------------------------------------
# # Endpoints
# # ---------------------------------------------------------------------------

# @app.get("/")
# def root():
#     return {"status": "ok", "service": "Legal QA API v2"}


# @app.post("/retrieval")
# def retrieval(req: RetrievalRequest):
#     """
#     Test/debug endpoint: hybrid search + rerank, không qua LLM.
#     Trả về toàn bộ top_k docs với metadata đầy đủ.
#     """
#     try:
#         candidates: List[Dict] = _retriever.search(req.query, top_k=req.top_k_search)
#         top_docs: List[Dict]   = _reranker.rerank(req.query, candidates, top_k=req.top_k_rerank)
#         results = [_format_source(d, i) for i, d in enumerate(top_docs, 1)]
#         return {"query": req.query, "results": results}
#     except Exception as e:
#         logger.error("Retrieval error: %s", e)
#         raise HTTPException(status_code=500, detail=str(e))


# @app.post("/chat/complete")
# def complete(req: ChatRequest):
#     """
#     Chat endpoint — xử lý đồng bộ.

#     Pipeline:
#       1. Lưu câu hỏi vào MongoDB
#       2. Lấy lịch sử hội thoại
#       3. OpenAI: route (legal / chitchat)
#       4a. [legal]
#             - OpenAI rewrite query
#             - Hybrid retrieve (BGE dense + BM25)
#             - BGE reranker finetuned
#             - Qwen generate (JSON: answer + used_chunks)
#             - Parse → chỉ giữ sources LLM thực sự dùng
#       4b. [chitchat] Qwen trả lời trực tiếp
#       5. Lưu câu trả lời + trả về response
#     """
#     if not req.user_id or not req.message:
#         raise HTTPException(status_code=400, detail="user_id và message là bắt buộc")

#     logger.info("Request: user=%s bot=%s | '%s'", req.user_id, req.bot_id, req.message[:60])

#     # 1. Session
#     conv_id = get_or_create_conversation_id(req.bot_id, req.user_id)

#     # 2. Lưu câu hỏi
#     save_message(conv_id, req.bot_id, req.user_id, req.message, is_user=True)

#     # 3. Lấy lịch sử (bỏ message vừa lưu)
#     history = load_recent_messages(conv_id, limit=11)[:-1]

#     # 4. Route
#     route = detect_route(history, req.message)
#     sources: List[Dict] = []

#     if route == "legal":
#         # ── Rewrite ──────────────────────────────────────────────────
#         standalone = rewrite_query(history, req.message)
#         logger.info("Standalone query: '%s'", standalone)

#         # ── Retrieve ─────────────────────────────────────────────────
#         candidates = _retriever.search(standalone, top_k=TOP_K_SEARCH)
#         top_docs   = _reranker.rerank(standalone, candidates, top_k=TOP_K_RERANK)
#         logger.info("top_docs count: %d", len(top_docs))

#         # ── Generate (JSON output: answer + used_chunks) ──────────────
#         answer, used_docs = generate_answer(req.message, top_docs, history)

#         # ── Chỉ giữ sources LLM thực sự dùng ─────────────────────────
#         # used_docs là subset của top_docs đã được parse từ JSON response
#         sources = [_format_source(d, i) for i, d in enumerate(used_docs, 1)]
#         logger.info(
#             "Sources: %d/%d docs actually used by LLM",
#             len(sources), len(top_docs),
#         )

#     else:
#         # ── Chitchat ─────────────────────────────────────────────────
#         answer = chitchat_answer(req.message)

#     # 5. Lưu câu trả lời
#     save_message(conv_id, req.bot_id, req.user_id, answer, is_user=False)

#     logger.info("Response (len=%d): %s", len(answer), answer[:80])
#     return {
#         "role":    "assistant",
#         "content": answer,
#         "sources": sources,   # [] nếu chitchat hoặc LLM không dùng doc nào
#     }


# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run("app:app", host=APP_HOST, port=APP_PORT, workers=1, log_level="info")

"""
app.py
------
FastAPI backend — sync, không Celery.

Endpoints:
  GET  /              health check
  POST /retrieval     hybrid search + rerank (test/debug)
  POST /chat/complete full RAG pipeline
"""

import logging
from typing import Optional, List, Dict

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from utils import setup_logging
from brain import (
    detect_route, rewrite_query, generate_answer, chitchat_answer,
    validate_startup_config,
)
from search_document.combine_search import CombinedSearch
from search_document.reranking import BGEReranker
from history import get_or_create_conversation_id, save_message, load_recent_messages
from config import TOP_K_SEARCH, TOP_K_RERANK, APP_HOST, APP_PORT
from errors import AppError

setup_logging()
logger = logging.getLogger(__name__)

# --- Khởi tạo một lần khi server start ---
_retriever = CombinedSearch()
_reranker  = BGEReranker()

app = FastAPI(title="Legal QA API", version="2.1")


@app.on_event("startup")
def check_startup_config():
    validate_startup_config()


@app.exception_handler(AppError)
async def handle_app_error(request: Request, exc: AppError):
    logger.error("Upstream dependency error: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=503,
        content={"detail": "Dịch vụ phụ trợ đang tạm thời không khả dụng. Vui lòng thử lại sau."},
    )


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    bot_id: Optional[str] = "bot_Legal_VN"
    user_id: str
    message: str


class RetrievalRequest(BaseModel):
    query: str
    top_k_search: int = TOP_K_SEARCH
    top_k_rerank: int = TOP_K_RERANK


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_source(doc: Dict, rank: int) -> Dict:
    """Chuẩn hóa một doc thành source object trả về UI."""
    return {
        "rank":         rank,
        "rerank_score": round(doc.get("rerank_score", 0), 4),
        "chunk_id":     doc.get("chunk_id", ""),
        "law_title":    doc.get("law_title", ""),
        "path":         doc.get("path", ""),
        "content":      doc.get("content", ""),
        "url":          doc.get("url", ""),
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {"status": "ok", "service": "Legal QA API v2.1"}


@app.post("/retrieval")
def retrieval(req: RetrievalRequest):
    """
    Test/debug endpoint: hybrid search + rerank, không qua LLM.
    Trả về toàn bộ top_k docs với metadata đầy đủ.
    """
    try:
        candidates: List[Dict] = _retriever.search(req.query, top_k=req.top_k_search)
        top_docs: List[Dict]   = _reranker.rerank(req.query, candidates, top_k=req.top_k_rerank)
        results = [_format_source(d, i) for i, d in enumerate(top_docs, 1)]
        return {"query": req.query, "results": results}
    except AppError:
        raise
    except Exception as e:
        logger.error("Retrieval error: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Đã xảy ra lỗi khi tra cứu. Vui lòng thử lại sau.",
        )


@app.post("/chat/complete")
def complete(req: ChatRequest):
    """
    Chat endpoint — xử lý đồng bộ.

    Pipeline:
      1. Validate input
      2. Lấy/tạo session, lưu câu hỏi vào MongoDB
      3. Lấy lịch sử hội thoại
      4. OpenAI: route (legal / chitchat)
      4a. [legal]
            - OpenAI rewrite query
            - Hybrid retrieve (BGE dense + BM25)
            - BGE reranker finetuned
            - Qwen generate (JSON: answer + used_chunks)
            - Parse → chỉ giữ sources LLM thực sự dùng
      4b. [chitchat]
            - Qwen trả lời trực tiếp
            - Fallback OpenAI nếu Qwen lỗi
            - Fallback hardcode nếu cả 2 đều lỗi
      5. Guard: đảm bảo answer không bao giờ rỗng
      6. Lưu câu trả lời + trả về response
    """
    # 1. Validate
    if not req.user_id or not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="user_id và message là bắt buộc")

    try:
        logger.info("Request: user=%s bot=%s | '%s'", req.user_id, req.bot_id, req.message[:60])

        # 2. Session + lịch sử trước khi lưu câu hỏi
        conv_id = get_or_create_conversation_id(req.bot_id, req.user_id)
        history = load_recent_messages(conv_id, limit=10)
        if not save_message(conv_id, req.bot_id, req.user_id, req.message, is_user=True):
            logger.warning("User message was not persisted for %s", conv_id)

        # 3. Route
        route = detect_route(history, req.message)
        sources: List[Dict] = []

        if route == "legal":
            # ── Rewrite ──────────────────────────────────────────────────
            standalone = rewrite_query(history, req.message)
            logger.info("Standalone query: '%s'", standalone)

            # ── Retrieve ─────────────────────────────────────────────────
            candidates = _retriever.search(standalone, top_k=TOP_K_SEARCH)
            top_docs   = _reranker.rerank(standalone, candidates, top_k=TOP_K_RERANK)
            logger.info("top_docs count: %d", len(top_docs))

            # ── Generate (JSON output: answer + used_chunks) ─────────────
            answer, used_docs = generate_answer(req.message, top_docs, history)

            # ── Chỉ giữ sources LLM thực sự dùng ────────────────────────
            sources = [_format_source(d, i) for i, d in enumerate(used_docs, 1)]
            logger.info(
                "Sources: %d/%d docs actually used by LLM",
                len(sources), len(top_docs),
            )

        else:
            # ── Chitchat: Qwen → fallback OpenAI → fallback hardcode ─────
            answer = chitchat_answer(req.message)

        # 5. Guard cuối: không bao giờ trả về answer rỗng
        if not answer or not answer.strip():
            answer = (
                "Xin lỗi, hệ thống đang gặp sự cố. "
                "Vui lòng thử lại sau hoặc liên hệ hỗ trợ."
            )
            logger.error("Empty answer after all processing for message: '%s'", req.message[:60])

        # 6. Lưu câu trả lời
        if not save_message(conv_id, req.bot_id, req.user_id, answer, is_user=False):
            logger.warning("Assistant message was not persisted for %s", conv_id)

        logger.info("Response (len=%d): %s", len(answer), answer[:80])
        return {
            "role":    "assistant",
            "content": answer,
            "sources": sources,   # [] nếu chitchat hoặc LLM không dùng doc nào
        }
    except AppError:
        raise
    except Exception as e:
        logger.error("Chat pipeline error: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Đã xảy ra lỗi khi xử lý câu hỏi. Vui lòng thử lại sau.",
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host=APP_HOST, port=APP_PORT, workers=1, log_level="info")