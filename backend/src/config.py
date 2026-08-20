import os
from dotenv import load_dotenv

load_dotenv()

# === OpenAI (router + query rewrite) ===
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL      = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# === Qwen2.5-7B via vLLM (answer generation) ===
LLM_BASE_URL    = os.getenv("LLM_BASE_URL",   "http://localhost:8000/v1")
LLM_API_KEY     = os.getenv("LLM_API_KEY",    "EMPTY")
LLM_MODEL_NAME  = os.getenv("LLM_MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")
LLM_MAX_TOKENS  = int(os.getenv("LLM_MAX_TOKENS", 1024))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.1))

# === BGE API (RunPod port 8001) ===
BGE_API_URL = os.getenv("BGE_API_URL", "http://localhost:8001")

# === Qdrant Cloud ===
QDRANT_URL        = os.getenv("QDRANT_URL",        "")
QDRANT_API_KEY    = os.getenv("QDRANT_API_KEY",    "")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "law_bge_m3")

# === Elasticsearch (BM25) ===
ES_HOST  = os.getenv("ES_HOST",  "http://localhost:9200")
ES_INDEX = os.getenv("ES_INDEX", "laws_bm25")

# === MongoDB (chat history) ===
MONGO_URI        = os.getenv("MONGO_URI",        "mongodb://localhost:27017/")
MONGO_DB         = os.getenv("MONGO_DB",         "final_project")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "history_chat")

# === Redis (session key) ===
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))

# === Retrieval params ===
TOP_K_SEARCH = int(os.getenv("TOP_K_SEARCH", 30))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", 5))

# Giới hạn cứng cho tham số client gửi lên (chống lạm dụng tài nguyên)
MAX_TOP_K_SEARCH = int(os.getenv("MAX_TOP_K_SEARCH", 100))
MAX_TOP_K_RERANK = int(os.getenv("MAX_TOP_K_RERANK", 20))
MAX_MESSAGE_LENGTH = int(os.getenv("MAX_MESSAGE_LENGTH", 2000))

# === App ===
APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("APP_PORT", 8002))

# === Security ===
# API key bắt buộc cho các endpoint chat/retrieval (header: X-API-Key).
# Để rỗng chỉ khi chạy local trên loopback.
API_KEY = os.getenv("API_KEY", "")


def _env_flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# OpenAPI/Swagger chỉ bật khi phát triển
ENABLE_DOCS = _env_flag("ENABLE_DOCS")
# Endpoint debug /retrieval chỉ bật khi cần đánh giá module truy xuất
ENABLE_DEBUG_ENDPOINTS = _env_flag("ENABLE_DEBUG_ENDPOINTS")
