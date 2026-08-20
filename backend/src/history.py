"""
history.py
----------
Lưu và lấy lịch sử hội thoại.
- Redis  : quản lý conversation_id theo session (bot_id + user_id)
- MongoDB: lưu từng lượt hội thoại
"""

import logging
from datetime import datetime

import redis
from pymongo import MongoClient
from redis.exceptions import RedisError
from pymongo.errors import PyMongoError

from config import (
    REDIS_HOST, REDIS_PORT,
    MONGO_URI, MONGO_DB, MONGO_COLLECTION,
)
from utils import generate_request_id

logger = logging.getLogger(__name__)

# --- Redis (session key) ---
_redis = redis.StrictRedis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

# --- MongoDB (message storage) ---
_mongo = MongoClient(MONGO_URI)
_col = _mongo[MONGO_DB][MONGO_COLLECTION]


# ---------------------------------------------------------------------------
# Session key helpers
# ---------------------------------------------------------------------------

def _session_key(bot_id: str, user_id: str) -> str:
    return f"{bot_id}.{user_id}"


def get_or_create_conversation_id(bot_id: str, user_id: str, ttl: int = 3600) -> str:
    key = _session_key(bot_id, user_id)
    try:
        cid = _redis.get(key)
        if cid:
            _redis.expire(key, ttl)
            return cid
        cid = generate_request_id()
        _redis.set(key, cid, ex=ttl)
        return cid
    except RedisError as e:
        logger.error(f"Redis error: {e}", exc_info=True)
        return generate_request_id()  # fallback: tạo id mới, không lưu cache


# ---------------------------------------------------------------------------
# MongoDB helpers
# ---------------------------------------------------------------------------

def save_message(conversation_id: str, bot_id: str, user_id: str,
                 message: str, is_user: bool) -> bool:
    doc = {
        "conversation_id": conversation_id,
        "bot_id": bot_id,
        "user_id": user_id,
        "role": "user" if is_user else "assistant",
        "message": message,
        "created_at": datetime.utcnow(),
    }
    try:
        _col.insert_one(doc)
    except PyMongoError as e:
        logger.error(f"MongoDB save error for {conversation_id}: {e}", exc_info=True)
        return False
    logger.debug(f"Saved {'user' if is_user else 'assistant'} message to {conversation_id}")
    return True


def load_recent_messages(conversation_id: str, limit: int = 10) -> list[dict]:
    """
    Lấy `limit` lượt hội thoại gần nhất (mỗi lượt = 1 message).
    Trả về list theo format OpenAI: [{"role": ..., "content": ...}]
    """
    try:
        docs = list(
            _col.find({"conversation_id": conversation_id})
                .sort("created_at", 1)
                .limit(limit)
        )
    except PyMongoError as e:
        logger.error(f"MongoDB load error for {conversation_id}: {e}", exc_info=True)
        return []

    history = []
    skipped = 0
    for doc in docs:
        if not doc.get("role") or "message" not in doc:
            skipped += 1
            continue
        history.append({"role": doc["role"], "content": doc["message"]})
    if skipped:
        logger.warning("Skipped %d malformed history documents", skipped)
    return history