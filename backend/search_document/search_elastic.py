"""
search_elastic.py
-----------------
BM25 search dùng Elasticsearch + Underthesea Vietnamese tokenizer.
Output: list[dict] với chunk_id, law_title, path, content, url, score.
"""

import logging
from typing import List, Dict

from elasticsearch import Elasticsearch
from underthesea import word_tokenize

from config import ES_HOST, ES_INDEX

logger = logging.getLogger("bm25_search")

# Lazy singleton
_es_client: Elasticsearch = None


def _get_client() -> Elasticsearch:
    global _es_client
    if _es_client is None:
        _es_client = Elasticsearch(ES_HOST, request_timeout=30)
        if not _es_client.ping():
            raise ConnectionError(f"Cannot connect to Elasticsearch at {ES_HOST}")
        logger.info("Elasticsearch connected ✓")
    return _es_client


def _preprocess(query: str) -> str:
    """Lowercase + Vietnamese word tokenization."""
    return word_tokenize(query.lower().strip(), format="text")


def search_bm25(query: str, top_k: int = 100) -> List[Dict]:
    """
    BM25 keyword search trên Vietnamese legal documents.

    Args:
        query: Raw user query (tiếng Việt)
        top_k: Số kết quả trả về

    Returns:
        list[dict]: rank, score, law_id, chunk_id, law_title, path, content, url
    """
    es = _get_client()
    processed = _preprocess(query)

    response = es.search(
        index=ES_INDEX,
        body={
            "query": {
                "match": {
                    "search_text": {
                        "query": processed,
                        "operator": "or",
                    }
                }
            },
            "size": top_k,
        },
    )

    results = []
    for rank, hit in enumerate(response["hits"]["hits"], 1):
        src = hit["_source"]
        results.append({
            "rank":      rank,
            "score":     hit["_score"],
            "law_id":    src.get("law_id", ""),
            "chunk_id":  src.get("chunk_id", ""),
            "law_title": src.get("law_title", ""),
            "path":      src.get("path_string", ""),
            "content":   src.get("content", ""),
            "url":       src.get("url", ""),
        })

    logger.info("BM25 search: %d results", len(results))
    return results