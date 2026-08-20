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
from errors import RetrievalError

logger = logging.getLogger("bm25_search")

# Lazy singleton
_es_client: Elasticsearch = None


def _get_client() -> Elasticsearch:
    global _es_client
    if _es_client is None:
        try:
            client = Elasticsearch(ES_HOST, request_timeout=30)
            if not client.ping():
                raise ConnectionError(f"Cannot connect to Elasticsearch at {ES_HOST}")
            _es_client = client
            logger.info("Elasticsearch connected ✓")
        except Exception as e:
            _es_client = None
            logger.error("Elasticsearch connection error: %s", e, exc_info=True)
            raise RetrievalError(
                f"Elasticsearch connection failed for host {ES_HOST}"
            ) from e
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
    try:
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

        if not isinstance(response, dict):
            raise ValueError("Elasticsearch response is not an object")
        hits_data = response.get("hits")
        if not isinstance(hits_data, dict) or not isinstance(hits_data.get("hits"), list):
            raise ValueError("Elasticsearch response has an invalid hits shape")

        results = []
        for rank, hit in enumerate(hits_data["hits"], 1):
            if not isinstance(hit, dict):
                raise ValueError("Elasticsearch hit is not an object")
            src = hit.get("_source") or {}
            results.append({
                "rank":      rank,
                "score":     hit.get("_score", 0),
                "law_id":    src.get("law_id", ""),
                "chunk_id":  src.get("chunk_id", ""),
                "law_title": src.get("law_title", ""),
                "path":      src.get("path_string", ""),
                "content":   src.get("content", ""),
                "url":        src.get("url", ""),
            })

        logger.info("BM25 search: %d results", len(results))
        return results
    except RetrievalError:
        raise
    except Exception as e:
        logger.error(
            "Elasticsearch search error for index %s at %s: %s",
            ES_INDEX, ES_HOST, e, exc_info=True,
        )
        raise RetrievalError(
            f"Elasticsearch search failed for index {ES_INDEX} at {ES_HOST}"
        ) from e