"""
reranking.py
------------
Gọi BGE Reranker API server trên RunPod.
"""

import logging
import requests
from typing import List, Dict

from config import BGE_API_URL
from errors import RerankError

logger = logging.getLogger("bge_reranker")


class BGEReranker:
    def __init__(self):
        self.api_url = BGE_API_URL
        logger.info(f"BGEReranker via API: {self.api_url}")

    def rerank(self, query: str, docs: List[Dict], top_k: int = 5) -> List[Dict]:
        if not docs:
            return []

        valid_docs = [d for d in docs if isinstance(d.get("content"), str)]
        missing_content = len(docs) - len(valid_docs)
        if missing_content:
            logger.warning(
                "Skipped %d reranker input docs missing content", missing_content
            )
        if not valid_docs:
            return []

        documents = [d["content"] for d in valid_docs]

        try:
            resp = requests.post(
                f"{self.api_url}/rerank",
                json={"query": query, "documents": documents, "top_k": top_k},
                timeout=60,
            )
            resp.raise_for_status()
        except requests.RequestException as e:
            logger.error("Reranker request error: %s", e, exc_info=True)
            raise RerankError("Reranker request failed") from e

        try:
            response_data = resp.json()
            results = response_data["results"]
            if not isinstance(results, list):
                raise TypeError("results is not a list")
        except (KeyError, TypeError, ValueError) as e:
            logger.error("Reranker returned an invalid response: %s", e, exc_info=True)
            raise RerankError("Reranker returned an invalid response") from e

        content_to_doc = {d["content"]: d for d in valid_docs}
        reranked = []
        unmatched = 0
        for r in results:
            if not isinstance(r, dict) or "document" not in r or "score" not in r:
                try:
                    raise ValueError("reranker result is missing document or score")
                except ValueError as e:
                    logger.error("Reranker returned an invalid result: %s", e, exc_info=True)
                    raise RerankError("Reranker returned an invalid result") from e
            try:
                doc = content_to_doc.get(r["document"])
            except (TypeError, ValueError) as e:
                logger.error("Reranker result has an invalid document: %s", e, exc_info=True)
                raise RerankError("Reranker returned an invalid result") from e
            if doc is None:
                unmatched += 1
                continue
            doc = doc.copy()
            doc["rerank_score"] = r["score"]
            reranked.append(doc)

        if unmatched:
            logger.warning("Skipped %d unmatched reranker results", unmatched)
        if results and not reranked:
            try:
                raise ValueError("all reranker results were unmatched")
            except ValueError as e:
                logger.error("Reranker returned no matching input documents", exc_info=True)
                raise RerankError(
                    "Reranker results did not match input documents"
                ) from e

        logger.info(f"Reranker: {len(docs)} → top {len(reranked)}")
        return reranked
