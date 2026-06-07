"""
reranking.py
------------
Gọi BGE Reranker API server trên RunPod.
"""

import logging
import requests
from typing import List, Dict

from config import BGE_API_URL

logger = logging.getLogger("bge_reranker")


class BGEReranker:
    def __init__(self):
        self.api_url = BGE_API_URL
        logger.info(f"BGEReranker via API: {self.api_url}")

    def rerank(self, query: str, docs: List[Dict], top_k: int = 5) -> List[Dict]:
        if not docs:
            return []

        documents = [d["content"] for d in docs]

        resp = requests.post(
            f"{self.api_url}/rerank",
            json={"query": query, "documents": documents, "top_k": top_k},
            timeout=60,
        )
        resp.raise_for_status()
        results = resp.json()["results"]

        content_to_doc = {d["content"]: d for d in docs}
        reranked = []
        for r in results:
            doc = content_to_doc.get(r["document"], {}).copy()
            doc["rerank_score"] = r["score"]
            reranked.append(doc)

        logger.info(f"Reranker: {len(docs)} → top {len(reranked)}")
        return reranked
