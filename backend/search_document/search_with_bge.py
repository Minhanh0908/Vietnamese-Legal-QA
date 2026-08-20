"""
search_with_bge.py
------------------
Gọi BGE API server trên RunPod để search thay vì load model local.
"""

import logging
import requests
from typing import List, Dict

from config import QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION, BGE_API_URL
from qdrant_client import QdrantClient, models
from errors import RetrievalError

logger = logging.getLogger("bge_search")


class BGESearch:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        self.collection = QDRANT_COLLECTION
        self.api_url = BGE_API_URL
        logger.info(f"BGESearch via API: {self.api_url}")

    def _encode(self, query: str):
        try:
            resp = requests.post(
                f"{self.api_url}/embed",
                json={"query": query},
                timeout=30,
            )
            resp.raise_for_status()
        except requests.RequestException as e:
            logger.error("BGE embedding request error: %s", e, exc_info=True)
            raise RetrievalError("BGE embedding request failed") from e

        try:
            data = resp.json()
        except (TypeError, ValueError) as e:
            logger.error("BGE embedding returned invalid JSON: %s", e, exc_info=True)
            raise RetrievalError("BGE embedding returned invalid JSON") from e

        try:
            return data["dense"], data["sparse_indices"], data["sparse_values"]
        except (KeyError, TypeError) as e:
            logger.error("BGE embedding response is missing fields: %s", e, exc_info=True)
            raise RetrievalError(
                "BGE embedding response is missing required fields"
            ) from e

    def search(self, query: str, limit: int = 30) -> List[Dict]:
        dense, indices, values = self._encode(query)

        try:
            results = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=dense, using="dense", limit=limit),
                    models.Prefetch(
                        query=models.SparseVector(indices=indices, values=values),
                        using="sparse", limit=limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                with_payload=True,
                limit=limit,
            )
            points = getattr(results, "points", None)
            if points is None:
                raise ValueError("Qdrant response is missing points")
        except RetrievalError:
            raise
        except Exception as e:
            logger.error("Qdrant query error: %s", e, exc_info=True)
            raise RetrievalError("Qdrant retrieval failed") from e

        try:
            outputs = []
            for rank, p in enumerate(points, 1):
                payload = p.payload if isinstance(p.payload, dict) else {}
                outputs.append({
                    "rank":      rank,
                    "score":     p.score,
                    "chunk_id":  payload.get("chunk_id", ""),
                    "law_title": payload.get("law_title", ""),
                    "path":      payload.get("path_string", ""),
                    "content":   payload.get("content", ""),
                    "url":       payload.get("url", ""),
                })
        except Exception as e:
            logger.error("Qdrant response has an invalid shape: %s", e, exc_info=True)
            raise RetrievalError("Qdrant returned an invalid response") from e

        logger.info(f"BGE search: {len(outputs)} results")
        return outputs
