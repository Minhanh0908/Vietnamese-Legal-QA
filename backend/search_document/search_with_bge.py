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

logger = logging.getLogger("bge_search")


class BGESearch:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        self.collection = QDRANT_COLLECTION
        self.api_url = BGE_API_URL
        logger.info(f"BGESearch via API: {self.api_url}")

    def _encode(self, query: str):
        resp = requests.post(
            f"{self.api_url}/embed",
            json={"query": query},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["dense"], data["sparse_indices"], data["sparse_values"]

    def search(self, query: str, limit: int = 30) -> List[Dict]:
        dense, indices, values = self._encode(query)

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

        outputs = []
        for rank, p in enumerate(results.points, 1):
            payload = p.payload
            outputs.append({
                "rank":      rank,
                "score":     p.score,
                "chunk_id":  payload.get("chunk_id", ""),
                "law_title": payload.get("law_title", ""),
                "path":      payload.get("path_string", ""),
                "content":   payload.get("content", ""),
                "url":       payload.get("url", ""),
            })

        logger.info(f"BGE search: {len(outputs)} results")
        return outputs
