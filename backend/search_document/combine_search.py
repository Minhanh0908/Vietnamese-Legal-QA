"""
combine_search.py
-----------------
Hybrid retrieval: BGE-M3 (top-100) + BM25 (top-100) → linear fusion → top-50
"""

import logging
from typing import List, Dict

from search_document.search_with_bge import BGESearch
from search_document.search_elastic import search_bm25
from errors import RetrievalError

logger = logging.getLogger("hybrid_search")

_bge_instance: BGESearch = None

def _get_bge() -> BGESearch:
    global _bge_instance
    if _bge_instance is None:
        _bge_instance = BGESearch()
    return _bge_instance


class CombinedSearch:
    """
    BGE-M3 top-100 + BM25 top-100 → linear fusion α=0.7 → top-50 candidates
    """

    def __init__(self, alpha: float = 0.7):
        self.alpha = alpha
        self.bge   = _get_bge()
        logger.info("CombinedSearch ready  alpha=%.2f", alpha)

    @staticmethod
    def _normalize(results: List[Dict]) -> List[Dict]:
        if not results: return results
        scores = [r["score"] for r in results]
        lo, hi = min(scores), max(scores)
        for r in results:
            r["norm"] = 1.0 if hi == lo else (r["score"] - lo) / (hi - lo)
        return results

    def search(self, query: str, top_k: int = 50) -> List[Dict]:
        """
        Args:
            query : câu hỏi
            top_k : số candidates trả về sau fusion (mặc định 50)
        Returns:
            list[dict] sorted theo final_score desc
        """
        BGE_K  = 100   # lấy top-100 từ BGE
        BM25_K = 100   # lấy top-100 từ BM25
        FUSE_K = top_k # giữ top-50 sau fusion

        bge_results, bm25_results = [], []
        bge_error = bm25_error = None

        try:
            bge_results = self.bge.search(query, limit=BGE_K)
            logger.info("BGE: %d results", len(bge_results))
        except Exception as e:
            logger.error("BGE search error: %s", e, exc_info=True)
            bge_error = e

        try:
            bm25_results = search_bm25(query, top_k=BM25_K)
            logger.info("BM25: %d results", len(bm25_results))
        except Exception as e:
            logger.error("BM25 search error: %s", e, exc_info=True)
            bm25_error = e

        if bge_error and bm25_error:
            raise RetrievalError(
                "Both BGE and BM25 retrieval legs failed"
            ) from bm25_error

        if bge_error:
            logger.warning(
                "Hybrid retrieval is partial: BGE failed; using BM25 results only"
            )
        if bm25_error:
            logger.warning(
                "Hybrid retrieval is partial: BM25 failed; using BGE results only"
            )

        logger.info("Retrieved — BGE: %d | BM25: %d", len(bge_results), len(bm25_results))

        bge_results  = self._normalize(bge_results)
        bm25_results = self._normalize(bm25_results)

        # Merge theo chunk_id
        merged: Dict[str, Dict] = {}
        skipped_chunk_ids = 0
        for r in bm25_results:
            cid = r.get("chunk_id")
            if not cid:
                skipped_chunk_ids += 1
                continue
            merged[cid] = {**r, "bm25_score": r["norm"], "bge_score": 0.0}
        for r in bge_results:
            cid = r.get("chunk_id")
            if not cid:
                skipped_chunk_ids += 1
                continue
            if cid not in merged:
                merged[cid] = {**r, "bge_score": r["norm"], "bm25_score": 0.0}
            else:
                merged[cid]["bge_score"] = r["norm"]
        if skipped_chunk_ids:
            logger.warning(
                "Skipped %d retrieval results missing chunk_id",
                skipped_chunk_ids,
            )

        # Linear fusion
        fused = []
        for item in merged.values():
            item["final_score"] = (
                self.alpha * item["bge_score"]
                + (1 - self.alpha) * item["bm25_score"]
            )
            fused.append(item)

        fused.sort(key=lambda x: x["final_score"], reverse=True)
        result = fused[:FUSE_K]
        logger.info("Hybrid fusion: %d unique → top %d", len(fused), len(result))
        return result
