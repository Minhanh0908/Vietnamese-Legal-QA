"""Các tiện ích chuẩn hóa tài liệu tìm kiếm."""

from typing import Mapping


def build_retrieval_result(payload: Mapping, rank: int, score) -> dict:
    """Chuẩn hóa payload thành kết quả retrieval."""
    return {
        "rank":      rank,
        "score":     score,
        "law_id":    payload.get("law_id", ""),
        "chunk_id":  payload.get("chunk_id", ""),
        "law_title": payload.get("law_title", ""),
        "path":      payload.get("path_string", ""),
        "content":   payload.get("content", ""),
        "url":       payload.get("url", ""),
    }


def build_source(doc: Mapping, rank: int) -> dict:
    """Chuẩn hóa doc thành source object trả về UI."""
    return {
        "rank":         rank,
        "rerank_score": round(doc.get("rerank_score", 0), 4),
        "chunk_id":     doc.get("chunk_id", ""),
        "law_title":    doc.get("law_title", ""),
        "path":         doc.get("path", ""),
        "content":      doc.get("content", ""),
        "url":          doc.get("url", ""),
    }
