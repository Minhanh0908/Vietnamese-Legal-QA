"""Các tiện ích xử lý văn bản tiếng Việt."""

from underthesea import word_tokenize


def preprocess_vietnamese(text: str) -> str:
    """Chuẩn hóa và tách từ văn bản tiếng Việt."""
    if not text:
        return ""
    return word_tokenize(text.lower().strip(), format="text")
