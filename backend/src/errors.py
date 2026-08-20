"""Application errors raised for upstream and dependency failures."""


class AppError(Exception):
    """Base class for expected application failures."""


class RetrievalError(AppError):
    """A retrieval dependency or response failed."""


class RerankError(AppError):
    """The reranking dependency or response failed."""


class LLMError(AppError):
    """An LLM provider or response failed."""
