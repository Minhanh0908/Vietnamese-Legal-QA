import importlib

import pytest

import config


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch):
    """Ignore any local .env and restore the baseline module after each test."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    yield
    monkeypatch.undo()
    importlib.reload(config)


def _reload(monkeypatch, **env):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return importlib.reload(config)


def test_defaults_are_applied_when_env_missing(monkeypatch):
    for key in ("LLM_MODEL_NAME", "ES_INDEX", "MONGO_DB", "TOP_K_RERANK", "APP_PORT"):
        monkeypatch.delenv(key, raising=False)
    cfg = importlib.reload(config)
    assert cfg.LLM_MODEL_NAME == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg.ES_INDEX == "laws_bm25"
    assert cfg.MONGO_DB == "final_project"
    assert cfg.TOP_K_RERANK == 5
    assert cfg.APP_PORT == 8002


def test_env_overrides_are_read(monkeypatch):
    cfg = _reload(
        monkeypatch,
        ES_INDEX="custom_index",
        MONGO_URI="mongodb://db:27017/",
        BGE_API_URL="http://bge:8001",
    )
    assert cfg.ES_INDEX == "custom_index"
    assert cfg.MONGO_URI == "mongodb://db:27017/"
    assert cfg.BGE_API_URL == "http://bge:8001"


def test_numeric_settings_are_coerced(monkeypatch):
    cfg = _reload(
        monkeypatch,
        LLM_MAX_TOKENS="2048",
        LLM_TEMPERATURE="0.7",
        REDIS_PORT="6380",
        TOP_K_SEARCH="50",
        APP_PORT="9000",
    )
    assert cfg.LLM_MAX_TOKENS == 2048
    assert isinstance(cfg.LLM_MAX_TOKENS, int)
    assert cfg.LLM_TEMPERATURE == 0.7
    assert cfg.REDIS_PORT == 6380
    assert cfg.TOP_K_SEARCH == 50
    assert cfg.APP_PORT == 9000
