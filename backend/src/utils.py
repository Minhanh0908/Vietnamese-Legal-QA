import hashlib
import logging.config
import secrets


def setup_logging():
    logging.config.dictConfig({
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "default": {"format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"},
        },
        "handlers": {
            "default": {
                "level": "INFO",
                "formatter": "default",
                "class": "logging.StreamHandler",
            },
        },
        "loggers": {"": {"handlers": ["default"], "level": "INFO"}},
    })


def generate_request_id(max_length: int = 32) -> str:
    random_string = secrets.token_hex(16)
    h = hashlib.sha256()
    h.update(random_string.encode("utf-8"))
    return h.hexdigest()[:max_length]