import logging

import utils


def test_generate_request_id_default_length_and_charset():
    rid = utils.generate_request_id()
    assert len(rid) == 32
    assert all(c in "0123456789abcdef" for c in rid)


def test_generate_request_id_respects_max_length():
    assert len(utils.generate_request_id(max_length=8)) == 8


def test_generate_request_id_caps_at_sha256_hex_length():
    assert len(utils.generate_request_id(max_length=1000)) == 64


def test_generate_request_id_is_unique():
    ids = {utils.generate_request_id() for _ in range(200)}
    assert len(ids) == 200


def test_setup_logging_configures_root_logger():
    utils.setup_logging()
    root = logging.getLogger()
    assert root.level == logging.INFO
    assert root.handlers
    assert isinstance(root.handlers[0], logging.StreamHandler)


def test_setup_logging_keeps_existing_loggers_enabled():
    existing = logging.getLogger("legal_qa.existing")
    utils.setup_logging()
    assert existing.disabled is False
