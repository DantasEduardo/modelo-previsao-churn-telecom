import json
import logging
import re

import pytest
from pythonjsonlogger.json import JsonFormatter

from domain.logging_config import setup_logging


@pytest.fixture(autouse=True)
def restore_logging():
    """setup_logging() mexe no logger raiz e em captureWarnings (estado global): restaura ao fim de cada teste."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers = handlers
    root.setLevel(level)
    logging.captureWarnings(False)


def test_installs_exactly_one_json_handler_even_when_called_twice():
    setup_logging(); setup_logging()
    root = logging.getLogger()
    assert len(root.handlers) == 1
    assert isinstance(root.handlers[0].formatter, JsonFormatter)


def test_default_level_is_info(monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    setup_logging()
    assert logging.getLogger().level == logging.INFO


@pytest.mark.parametrize("value, expected", [("debug", logging.DEBUG), ("WARNING", logging.WARNING), ("error", logging.ERROR)])
def test_level_comes_from_the_environment(monkeypatch, value, expected):
    monkeypatch.setenv("LOG_LEVEL", value)
    setup_logging()
    assert logging.getLogger().level == expected


def test_invalid_level_fails_at_startup(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "NAO_EXISTE")
    with pytest.raises(ValueError):
        setup_logging()


def test_each_log_line_is_a_json_object_with_renamed_fields(capsys, monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    setup_logging()
    logging.getLogger("meu.modulo").info("ola mundo", extra={"request_id": "abc-123", "latency_ms": 1.5})
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (record["level"], record["logger"], record["message"]) == ("INFO", "meu.modulo", "ola mundo")
    assert (record["request_id"], record["latency_ms"]) == ("abc-123", 1.5)
    assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", record["timestamp"])
    assert not {"asctime", "levelname", "name"} & set(record)


def test_messages_below_the_level_are_not_emitted(capsys, monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    setup_logging()
    logging.getLogger("meu.modulo").debug("ruido")
    assert capsys.readouterr().out == ""


def test_exceptions_keep_their_traceback_in_the_log(capsys, monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    setup_logging()
    try:
        1 / 0
    except ZeroDivisionError:
        logging.getLogger("meu.modulo").exception("falhou")
    assert "ZeroDivisionError" in capsys.readouterr().out
