
import logging
import os
import sys

from pythonjsonlogger.json import JsonFormatter


def setup_logging() -> None:
    """
    Configura o logging da aplicação com saída JSON no stdout.

    Compatível com coletores de logs como:
    - AWS CloudWatch
    - Grafana Loki
    - Datadog
    """

    log_level = os.getenv("LOG_LEVEL", "INFO").upper()

    logger = logging.getLogger()

    logger.setLevel(log_level)

    # Evita duplicação de handlers em inicializações repetidas.
    logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)

    formatter = JsonFormatter(
        fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
        rename_fields={
            "asctime": "timestamp",
            "levelname": "level",
            "name": "logger",
        },
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    handler.setFormatter(formatter)

    logger.addHandler(handler)

    # Evita que logs de bibliotecas sejam descartados.
    logging.captureWarnings(True)
