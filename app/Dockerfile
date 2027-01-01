FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

RUN groupadd --system app && \
    useradd --system --gid app --home-dir /app app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=app:app entrypoint/ ./entrypoint/
COPY --chown=app:app adapters/ ./adapters/
COPY --chown=app:app domain/ ./domain/
COPY --chown=app:app entities/ ./entities/

USER app

EXPOSE 8080

CMD ["uvicorn", "entrypoint.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8080", \
     "--workers", "1", \
     "--timeout-graceful-shutdown", "180", \
     "--log-level", "info", \
     "--access-log"]
