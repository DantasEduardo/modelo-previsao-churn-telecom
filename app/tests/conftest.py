import joblib
import pytest

from payloads import build_pipeline, valid_payload


@pytest.fixture
def payload() -> dict:
    return valid_payload()


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    """Diretório com um model.joblib sintético no formato {'model': pipeline, 'meta': {...}}."""
    directory = tmp_path_factory.mktemp("model")
    joblib.dump({"model": build_pipeline(), "meta": {"version": "test-1.0"}}, directory / "model.joblib")
    return directory


@pytest.fixture
def model_env(monkeypatch, model_dir):
    """Aponta a API para o modelo sintético (a API lê SM_MODEL_DIR ao carregar, não ao importar)."""
    monkeypatch.setenv("SM_MODEL_DIR", str(model_dir))
    monkeypatch.delenv("MODEL_FILENAME", raising=False)
    return model_dir


@pytest.fixture
def client(model_env):
    """TestClient com o ciclo de vida (lifespan) da API ativo: o modelo é carregado na entrada e liberado na saída."""
    from fastapi.testclient import TestClient

    from entrypoint.server import app

    with TestClient(app) as test_client:
        yield test_client
