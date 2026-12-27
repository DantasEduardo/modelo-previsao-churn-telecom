import json
import uuid
from unittest import mock

import pandas as pd
import pytest

from payloads import valid_payload


def post_json(client, body, content_type="application/json"):
    data = body if isinstance(body, (bytes, str)) else json.dumps(body)
    return client.post("/invocations", content=data, headers={"Content-Type": content_type})


def invocation_logs(client, payload, times=1):
    """Executa requisições válidas e devolve o `extra` de cada log 'Inferencia finalizada'."""
    from entrypoint import server

    with mock.patch.object(server.logger, "info") as info:
        responses = [post_json(client, payload) for _ in range(times)]
    extras = [c.kwargs["extra"] for c in info.call_args_list if c.args and c.args[0] == "Inferencia finalizada"]
    return responses, extras


INVALID_PAYLOADS = {
    "campo ausente": lambda p: {k: v for k, v in p.items() if k != "contract"},
    "categoria inválida": lambda p: {**p, "contract": "Weekly"},
    "número negativo": lambda p: {**p, "monthly_charges": -1},
    "campo extra (vazamento)": lambda p: {**p, "churn_score": 90},
    "texto em campo numérico": lambda p: {**p, "tenure_months": "abc"},
    "valor nulo": lambda p: {**p, "total_charges": None},
}


# ------------------------------------------------------------------------------------------ /ping
def test_ping_returns_200_when_model_is_loaded(client):
    """Health check do SageMaker. ATENÇÃO: falha enquanto o /ping exigir `app.state.setup`, que nada define no código.
    Correção: remover essa condição de server.py (ou definir app.state.setup = True em initialize())."""
    assert client.get("/ping").status_code == 200


def test_ping_returns_503_when_model_is_not_loaded(client):
    client.app.state.inference = None
    assert client.get("/ping").status_code == 503


def test_ping_only_accepts_get(client):
    assert client.post("/ping").status_code == 405


# ------------------------------------------------------------------------------------------ /invocations: sucesso
def test_invocations_returns_a_prediction(client, payload):
    response = post_json(client, payload)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert set(body) == {"prediction", "churn_probability", "prediction_confidence"}
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["prediction_confidence"] == pytest.approx(max(body["churn_probability"], 1 - body["churn_probability"]))


def test_response_matches_the_adapter_output(client, payload):
    expected = client.app.state.inference.predict(pd.DataFrame([payload]))
    assert post_json(client, payload).json() == pytest.approx(expected)


def test_same_input_gives_same_output(client, payload):
    assert post_json(client, payload).json() == post_json(client, payload).json()


@pytest.mark.parametrize("content_type", ["application/json", "application/json; charset=utf-8", "Application/JSON"])
def test_accepts_json_content_type_variants(client, payload, content_type):
    assert post_json(client, payload, content_type).status_code == 200


def test_missing_content_type_defaults_to_json(client, payload):
    assert client.post("/invocations", content=json.dumps(payload)).status_code == 200


# ------------------------------------------------------------------------------------------ /invocations: erros do cliente
@pytest.mark.parametrize("content_type", ["text/plain", "text/csv", "application/xml", "multipart/form-data"])
def test_unsupported_media_type_returns_415(client, payload, content_type):
    response = post_json(client, payload, content_type)
    assert (response.status_code, response.text) == (415, "Unsupported media type")


@pytest.mark.parametrize("body", [b"{isto nao e json", b"", "{'aspas': 'simples'}", b'{"a": 1,}'],
                         ids=["texto", "vazio", "aspas-simples", "virgula-final"])
def test_invalid_json_returns_400(client, body):
    response = post_json(client, body)
    assert (response.status_code, response.text) == (400, "JSON Invalido")


@pytest.mark.parametrize("make", INVALID_PAYLOADS.values(), ids=INVALID_PAYLOADS.keys())
def test_contract_violations_return_422(client, payload, make):
    response = post_json(client, make(payload))
    assert (response.status_code, response.text) == (422, "Payload invalido")


@pytest.mark.parametrize("body", ["[]", '"texto"', "123", "null"], ids=["lista", "string", "numero", "null"])
def test_json_that_is_not_an_object_returns_422(client, body):
    assert post_json(client, body).status_code == 422


def test_validation_details_are_not_leaked_to_the_client(client, payload):
    response = post_json(client, {**payload, "contract": "Weekly"})
    assert "contract" not in response.text and "Weekly" not in response.text


@pytest.mark.xfail(reason="Bytes que não são UTF-8 geram UnicodeDecodeError (não é JSONDecodeError) e hoje viram 500; "
                          "deveria ser 400. Ao corrigir o server.py, remova este marcador.", strict=False)
def test_non_utf8_body_should_return_400(client):
    assert post_json(client, b"\xff\xfe\x00").status_code == 400


# ------------------------------------------------------------------------------------------ /invocations: erros do servidor
def test_returns_503_when_model_is_not_loaded(client, payload):
    client.app.state.inference = None
    response = post_json(client, payload)
    assert (response.status_code, response.text) == (503, "")


def test_unexpected_error_returns_500_without_internal_details(client, payload, monkeypatch):
    def boom(dataframe):
        raise RuntimeError("detalhe-interno-sensivel")
    monkeypatch.setattr(client.app.state.inference, "predict", boom)
    response = post_json(client, payload)
    assert (response.status_code, response.text) == (500, "Error interno")
    assert "detalhe-interno-sensivel" not in response.text


def test_missing_class_one_in_model_returns_500(client, payload, monkeypatch):
    monkeypatch.setattr(client.app.state.inference._model.named_steps["clf"], "classes_", [0, 2])
    assert post_json(client, payload).status_code == 500


# ------------------------------------------------------------------------------------------ observabilidade
def test_inference_metrics_are_logged(client, payload):
    (response,), (extra,) = invocation_logs(client, payload)
    body = response.json()
    assert extra["event"] == "inference_metrics"
    assert extra["records_processed"] == 1
    assert extra["model_version"] == "test-1.0"
    assert extra["prediction"] == body["prediction"]
    assert extra["churn_probability"] == pytest.approx(body["churn_probability"], abs=1e-6)
    assert extra["prediction_confidence"] == pytest.approx(body["prediction_confidence"], abs=1e-6)
    assert extra["latency_ms"] >= 0 and extra["inference_latency_ms"] >= 0
    uuid.UUID(extra["request_id"])  # é um UUID válido


def test_each_request_gets_a_distinct_request_id(client, payload):
    _, extras = invocation_logs(client, payload, times=3)
    assert len({e["request_id"] for e in extras}) == 3


def test_customer_data_is_never_logged(client, payload):
    """Privacidade: o log traz métricas, nunca os campos nem os valores enviados pelo cliente."""
    _, (extra,) = invocation_logs(client, payload)
    assert not set(extra) & set(payload)
    assert not {str(v) for v in extra.values()} & {str(v) for v in payload.values() if isinstance(v, str)}


def test_model_version_defaults_to_unknown(client, payload, monkeypatch):
    monkeypatch.setattr(client.app.state.inference, "_metadata", {})
    _, (extra,) = invocation_logs(client, payload)
    assert extra["model_version"] == "unknown"


# ------------------------------------------------------------------------------------------ ciclo de vida e rotas
def test_lifespan_loads_the_model_on_startup_and_releases_it_on_shutdown(model_env):
    from fastapi.testclient import TestClient

    from entrypoint.server import app

    with TestClient(app):
        assert app.state.inference is not None
    assert app.state.inference is None


def test_initialize_fails_fast_when_the_model_is_missing(monkeypatch, tmp_path):
    from entrypoint.server import app, initialize

    monkeypatch.setenv("SM_MODEL_DIR", str(tmp_path)); monkeypatch.delenv("MODEL_FILENAME", raising=False)
    with pytest.raises(FileNotFoundError):
        initialize(app)
    assert app.state.inference is None


def test_unknown_route_returns_404(client):
    assert client.get("/nao-existe").status_code == 404


def test_invocations_only_accepts_post(client):
    assert client.get("/invocations").status_code == 405
