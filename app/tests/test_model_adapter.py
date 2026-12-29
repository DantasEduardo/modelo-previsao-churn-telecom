import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from adapters.model_adapter import ModelAdapter
from payloads import valid_payload

REAL_ARTIFACT = Path(__file__).resolve().parents[1] / "model.joblib"
FRAME = pd.DataFrame([valid_payload()])


# variáveis numéricas do contrato e dois valores extremos de cada uma (usados para detectar variável ignorada pelo modelo)
NUMERIC_PROBES = {"tenure_months": (0.0, 72.0), "monthly_charges": (20.0, 118.0), "total_charges": (0.0, 8000.0)}


def assert_predicts_without_sklearn_warnings(adapter):
    """Um aviso do scikit-learn na inferência indica problema no artefato (ex.: 'Skipping features without any observed values')."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        adapter.predict(FRAME)


def assert_every_numeric_feature_changes_the_prediction(adapter):
    """Se variar uma variável do contrato de 0 ao extremo não altera a probabilidade, o modelo a está ignorando."""
    ignored = []
    for field, (low, high) in NUMERIC_PROBES.items():
        p_low = adapter.predict(FRAME.assign(**{field: low}))["churn_probability"]
        p_high = adapter.predict(FRAME.assign(**{field: high}))["churn_probability"]
        if abs(p_high - p_low) < 1e-9:
            ignored.append(field)
    assert not ignored, f"O modelo ignora variáveis do contrato da API: {ignored}"


class FakeModel:
    """Modelo mínimo para controlar exatamente classes, probabilidades e a classe prevista."""

    def __init__(self, classes, probabilities, predicted):
        self.classes_ = classes
        self._probabilities = np.array([probabilities])
        self._predicted = np.array([predicted])

    def predict(self, dataframe):
        return self._predicted

    def predict_proba(self, dataframe):
        return self._probabilities


class ModelWithoutProba:
    classes_ = [0, 1]

    def predict(self, dataframe):
        return np.array([1])


def _dummy_classifier():
    return DummyClassifier(strategy="prior").fit(pd.DataFrame({"a": [0, 1, 2, 3]}), [0, 0, 1, 1])


# ------------------------------------------------------------------------------------------ predict()
def test_predict_returns_the_standard_contract():
    adapter = ModelAdapter(FakeModel([0, 1], [0.2, 0.8], predicted=1), metadata={})
    result = adapter.predict(FRAME)
    assert set(result) == {"prediction", "churn_probability", "prediction_confidence"}
    assert result["prediction"] == 1
    assert result["churn_probability"] == pytest.approx(0.8)
    assert result["prediction_confidence"] == pytest.approx(0.8)


def test_prediction_is_a_python_int_and_probability_a_python_float():
    result = ModelAdapter(FakeModel([0, 1], [0.2, 0.8], predicted=1), metadata={}).predict(FRAME)
    assert type(result["prediction"]) is int
    assert type(result["churn_probability"]) is float


def test_confidence_is_the_probability_of_the_chosen_side():
    """Com 10 % de churn, o modelo prevê 'não churn' com 90 % de confiança."""
    result = ModelAdapter(FakeModel([0, 1], [0.9, 0.1], predicted=0), metadata={}).predict(FRAME)
    assert result["prediction"] == 0
    assert result["churn_probability"] == pytest.approx(0.1)
    assert result["prediction_confidence"] == pytest.approx(0.9)


def test_churn_probability_follows_the_position_of_class_one():
    """Se o modelo ordena as classes como [1, 0], a probabilidade de churn é a 1ª coluna."""
    result = ModelAdapter(FakeModel([1, 0], [0.7, 0.3], predicted=1), metadata={}).predict(FRAME)
    assert result["churn_probability"] == pytest.approx(0.7)


def test_predict_requires_class_one():
    with pytest.raises(ValueError, match="classe 1"):
        ModelAdapter(FakeModel([0, 2], [0.5, 0.5], predicted=0), metadata={}).predict(FRAME)


def test_predict_proba_requires_model_support():
    adapter = ModelAdapter(ModelWithoutProba(), metadata={})
    with pytest.raises(NotImplementedError, match="predict_proba"):
        adapter.predict_proba(FRAME)
    with pytest.raises(NotImplementedError):
        adapter.predict(FRAME)


def test_metadata_is_exposed():
    assert ModelAdapter(FakeModel([0, 1], [0.5, 0.5], 0), metadata={"version": "9"}).metadata == {"version": "9"}


# ------------------------------------------------------------------------------------------ load()
def test_load_dict_artifact_with_model_and_meta(monkeypatch, tmp_path):
    joblib.dump({"model": _dummy_classifier(), "meta": {"version": "1.2.3"}}, tmp_path / "model.joblib")
    monkeypatch.setenv("SM_MODEL_DIR", str(tmp_path)); monkeypatch.delenv("MODEL_FILENAME", raising=False)
    adapter = ModelAdapter.load()
    assert adapter.metadata == {"version": "1.2.3"}
    assert hasattr(adapter._model, "predict")


def test_load_raw_model_artifact_has_empty_metadata(monkeypatch, tmp_path):
    """O train.py do projeto salva o Pipeline direto (sem dicionário): precisa carregar e ter metadata vazia."""
    joblib.dump(_dummy_classifier(), tmp_path / "model.joblib")
    monkeypatch.setenv("SM_MODEL_DIR", str(tmp_path)); monkeypatch.delenv("MODEL_FILENAME", raising=False)
    assert ModelAdapter.load().metadata == {}


def test_load_dict_without_meta_has_empty_metadata(monkeypatch, tmp_path):
    joblib.dump({"model": _dummy_classifier()}, tmp_path / "model.joblib")
    monkeypatch.setenv("SM_MODEL_DIR", str(tmp_path)); monkeypatch.delenv("MODEL_FILENAME", raising=False)
    assert ModelAdapter.load().metadata == {}


def test_load_honours_custom_filename(monkeypatch, tmp_path):
    joblib.dump(_dummy_classifier(), tmp_path / "outro.joblib")
    monkeypatch.setenv("SM_MODEL_DIR", str(tmp_path)); monkeypatch.setenv("MODEL_FILENAME", "outro.joblib")
    assert ModelAdapter.load() is not None


def test_load_fails_when_file_is_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("SM_MODEL_DIR", str(tmp_path)); monkeypatch.delenv("MODEL_FILENAME", raising=False)
    with pytest.raises(FileNotFoundError, match="Modelo não encontrado"):
        ModelAdapter.load()


def test_load_uses_the_sagemaker_default_directory(monkeypatch):
    monkeypatch.delenv("SM_MODEL_DIR", raising=False); monkeypatch.delenv("MODEL_FILENAME", raising=False)
    with pytest.raises(FileNotFoundError) as exc:
        ModelAdapter.load()
    assert str(Path("/opt/ml/model") / "model.joblib") in str(exc.value)


def test_load_rejects_dict_without_model_key(monkeypatch, tmp_path):
    joblib.dump({"meta": {}}, tmp_path / "model.joblib")
    monkeypatch.setenv("SM_MODEL_DIR", str(tmp_path)); monkeypatch.delenv("MODEL_FILENAME", raising=False)
    with pytest.raises(ValueError, match="'model'"):
        ModelAdapter.load()


def test_load_rejects_object_without_predict(monkeypatch, tmp_path):
    joblib.dump({"model": 42}, tmp_path / "model.joblib")
    monkeypatch.setenv("SM_MODEL_DIR", str(tmp_path)); monkeypatch.delenv("MODEL_FILENAME", raising=False)
    with pytest.raises(ValueError, match="predict"):
        ModelAdapter.load()


# ------------------------------------------------------------------------------------------ com pipeline real
def test_real_sklearn_pipeline_end_to_end(model_env):
    adapter = ModelAdapter.load()
    assert adapter.metadata == {"version": "test-1.0"}
    result = adapter.predict(FRAME)
    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["prediction"] == int(result["churn_probability"] >= 0.5)  # regressão logística: limiar 0,5
    assert result["prediction_confidence"] >= 0.5


def test_pipeline_fails_loudly_when_a_column_is_missing(model_env):
    """Coluna ausente deve estourar erro (a API converte em 500), e não prever com dado incompleto."""
    with pytest.raises(ValueError):
        ModelAdapter.load().predict(FRAME.drop(columns=["contract"]))


@pytest.mark.skipif(not REAL_ARTIFACT.is_file(), reason="app/model.joblib não encontrado; teste com o artefato real ignorado")
def test_real_artifact_scores_a_valid_customer(monkeypatch):
    monkeypatch.setenv("SM_MODEL_DIR", str(REAL_ARTIFACT.parent)); monkeypatch.delenv("MODEL_FILENAME", raising=False)
    result = ModelAdapter.load().predict(FRAME)
    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["churn_probability"] <= 1.0


# ------------------------------------------------------------------------------------------ detectores de artefato quebrado
def test_detectors_accept_a_healthy_pipeline(model_env):
    """Valida os próprios detectores: um pipeline saudável não gera falso positivo."""
    adapter = ModelAdapter.load()
    assert_predicts_without_sklearn_warnings(adapter)
    assert_every_numeric_feature_changes_the_prediction(adapter)


@pytest.mark.skipif(not REAL_ARTIFACT.is_file(), reason="app/model.joblib não encontrado; teste com o artefato real ignorado")
def test_real_artifact_predicts_without_sklearn_warnings(monkeypatch):
    """ATENÇÃO: falha com um modelo treinado com uma variável inteiramente nula (o imputer a descarta e avisa)."""
    monkeypatch.setenv("SM_MODEL_DIR", str(REAL_ARTIFACT.parent)); monkeypatch.delenv("MODEL_FILENAME", raising=False)
    assert_predicts_without_sklearn_warnings(ModelAdapter.load())


@pytest.mark.skipif(not REAL_ARTIFACT.is_file(), reason="app/model.joblib não encontrado; teste com o artefato real ignorado")
def test_real_artifact_uses_every_numeric_feature_of_the_contract(monkeypatch):
    """ATENÇÃO: falha se o modelo ignora alguma variável numérica da API (ex.: total_charges treinada toda nula)."""
    monkeypatch.setenv("SM_MODEL_DIR", str(REAL_ARTIFACT.parent)); monkeypatch.delenv("MODEL_FILENAME", raising=False)
    assert_every_numeric_feature_changes_the_prediction(ModelAdapter.load())

