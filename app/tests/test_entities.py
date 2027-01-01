from pathlib import Path
from typing import Literal, get_args, get_origin

import pytest
from pydantic import ValidationError

from entities.entitie import InferenceRequest
from payloads import ALL_FIELDS, CATEGORICAL_FIELDS, NUMERIC_FIELDS, valid_payload

REAL_ARTIFACT = Path(__file__).resolve().parents[1] / "model.joblib"


# ------------------------------------------------------------------------------------------ contrato
def test_contract_fields_match_the_expected_schema():
    assert set(InferenceRequest.model_fields) == set(ALL_FIELDS)


@pytest.mark.parametrize("field", list(CATEGORICAL_FIELDS))
def test_contract_categories_match_the_expected_schema(field):
    annotation = InferenceRequest.model_fields[field].annotation
    assert get_origin(annotation) is Literal
    assert set(get_args(annotation)) == set(CATEGORICAL_FIELDS[field])


# ------------------------------------------------------------------------------------------ válidos
def test_valid_payload_is_accepted():
    request = InferenceRequest(**valid_payload())
    assert request.contract == "Month-to-month"
    assert request.tenure_months == 12.0


@pytest.mark.parametrize("field, value", [(f, v) for f, options in CATEGORICAL_FIELDS.items() for v in options],
                         ids=lambda x: str(x))
def test_every_documented_category_is_accepted(field, value):
    assert getattr(InferenceRequest(**{**valid_payload(), field: value}), field) == value


def test_zero_is_a_valid_numeric_value():
    request = InferenceRequest(**{**valid_payload(), "tenure_months": 0, "monthly_charges": 0, "total_charges": 0})
    assert (request.tenure_months, request.monthly_charges, request.total_charges) == (0.0, 0.0, 0.0)


def test_integers_are_coerced_to_float():
    request = InferenceRequest(**{**valid_payload(), "tenure_months": 12})
    assert isinstance(request.tenure_months, float)


# ------------------------------------------------------------------------------------------ inválidos
@pytest.mark.parametrize("field", ALL_FIELDS)
def test_missing_field_is_rejected(field):
    payload = valid_payload(); del payload[field]
    with pytest.raises(ValidationError):
        InferenceRequest(**payload)


@pytest.mark.parametrize("field", list(CATEGORICAL_FIELDS))
def test_unknown_category_is_rejected(field):
    with pytest.raises(ValidationError):
        InferenceRequest(**{**valid_payload(), field: "valor-inexistente"})


@pytest.mark.parametrize("field", NUMERIC_FIELDS)
def test_negative_number_is_rejected(field):
    with pytest.raises(ValidationError):
        InferenceRequest(**{**valid_payload(), field: -0.01})


@pytest.mark.parametrize("field", NUMERIC_FIELDS)
@pytest.mark.parametrize("bad", ["abc", None, [1]], ids=["texto", "nulo", "lista"])
def test_non_numeric_value_is_rejected(field, bad):
    with pytest.raises(ValidationError):
        InferenceRequest(**{**valid_payload(), field: bad})


@pytest.mark.parametrize("extra", ["churn_score", "cltv", "churn_reason", "qualquer_coisa"])
def test_extra_fields_are_forbidden(extra):
    """Barreira contra vazamento: colunas fora do contrato (ex.: churn_score) nunca chegam ao modelo."""
    with pytest.raises(ValidationError):
        InferenceRequest(**{**valid_payload(), extra: 1})


# ------------------------------------------------------------------------------------------ DataFrame
def test_to_dataframe_has_one_row_and_all_columns():
    df = InferenceRequest(**valid_payload()).to_dataframe()
    assert df.shape == (1, len(ALL_FIELDS))
    assert set(df.columns) == set(ALL_FIELDS)
    assert all(str(df[c].dtype) == "float64" for c in NUMERIC_FIELDS)
    assert df.loc[0, "payment_method"] == "Electronic check"


@pytest.mark.skipif(not REAL_ARTIFACT.is_file(), reason="app/model.joblib não encontrado; teste de contrato com o artefato real ignorado")
def test_real_artifact_accepts_the_api_dataframe(monkeypatch):
    """Contrato API x modelo: o DataFrame gerado pela entidade é aceito pelo artefato real."""
    from adapters.model_adapter import ModelAdapter

    monkeypatch.setenv("SM_MODEL_DIR", str(REAL_ARTIFACT.parent))
    monkeypatch.delenv("MODEL_FILENAME", raising=False)
    result = ModelAdapter.load().predict(InferenceRequest(**valid_payload()).to_dataframe())
    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["churn_probability"] <= 1.0
