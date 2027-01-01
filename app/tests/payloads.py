"""Dados de apoio dos testes.

Contém o contrato de entrada da API (campos e categorias) e um modelo sintético, para que a suíte NÃO dependa do
model.joblib real nem da versão do scikit-learn com que ele foi treinado. test_entities.py garante que este contrato
continua igual ao de entities/entitie.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FIELDS = ["tenure_months", "monthly_charges", "total_charges"]
CATEGORICAL_FIELDS = {
    "gender": ["Male", "Female"],
    "senior_citizen": ["Yes", "No"],
    "partner": ["Yes", "No"],
    "dependents": ["Yes", "No"],
    "phone_service": ["Yes", "No"],
    "multiple_lines": ["Yes", "No", "No phone service"],
    "internet_service": ["DSL", "Fiber optic", "No"],
    "online_security": ["Yes", "No", "No internet service"],
    "online_backup": ["Yes", "No", "No internet service"],
    "device_protection": ["Yes", "No", "No internet service"],
    "tech_support": ["Yes", "No", "No internet service"],
    "streaming_tv": ["Yes", "No", "No internet service"],
    "streaming_movies": ["Yes", "No", "No internet service"],
    "contract": ["Month-to-month", "One year", "Two year"],
    "paperless_billing": ["Yes", "No"],
    "payment_method": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
}
ALL_FIELDS = NUMERIC_FIELDS + list(CATEGORICAL_FIELDS)


def valid_payload() -> dict:
    """Um cliente válido (sempre uma cópia nova, para os testes poderem alterá-la)."""
    return {
        "tenure_months": 12.0, "monthly_charges": 70.35, "total_charges": 844.2,
        "gender": "Female", "senior_citizen": "No", "partner": "Yes", "dependents": "No", "phone_service": "Yes",
        "multiple_lines": "No", "internet_service": "Fiber optic", "online_security": "No", "online_backup": "Yes",
        "device_protection": "No", "tech_support": "No", "streaming_tv": "No", "streaming_movies": "No",
        "contract": "Month-to-month", "paperless_billing": "Yes", "payment_method": "Electronic check",
    }


def build_training_frame(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    data = {name: rng.uniform(0, 100, n) for name in NUMERIC_FIELDS}
    data.update({name: rng.choice(options, n) for name, options in CATEGORICAL_FIELDS.items()})
    df = pd.DataFrame(data)
    y = ((df["contract"] == "Month-to-month") ^ (rng.random(n) < 0.2)).astype(int).to_numpy()  # sinal simples + ruído
    return df, y


def build_pipeline(seed: int = 0) -> Pipeline:
    """Pipeline de verdade (pré-processamento + regressão logística) treinado em dados sintéticos."""
    X, y = build_training_frame(seed=seed)
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FIELDS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL_FIELDS)),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=500, random_state=seed))]).fit(X, y)
