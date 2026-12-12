"""Fabrica de modelos e do pre-processamento, controlados pelo YAML.

Para adicionar um modelo SEM mexer no YAML existente:
  1) registre-o com o decorador `@register_model("nome")` abaixo, ou
  2) use `model.type: custom` e `model.class_path: pacote.modulo:Classe` (qualquer classificador scikit-learn compatível).
"""
from __future__ import annotations

import importlib
import inspect
from typing import Callable

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler

from .config import ConfigError, DataCfg, ModelCfg

_REGISTRY: dict[str, Callable[[dict, int], BaseEstimator]] = {}


def register_model(name: str):
    """Decorador: registra uma funcao `(params, seed) -> estimador` sob o nome usado em `model.type`."""
    def deco(fn: Callable[[dict, int], BaseEstimator]):
        _REGISTRY[name] = fn
        return fn
    return deco


def available_models() -> list[str]:
    return sorted(_REGISTRY) + ["custom"]


@register_model("logistic_regression")
def _logistic_regression(params: dict, seed: int) -> BaseEstimator:
    return LogisticRegression(**{"max_iter": 5000, "random_state": seed, **params})


@register_model("random_forest")
def _random_forest(params: dict, seed: int) -> BaseEstimator:
    return RandomForestClassifier(**{"random_state": seed, "n_jobs": -1, **params})


@register_model("mlp")
def _mlp(params: dict, seed: int) -> BaseEstimator:
    params = dict(params)
    if isinstance(params.get("hidden_layer_sizes"), list):  # YAML nao tem tupla
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    return MLPClassifier(**{"random_state": seed, **params})


@register_model("hist_gradient_boosting")
def _hist_gradient_boosting(params: dict, seed: int) -> BaseEstimator:
    return HistGradientBoostingClassifier(**{"random_state": seed, **params})


def _import_class(class_path: str):
    module, sep, name = class_path.partition(":")
    if not sep:
        module, _, name = class_path.rpartition(".")
    if not module or not name:
        raise ConfigError(f"model.class_path invalido: {class_path!r} (use 'pacote.modulo:Classe').")
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise ConfigError(f"Nao foi possivel importar {class_path!r}: {exc}") from exc


def build_estimator(model_cfg: ModelCfg, seed: int) -> BaseEstimator:
    try:
        if model_cfg.type == "custom":
            cls = _import_class(model_cfg.class_path)
            params = dict(model_cfg.params)
            if "random_state" in inspect.signature(cls).parameters:
                params.setdefault("random_state", seed)
            return cls(**params)
        if model_cfg.type not in _REGISTRY:
            raise ConfigError(f"model.type desconhecido: {model_cfg.type!r}. Disponiveis: {available_models()}")
        return _REGISTRY[model_cfg.type](dict(model_cfg.params), seed)
    except TypeError as exc:
        raise ConfigError(f"Parâmetros inválidos para '{model_cfg.type}': {exc}") from exc


def build_preprocessor(model_cfg: ModelCfg, data_cfg: DataCfg, seed: int) -> ColumnTransformer:
    steps = []
    imp = model_cfg.impute
    if imp["strategy"] != "none":
        kw = {"strategy": imp["strategy"], "add_indicator": bool(imp.get("add_indicator", False))}
        if imp["strategy"] == "constant":
            kw["fill_value"] = imp.get("fill_value", 0)
        steps.append(("impute", SimpleImputer(**kw)))
    t = model_cfg.numeric_transform
    if t == "standard":
        steps.append(("scale", StandardScaler()))
    elif t == "quantile":
        steps.append(("quantile", QuantileTransformer(n_quantiles=int(model_cfg.quantile.get("n_quantiles", 200)),
                                                      output_distribution="normal", random_state=seed)))
    elif t == "spline":
        steps += [("spline", SplineTransformer(n_knots=int(model_cfg.spline.get("n_knots", 6)),
                                               degree=int(model_cfg.spline.get("degree", 3)), include_bias=False)),
                  ("scale", StandardScaler())]
    transformers = []
    if data_cfg.numeric:
        transformers.append(("num", Pipeline(steps) if steps else "passthrough", list(data_cfg.numeric)))
    if data_cfg.categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(data_cfg.categorical)))
    return ColumnTransformer(transformers, remainder="drop")


def build_pipeline(model_cfg: ModelCfg, data_cfg: DataCfg, seed: int) -> Pipeline:
    """Pipeline completo (pre-processamento + modelo):e ele que vai para o S3 e para o SageMaker."""
    return Pipeline([("pre", build_preprocessor(model_cfg, data_cfg, seed)), ("clf", build_estimator(model_cfg, seed))])
