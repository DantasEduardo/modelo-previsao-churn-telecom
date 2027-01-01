"""Leitura e validacao do YAML de treino.

O YAML e a anica interface para escolher modelo, parametros, dados e destino na AWS.
Chaves desconhecidas sao rejeitadas para que erros de digitacao nao passem em silencio.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
NUMERIC_TRANSFORMS = {"passthrough", "standard", "quantile", "spline"}
IMPUTE_STRATEGIES = {"none", "constant", "median", "mean"}
GATE_KEYS = {"min_roc_auc", "min_average_precision", "min_precision_at_recall", "max_ece", "max_brier"}
TOP_KEYS = {"run", "data", "model", "evaluation", "aws", "package"}
_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(ValueError):
    """Configuracao invalida ou inconsistente."""


@dataclass(frozen=True)
class RunCfg:
    name: str
    seed: int = 42
    output_dir: str = "artifacts"


@dataclass(frozen=True)
class SourceCfg:
    database: str
    table: str
    method: str = "athena"  # athena | s3_parquet
    workgroup: str = "primary"
    output_location: str | None = None
    where: str | None = None
    limit: int | None = None


@dataclass(frozen=True)
class DataCfg:
    source: SourceCfg | None
    target_column: str
    positive_values: list
    numeric: list[str]
    categorical: list[str]
    test_size: float = 0.2
    min_rows: int = 1000
    forbidden_patterns: list[str] = field(default_factory=lambda: ["churn", "cltv"])
    normalize_local_columns: bool = True


@dataclass(frozen=True)
class ModelCfg:
    version: str
    type: str
    params: dict = field(default_factory=dict)
    class_path: str | None = None
    numeric_transform: str = "standard"
    impute: dict = field(default_factory=lambda: {"strategy": "constant", "fill_value": 0, "add_indicator": False})
    spline: dict = field(default_factory=lambda: {"n_knots": 6, "degree": 3})
    quantile: dict = field(default_factory=lambda: {"n_quantiles": 200})


@dataclass(frozen=True)
class EvalCfg:
    cv_enabled: bool = True
    cv_splits: int = 5
    cv_repeats: int = 1
    recall_floor: float = 0.80
    gates: dict = field(default_factory=dict)
    refit_on_all_data: bool = False


@dataclass(frozen=True)
class AwsCfg:
    enabled: bool = True
    region: str | None = None
    s3_bucket: str | None = None
    s3_prefix: str = "models"
    sse: str = "AES256"  # AES256 | aws:kms
    kms_key_id: str | None = None
    register: bool = True
    role_arn: str | None = None
    image_uri: str | None = None
    environment: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)


@dataclass(frozen=True)
class TrainConfig:
    run: RunCfg
    data: DataCfg
    model: ModelCfg
    evaluation: EvalCfg
    aws: AwsCfg
    extra_files: dict
    raw: dict


# ----------------------------------------------------------------------------- helpers
def _dict(value: Any, where: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"'{where}' deve ser um mapeamento (chave: valor).")
    return value


def _check_keys(where: str, d: dict, allowed: set[str]) -> None:
    extra = sorted(set(d) - allowed)
    if extra:
        raise ConfigError(f"Chaves desconhecidas em '{where}': {extra}. Permitidas: {sorted(allowed)}")


def _ident(value: Any, where: str) -> str:
    if not isinstance(value, str) or not IDENT.match(value):
        raise ConfigError(f"'{where}' deve ser um identificador (letras, numeros e _): {value!r}")
    return value


def _str_list(value: Any, where: str, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list) or (not value and not allow_empty):
        raise ConfigError(f"'{where}' deve ser uma lista nao vazia.")
    return [_ident(v, f"{where}[]") for v in value]


# ----------------------------------------------------------------------------- parsing
def apply_overrides(raw: dict, overrides: list[str] | None) -> dict:
    """Aplica sobrescritas no formato ``caminho.da.chave=valor`` (valor lido como YAML)."""
    out = yaml.safe_load(yaml.safe_dump(raw)) or {}
    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"Sobrescrita invalida (use chave=valor): {item!r}")
        path, value = item.split("=", 1)
        keys = path.strip().split(".")
        node = out
        for k in keys[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise ConfigError(f"Nao e possivel sobrescrever '{path}': '{k}' nao e um mapeamento.")
        node[keys[-1]] = yaml.safe_load(value)
    return out


def parse_config(raw: dict) -> TrainConfig:
    if not isinstance(raw, dict):
        raise ConfigError("O YAML deve conter um mapeamento na raiz.")
    _check_keys("raiz", raw, TOP_KEYS)

    # ---- run
    r = _dict(raw.get("run"), "run")
    _check_keys("run", r, {"name", "seed", "output_dir"})
    name = str(r.get("name", "")).lower()
    if not NAME.match(name):
        raise ConfigError("run.name e obrigatorio: minusculas, numeros e hifens (ate 41 caracteres).")
    run = RunCfg(name=name, seed=int(r.get("seed", 42)), output_dir=str(r.get("output_dir", "artifacts")))

    # ---- data
    d = _dict(raw.get("data"), "data")
    _check_keys("data", d, {"source", "target", "features", "split", "guards"})
    src_raw = d.get("source")
    source = None
    if src_raw:
        s = _dict(src_raw, "data.source")
        _check_keys("data.source", s, {"type", "database", "table", "method", "athena", "where", "limit"})
        if s.get("type", "glue") != "glue":
            raise ConfigError("data.source.type suportado: 'glue'.")
        method = s.get("method", "athena")
        if method not in {"athena", "s3_parquet"}:
            raise ConfigError("data.source.method deve ser 'athena' ou 's3_parquet'.")
        ath = _dict(s.get("athena"), "data.source.athena")
        _check_keys("data.source.athena", ath, {"workgroup", "output_location"})
        out_loc = ath.get("output_location")
        if method == "athena" and not (isinstance(out_loc, str) and (out_loc.startswith("s3://") or "${" in out_loc)):
            raise ConfigError("Com method=athena, informe data.source.athena.output_location (s3://...).")
        limit = s.get("limit")
        if limit is not None and (not isinstance(limit, int) or limit <= 0):
            raise ConfigError("data.source.limit deve ser um inteiro positivo.")
        source = SourceCfg(database=_ident(s.get("database"), "data.source.database"), table=_ident(s.get("table"), "data.source.table"),
                           method=method, workgroup=str(ath.get("workgroup", "primary")), output_location=out_loc,
                           where=s.get("where"), limit=limit)
    t = _dict(d.get("target"), "data.target")
    _check_keys("data.target", t, {"column", "positive_values"})
    pos = t.get("positive_values", [1])
    if not isinstance(pos, list) or not pos:
        raise ConfigError("data.target.positive_values deve ser uma lista nao vazia.")
    f = _dict(d.get("features"), "data.features")
    _check_keys("data.features", f, {"numeric", "categorical"})
    numeric = _str_list(f.get("numeric", []), "data.features.numeric", allow_empty=True)
    categorical = _str_list(f.get("categorical", []), "data.features.categorical", allow_empty=True)
    if not numeric and not categorical:
        raise ConfigError("Informe ao menos uma variavel em data.features.")
    all_feats = numeric + categorical
    if len(set(all_feats)) != len(all_feats):
        raise ConfigError("Ha variaveis repetidas (ou presentes em numeric e categorical) em data.features.")
    sp = _dict(d.get("split"), "data.split")
    _check_keys("data.split", sp, {"test_size"})
    test_size = float(sp.get("test_size", 0.2))
    if not 0 < test_size < 1:
        raise ConfigError("data.split.test_size deve estar entre 0 e 1.")
    g = _dict(d.get("guards"), "data.guards")
    _check_keys("data.guards", g, {"min_rows", "forbidden_feature_patterns"})
    patterns = [str(p).lower() for p in g.get("forbidden_feature_patterns", ["churn", "cltv"])]
    target_col = _ident(t.get("column"), "data.target.column")
    for feat in all_feats:
        hit = [p for p in patterns if p and p in feat.lower()]
        if hit:
            raise ConfigError(f"Variavel '{feat}' bloqueada por suspeita de vazamento (contem {hit}). "
                              "Remova-a ou ajuste data.guards.forbidden_feature_patterns conscientemente.")
    if target_col in all_feats:
        raise ConfigError("A coluna alvo nao pode ser usada como variavel.")
    data = DataCfg(source=source, target_column=target_col, positive_values=pos, numeric=numeric, categorical=categorical,
                   test_size=test_size, min_rows=int(g.get("min_rows", 1000)), forbidden_patterns=patterns)

    # ---- model
    m = _dict(raw.get("model"), "model")
    _check_keys("model", m, {"version", "type", "params", "class_path", "preprocessing"})
    mtype = str(m.get("type", "")).strip()
    mversion = str(m.get("version", "None")).strip()
    if not mtype:
        raise ConfigError("model.type e obrigatorio.")
    if mtype == "custom" and not m.get("class_path"):
        raise ConfigError("model.type=custom exige model.class_path (ex.: 'pacote.modulo:Classe').")
    pre = _dict(_dict(m.get("preprocessing"), "model.preprocessing").get("numeric"), "model.preprocessing.numeric")
    _check_keys("model.preprocessing.numeric", pre, {"transform", "impute", "spline", "quantile"})
    transform = pre.get("transform", "standard")
    if transform not in NUMERIC_TRANSFORMS:
        raise ConfigError(f"model.preprocessing.numeric.transform deve ser um de {sorted(NUMERIC_TRANSFORMS)}.")
    base = ModelCfg(type=mtype, version=mversion)
    impute = {**base.impute, **_dict(pre.get("impute"), "impute")}
    if impute["strategy"] not in IMPUTE_STRATEGIES:
        raise ConfigError(f"impute.strategy deve ser um de {sorted(IMPUTE_STRATEGIES)}.")
    model = ModelCfg(versrion= mversion, type=mtype, params=_dict(m.get("params"), "model.params"), class_path=m.get("class_path"),
                     numeric_transform=transform, impute=impute,
                     spline={**base.spline, **_dict(pre.get("spline"), "spline")},
                     quantile={**base.quantile, **_dict(pre.get("quantile"), "quantile")})

    # ---- evaluation
    e = _dict(raw.get("evaluation"), "evaluation")
    _check_keys("evaluation", e, {"cv", "recall_floor", "gates", "refit_on_all_data"})
    cv = _dict(e.get("cv"), "evaluation.cv")
    _check_keys("evaluation.cv", cv, {"enabled", "n_splits", "n_repeats"})
    gates = _dict(e.get("gates"), "evaluation.gates")
    _check_keys("evaluation.gates", gates, GATE_KEYS)
    floor = float(e.get("recall_floor", 0.80))
    if not 0 < floor < 1:
        raise ConfigError("evaluation.recall_floor deve estar entre 0 e 1.")
    if int(cv.get("n_splits", 5)) < 2:
        raise ConfigError("evaluation.cv.n_splits deve ser >= 2.")
    evaluation = EvalCfg(cv_enabled=bool(cv.get("enabled", True)), cv_splits=int(cv.get("n_splits", 5)),
                         cv_repeats=int(cv.get("n_repeats", 1)), recall_floor=floor,
                         gates={k: float(v) for k, v in gates.items()}, refit_on_all_data=bool(e.get("refit_on_all_data", False)))

    # ---- aws
    a = _dict(raw.get("aws"), "aws")
    _check_keys("aws", a, {"enabled", "region", "s3", "sagemaker"})
    s3 = _dict(a.get("s3"), "aws.s3")
    _check_keys("aws.s3", s3, {"bucket", "prefix", "sse", "kms_key_id"})
    sm = _dict(a.get("sagemaker"), "aws.sagemaker")
    _check_keys("aws.sagemaker", sm, {"register", "role_arn", "image_uri", "environment", "tags"})
    sse = s3.get("sse", "AES256")
    if sse not in {"AES256", "aws:kms"}:
        raise ConfigError("aws.s3.sse deve ser 'AES256' ou 'aws:kms'.")
    aws = AwsCfg(enabled=bool(a.get("enabled", True)), region=a.get("region"), s3_bucket=s3.get("bucket"),
                 s3_prefix=str(s3.get("prefix", "models")).strip("/"), sse=sse, kms_key_id=s3.get("kms_key_id"),
                 register=bool(sm.get("register", True)), role_arn=sm.get("role_arn"), image_uri=sm.get("image_uri"),
                 environment={str(k): str(v) for k, v in _dict(sm.get("environment"), "environment").items()},
                 tags={str(k): str(v) for k, v in _dict(sm.get("tags"), "tags").items()})
    if aws.enabled:
        if not aws.s3_bucket:
            raise ConfigError("aws.s3.bucket e obrigatorio quando aws.enabled=true.")
        if aws.register and not (aws.role_arn and aws.image_uri):
            raise ConfigError("Para registrar no SageMaker informe aws.sagemaker.role_arn e image_uri "
                              "(ou defina aws.sagemaker.register=false).")
        if aws.sse == "aws:kms" and not aws.kms_key_id:
            raise ConfigError("aws.s3.sse=aws:kms exige aws.s3.kms_key_id.")

    # ---- package
    pk = _dict(raw.get("package"), "package")
    _check_keys("package", pk, {"extra_files"})
    extra = {str(k): str(v) for k, v in _dict(pk.get("extra_files"), "package.extra_files").items()}
    for dst in extra.values():
        if dst.startswith("/") or ".." in Path(dst).parts:
            raise ConfigError(f"Caminho dentro do tar inválido em package.extra_files: {dst!r}")

    return TrainConfig(run=run, data=data, model=model, evaluation=evaluation, aws=aws, extra_files=extra, raw=raw)


def expand_env(obj: Any) -> Any:
    """Troca ``${VARIAVEL}`` pelo valor do ambiente (variaveis do GitHub Actions). Nao definidas ficam como estao
    e sao rejeitadas por ``unresolved_placeholders`` antes de qualquer acesso a AWS."""
    if isinstance(obj, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1), m.group(0)), obj)
    if isinstance(obj, dict):
        return {k: expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_env(v) for v in obj]
    return obj


def unresolved_placeholders(raw: Any) -> list[str]:
    """Lista os ``${VAR}`` que continuam sem valor."""
    found: list[str] = []
    if isinstance(raw, str):
        found += _ENV.findall(raw)
    elif isinstance(raw, dict):
        for v in raw.values():
            found += unresolved_placeholders(v)
    elif isinstance(raw, list):
        for v in raw:
            found += unresolved_placeholders(v)
    return sorted(set(found))


def load_config(path: str | Path, overrides: list[str] | None = None) -> TrainConfig:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Arquivo de configuracao nao encontrado: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML invalido em {path}: {exc}") from exc
    return parse_config(expand_env(apply_overrides(raw or {}, overrides)))
