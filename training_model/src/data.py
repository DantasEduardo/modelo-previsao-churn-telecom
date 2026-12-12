"""Leitura dos dados (tabela do Glue Data Catalog) e preparacao de X e y."""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from src.config import ConfigError, DataCfg, SourceCfg

log = logging.getLogger(__name__)
_SAFE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """'Tenure Months' -> 'tenure_months' (mesma convenção que o Athena aplica aos nomes de colunas)."""
    cols = [re.sub(r"[^0-9a-zA-Z]+", "_", str(c).strip()).strip("_").lower() for c in df.columns]
    return df.set_axis(cols, axis=1)


def required_columns(cfg: DataCfg) -> list[str]:
    return list(cfg.numeric) + list(cfg.categorical) + [cfg.target_column]


def read_local(path: str | Path, normalize: bool = True) -> pd.DataFrame:
    """Leitura de arquivo local (desenvolvimento e testes): csv, parquet ou xlsx."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Arquivo de dados nao encontrado: {p}")
    suffix = p.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(p)
    elif suffix == ".parquet":
        df = pd.read_parquet(p)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(p)
    else:
        raise ConfigError(f"Formato local nao suportado: {suffix} (use csv, parquet ou xlsx).")
    return normalize_columns(df) if normalize else df


def build_athena_sql(source: SourceCfg, columns: list[str]) -> str:
    """SELECT com identificadores validados. `where` e SQL do YAML versionado (fonte confiavel, revisada em PR)."""
    for ident in [source.database, source.table, *columns]:
        if not _SAFE_IDENT.match(ident):
            raise ConfigError(f"Identificador invalido para SQL: {ident!r}")
    select = ", ".join(f'"{c}"' for c in columns)
    sql = f'SELECT {select} FROM "{source.database}"."{source.table}"'
    if source.where:
        sql += f" WHERE {source.where}"
    if source.limit:
        sql += f" LIMIT {int(source.limit)}"
    return sql


def read_glue_table(source: SourceCfg, columns: list[str], region: str | None = None) -> pd.DataFrame:
    """Le uma tabela registrada no Glue Data Catalog.

    - method=athena: consulta via Athena (respeita particoes, formatos e permissoes do catalogo).
    - method=s3_parquet: descobre o local da tabela no catalogo e le os Parquet direto do S3 (sem custo de Athena;
      nao suporta `where`).
    """
    try:
        import awswrangler as wr
    except ImportError as exc:
        raise RuntimeError("Instale o 'awswrangler' (pip install -r requirements-train.txt).") from exc
    session = None
    if region:
        import boto3

        session = boto3.Session(region_name=region)

    if source.method == "athena":
        sql = build_athena_sql(source, columns)
        log.info("Consultando Athena (workgroup=%s): %s", source.workgroup, sql)
        return wr.athena.read_sql_query(sql=sql, database=source.database, workgroup=source.workgroup,
                                        s3_output=source.output_location, ctas_approach=False, boto3_session=session)

    if source.where:
        raise ConfigError("data.source.where nao e suportado com method=s3_parquet; use method=athena.")
    path = wr.catalog.get_table_location(database=source.database, table=source.table, boto3_session=session)
    log.info("Lendo Parquet de %s", path)
    df = wr.s3.read_parquet(path=path, dataset=True, columns=columns, boto3_session=session)
    return df.head(source.limit) if source.limit else df


def prepare_xy(df: pd.DataFrame, cfg: DataCfg) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Seleciona apenas as variaveis do YAML (lista explicita: nada vaza por acidente), converte tipos e valida."""
    cols = required_columns(cfg)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ConfigError(f"Colunas ausentes nos dados: {missing}. Disponiveis: {sorted(map(str, df.columns))[:40]}")
    work = df[cols].copy()
    for c in cfg.numeric:  # texto vazio ou invalido vira NaN (ex.: Total Charges em branco)
        work[c] = pd.to_numeric(work[c], errors="coerce").astype("float64")
    for c in cfg.categorical:
        work[c] = work[c].astype("string").str.strip().fillna("__missing__").astype("object")

    tgt = work[cfg.target_column]
    n_before = len(work)
    work = work[tgt.notna()]
    tgt = work[cfg.target_column]
    if pd.api.types.is_numeric_dtype(tgt) or pd.api.types.is_bool_dtype(tgt):
        y = tgt.isin([v for v in cfg.positive_values if isinstance(v, (int, float, bool))]).astype(int)
    else:
        positives = {str(v).strip().lower() for v in cfg.positive_values}
        y = tgt.astype("string").str.strip().str.lower().isin(positives).astype(int)

    if len(work) < cfg.min_rows:
        raise ConfigError(f"Poucas linhas ({len(work)} < data.guards.min_rows={cfg.min_rows}).")
    if y.nunique() < 2:
        raise ConfigError("O alvo precisa ter as duas classes nos dados lidos.")

    X = work[cfg.numeric + cfg.categorical].reset_index(drop=True)
    y = y.reset_index(drop=True)
    info = {
        "rows": int(len(X)),
        "positive_rate": float(y.mean()),
        "rows_dropped_missing_target": int(n_before - len(work)),
        "null_rate_numeric": {c: float(X[c].isna().mean()) for c in cfg.numeric if X[c].isna().any()},
        "columns": list(X.columns),
    }
    return X, y, info
