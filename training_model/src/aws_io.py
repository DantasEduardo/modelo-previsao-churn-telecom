"""Empacotamento do modelo, upload no S3 e registro no SageMaker (recurso Model).

Os clientes boto3 sao recebidos por parametro (injecao de dependencia): facilita testes e evita importar boto3 sem necessidade.
"""
from __future__ import annotations

import logging
import re
import tarfile
from pathlib import Path

log = logging.getLogger(__name__)
_MODEL_NAME_BAD = re.compile(r"[^a-zA-Z0-9-]+")
_TAG_BAD = re.compile(r"[^\w\s.:/=+\-@]")


def sanitize_model_name(name: str, max_len: int = 63) -> str:
    """Nome de Model do SageMaker: letras, numeros e hifens, ate 63 caracteres, sem hifen nas pontas."""
    s = re.sub(r"-{2,}", "-", _MODEL_NAME_BAD.sub("-", name)).strip("-")
    return s[:max_len].rstrip("-")


def sanitize_tag(value) -> str:
    return _TAG_BAD.sub("_", str(value))[:256]


def build_tarball(model_path: str | Path, metadata_path: str | Path, out_path: str | Path, extra_files: dict | None = None) -> Path:
    """model.tar.gz com `model.joblib` e `metadata.json` na raiz (formato esperado pelo SageMaker)."""
    with tarfile.open(out_path, "w:gz") as tar:
        tar.add(str(model_path), arcname="model.joblib")
        tar.add(str(metadata_path), arcname="metadata.json")
        for src, dst in (extra_files or {}).items():
            if not Path(src).exists():
                raise FileNotFoundError(f"package.extra_files: arquivo não encontrado: {src}")
            tar.add(str(src), arcname=dst)
    return Path(out_path)


def s3_key(prefix: str, *parts: str) -> str:
    return "/".join(p.strip("/") for p in (prefix, *parts) if p)


def upload_file(s3_client, local_path: str | Path, bucket: str, key: str, sse: str = "AES256", kms_key_id: str | None = None) -> str:
    extra = {"ServerSideEncryption": sse}
    if sse == "aws:kms" and kms_key_id:
        extra["SSEKMSKeyId"] = kms_key_id
    s3_client.upload_file(str(local_path), bucket, key, ExtraArgs=extra)
    return f"s3://{bucket}/{key}"


def create_sagemaker_model(sm_client, model_name: str, image_uri: str, model_data_url: str, role_arn: str,
                           environment: dict | None = None, tags: dict | None = None) -> str:
    """Cria o recurso `Model` do SageMaker apontando para a imagem de inferência e para o model.tar.gz no S3."""
    container = {"Image": image_uri, "ModelDataUrl": model_data_url}
    if environment:
        container["Environment"] = {str(k): str(v) for k, v in environment.items()}
    response = sm_client.create_model(
        ModelName=model_name, ExecutionRoleArn=role_arn, PrimaryContainer=container,
        Tags=[{"Key": sanitize_tag(k)[:128], "Value": sanitize_tag(v)} for k, v in (tags or {}).items()])
    return response["ModelArn"]


def make_clients(region: str | None = None):
    """Cria (s3, sagemaker). boto3 usa a cadeia padrão de credenciais (no GitHub Actions: OIDC)."""
    import boto3

    session = boto3.Session(region_name=region)
    return session.client("s3"), session.client("sagemaker")
