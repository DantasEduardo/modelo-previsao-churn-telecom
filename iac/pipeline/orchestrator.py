import argparse
import json
import logging
import os
import subprocess
from pathlib import Path

import boto3

from pipeline.ingestion.telco_customer_churn import (
    TelcoCustomerChurnIngestion,
)
from pipeline.stages.ingestion_stage import IngestionStage
from pipeline.utils.s3_uploader import S3Uploader

logger = logging.getLogger("pipeline")


def run_command(command: list[str]) -> None:
    logger.info("Executando: %s", " ".join(command))
    subprocess.run(command, check=True)


def deploy_foundation(region: str | None, outputs_file: Path) -> str:
    command = [
        "cdk", "deploy", "FoundationStack",
        "--require-approval", "never",
        "--outputs-file", str(outputs_file),
    ]
    if region:
        command += ["--context", f"region={region}"]
    run_command(command)

    outputs = json.loads(outputs_file.read_text(encoding="utf-8"))
    bucket = outputs["FoundationStack"]["DataBucketName"]
    return bucket


def deploy_catalog(bucket_name: str, region: str | None) -> None:
    command = [
        "cdk", "deploy", "CatalogStack",
        "--require-approval", "never",
        "--context", f"data_bucket_name={bucket_name}",
    ]
    if region:
        command += ["--context", f"region={region}"]
    run_command(command)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Provisiona a base AWS, carrega o dataset e cria o Glue Catalog."
    )
    parser.add_argument("--region", default=os.getenv("AWS_REGION"))
    parser.add_argument("--source", default="data/telco_customer_churn.xlsx")
    parser.add_argument("--skip-foundation", action="store_true")
    parser.add_argument("--skip-catalog", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--bucket", help="Bucket existente; dispensa deploy da Foundation.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    outputs_file = Path(".pipeline-outputs.json")
    bucket_name = args.bucket

    if not bucket_name:
        if args.skip_foundation:
            parser.error("Informe --bucket quando usar --skip-foundation.")
        bucket_name = deploy_foundation(args.region, outputs_file)

    # Confirma que a região/credenciais conseguem acessar o bucket antes da carga.
    uploader = S3Uploader(region_name=args.region)
    s3 = boto3.client("s3", region_name=args.region)
    s3.head_bucket(Bucket=bucket_name)

    ingestion = TelcoCustomerChurnIngestion(args.source)
    IngestionStage(bucket_name, uploader).run(
        ingestion,
        overwrite=args.overwrite,
    )

    if not args.skip_catalog:
        deploy_catalog(bucket_name, args.region)

    logger.info("Pipeline finalizado com sucesso.")


if __name__ == "__main__":
    main()
