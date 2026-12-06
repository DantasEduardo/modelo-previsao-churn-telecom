import sys
import logging
import argparse

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from pipeline.stages.ingestion_stage import IngestionStage
from pipeline.utils.s3_uploader import S3Uploader
from pipeline.ingestion.telco_customer_churn import TelcoCustomerChurnIngestion
from config import (
    DEFAULT_S3_NAME,
    CATALOG_STACK_NAME,
    DEFAULT_DATABASE_NAME,
    DEFAULT_ECR_REPOSITORY,
    DEFAULT_REGION,
    DEFAULT_SOR_TABLE_NAME,
    DEFAULT_SOT_TABLE_NAME,
    FOUNDATION_STACK_NAME,
    TEMPLATES_DIR,
)
from infrastructure.cloudformation_deployer import CloudFormationDeployer

logger = logging.getLogger("iac")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Provisiona a Infraestrutura AWS com Boto3 e CloudFormation."
    )
    parser.add_argument(
        "--region",
        default=DEFAULT_REGION,
        help="AWS region (default: AWS_REGION/AWS_DEFAULT_REGION ou us-east-1).",
    )
    parser.add_argument(
        "--bucket-name",
        default=DEFAULT_S3_NAME,
        help=f"Nome do bucket S3. (default: {DEFAULT_S3_NAME})",
    )
    parser.add_argument(
        "--ecr-repository-name",
        default=DEFAULT_ECR_REPOSITORY,
        help=f"Nome do repositorio ECR (default: {DEFAULT_ECR_REPOSITORY}).",
    )
    parser.add_argument(
        "--database-name",
        default=DEFAULT_DATABASE_NAME,
        help=f"Nome do database do Glue Catalog (default: {DEFAULT_DATABASE_NAME}).",
    )
    parser.add_argument(
        "--sor-table-name",
        default=DEFAULT_SOR_TABLE_NAME,
        help=f"Nome da tabela SOR (default: {DEFAULT_SOR_TABLE_NAME}).",
    )
    parser.add_argument(
        "--sot-table-name",
        default=DEFAULT_SOT_TABLE_NAME,
        help=f"Nome da tabela SOT (default: {DEFAULT_SOT_TABLE_NAME}).",
    )
    parser.add_argument(
        "--foundation-stack-name",
        default=FOUNDATION_STACK_NAME,
    )
    parser.add_argument(
        "--catalog-stack-name",
        default=CATALOG_STACK_NAME,
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    parser.add_argument(
        "--overwrite", 
        action="store_true"
    )
    parser.add_argument(
        "--skip-catalog",
        action="store_true",
        help="Pula o deploy do Glue database e as tabelas SOR/SOT.",
    )
    parser.add_argument(
        "--skip-foundation",
        action="store_true",
        help="Pula o deploy do repoditorio ECR e Buckets S3.",
    )

    args = parser.parse_args()

    return args


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    try:
        session = boto3.Session(region_name=args.region)
        deployer = CloudFormationDeployer(session=session)

        if not args.skip_foundation:
            foundation_outputs = deployer.deploy_file(
                stack_name=args.foundation_stack_name,
                template_path=TEMPLATES_DIR / "foundation.yaml",
                parameters={
                    "BucketName": args.bucket_name,
                    "RepositoryName": args.ecr_repository_name,
                },
                tags={"Project": "telco-customer-churn", "ManagedBy": "Boto3"},
            )

            bucket_name = foundation_outputs.get("DataBucketName", args.bucket_name)
            repository_uri = foundation_outputs.get("ECRRepositoryUri")
            logger.info("Foundation ready. S3 bucket: %s", bucket_name)
            if repository_uri:
                logger.info("ECR repository: %s", repository_uri)

        # Confirma que a região/credenciais conseguem acessar o bucket antes da carga.
        uploader = S3Uploader(region_name=args.region)
        ingestion = TelcoCustomerChurnIngestion()
        IngestionStage(args.bucket_name, uploader).run(
            ingestion,
            overwrite=args.overwrite,
        )

        if not args.skip_catalog:
            catalog_outputs = deployer.deploy_file(
                stack_name=args.catalog_stack_name,
                template_path=TEMPLATES_DIR / "catalog.yaml",
                parameters={
                    "DataBucketName": args.bucket_name,
                    "DatabaseName": args.database_name,
                    "SorTableName": args.sor_table_name,
                    "SotTableName": args.sot_table_name,
                },
                tags={"Project": "telco-customer-churn", "ManagedBy": "Boto3"},
            )
            logger.info(
                "Glue Catalog ready. Database: %s; SOR: %s; SOT: %s",
                catalog_outputs.get("GlueDatabaseName", args.database_name),
                catalog_outputs.get("SorTableName", args.sor_table_name),
                catalog_outputs.get("SotTableName", args.sot_table_name),
            )

        return 0

    except (BotoCoreError, ClientError, RuntimeError, FileNotFoundError, ValueError):
        logger.exception("Infrastructure deployment failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
