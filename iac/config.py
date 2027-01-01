import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
TEMPLATES_DIR = PROJECT_ROOT / "infrastructure" / "templates"

DEFAULT_REGION = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
DEFAULT_ECR_REPOSITORY = "telco-customer-churn"
DEFAULT_DATABASE_NAME = "telco_customer_churn"
DEFAULT_SOR_TABLE_NAME = "tb_telco_customer_churn_sor"
DEFAULT_SOT_TABLE_NAME = "tb_telco_customer_churn_sot"
DEFAULT_S3_NAME = "rm379519-data"

FOUNDATION_STACK_NAME = "FoundationStack"
CATALOG_STACK_NAME = "CatalogStack"
