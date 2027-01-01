import re
from pathlib import Path

import pandas as pd

from pipeline.ingestion.base_ingestion import BaseIngestion


COLUMN_NAMES = {
    "CustomerID": "customer_id",
    "Count": "count",
    "Country": "country",
    "State": "state",
    "City": "city",
    "Zip Code": "zip_code",
    "Lat Long": "lat_long",
    "Latitude": "latitude",
    "Longitude": "longitude",
    "Gender": "gender",
    "Senior Citizen": "senior_citizen",
    "Partner": "partner",
    "Dependents": "dependents",
    "Tenure Months": "tenure_months",
    "Phone Service": "phone_service",
    "Multiple Lines": "multiple_lines",
    "Internet Service": "internet_service",
    "Online Security": "online_security",
    "Online Backup": "online_backup",
    "Device Protection": "device_protection",
    "Tech Support": "tech_support",
    "Streaming TV": "streaming_tv",
    "Streaming Movies": "streaming_movies",
    "Contract": "contract",
    "Paperless Billing": "paperless_billing",
    "Payment Method": "payment_method",
    "Monthly Charges": "monthly_charges",
    "Total Charges": "total_charges",
    "Churn Label": "churn_label",
    "Churn Value": "churn_value",
    "Churn Score": "churn_score",
    "CLTV": "cltv",
    "Churn Reason": "churn_reason",
}


class TelcoCustomerChurnIngestion(BaseIngestion):
    def __init__(self, source_path: str = "../data/telco_customer_churn.xlsx"):
        self.source_path = Path(source_path)

    def extract(self) -> pd.DataFrame:
        if not self.source_path.is_file():
            raise FileNotFoundError(f"Arquivo não encontrado: {self.source_path}")
        return pd.read_excel(self.source_path)

    def transform(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        df = dataframe.copy()
        df.columns = [str(column).strip() for column in df.columns]
        df = df.rename(columns=COLUMN_NAMES)

        # Normaliza qualquer coluna adicional para snake_case.
        df.columns = [
            re.sub(r"[^a-z0-9]+", "_", str(column).lower()).strip("_")
            for column in df.columns
        ]

        numeric_types = {
            "count": "Int64",
            "latitude": "float64",
            "longitude": "float64",
            "tenure_months": "Int64",
            "monthly_charges": "float64",
            "total_charges": "float64",
            "churn_value": "Int64",
            "churn_score": "Int64",
            "cltv": "Int64",
        }
        for column, dtype in numeric_types.items():
            if column in df.columns:
                # Espaços em branco e strings vazias passam a nulos.
                if dtype == "float64":
                    cleaned = df[column].replace(r"^\\s*$", pd.NA, regex=True)
                    df[column] = pd.to_numeric(cleaned, errors="coerce")
                else:
                    cleaned = df[column].replace(r"^\\s*$", pd.NA, regex=True)
                    df[column] = pd.to_numeric(
                        cleaned, errors="coerce"
                    ).astype(dtype)

        # CEP é identificador: preservar zeros à esquerda e não somar.
        if "zip_code" in df.columns:
            df["zip_code"] = df["zip_code"].astype("string")

        # Padroniza texto vazio como nulo, sem alterar strings significativas.
        for column in df.select_dtypes(include=["object", "string"]).columns:
            df[column] = df[column].replace(r"^\\s*$", pd.NA, regex=True)

        return df

    def validate(self, dataframe: pd.DataFrame) -> None:
        if dataframe.empty:
            raise ValueError("O dataset está vazio.")

        required = set(COLUMN_NAMES.keys())
        missing = required.difference(dataframe.columns)
        if missing:
            raise ValueError(f"Colunas obrigatórias ausentes: {sorted(missing)}")

        if dataframe["CustomerID"].isna().any():
            raise ValueError("CustomerID contém valores nulos.")

        if dataframe["CustomerID"].duplicated().any():
            raise ValueError("CustomerID contém duplicidades.")

    def s3_key(self) -> tuple:
        return "data/telco_customer_churn/sor/telco_customer_churn_sor.parquet", "data/telco_customer_churn/sot/telco_customer_churn_sot.parquet" 
