import json
import logging
from datetime import datetime, timezone

from pipeline.utils.parquet_converter import ParquetConverter

import pandas as pd

logger = logging.getLogger(__name__)


class IngestionStage:
    def __init__(self, bucket_name: str, uploader):
        self.bucket_name = bucket_name
        self.uploader = uploader

    def run(self, ingestion, overwrite: bool = False) -> tuple:
        key_sor, key_sot = ingestion.s3_key()

        if not overwrite and self.uploader.object_exists(self.bucket_name, key_sor):
            logger.info("Objeto já existe; mantendo carga atual: s3://%s/%s",
                        self.bucket_name, key_sor)
            return key_sor

        if not overwrite and self.uploader.object_exists(self.bucket_name, key_sot):
            logger.info("Objeto já existe; mantendo carga atual: s3://%s/%s",
                        self.bucket_name, key_sot)
            return key_sot

        dataframe = ingestion.extract()

        dataframe["Total Charges"] = pd.to_numeric(
            dataframe["Total Charges"].str.strip(),
            errors="coerce",
        )

        dataframe_sot = ingestion.transform(dataframe)
        
        ingestion.validate(dataframe)

        parquet_buffer_sor = ParquetConverter.convert(dataframe)
        parquet_buffer_sot = ParquetConverter.convert(dataframe_sot)

        self.uploader.upload_fileobj(
            self.bucket_name, key_sor, parquet_buffer_sor
        )

        self.uploader.upload_fileobj(
            self.bucket_name, key_sot, parquet_buffer_sot
        )

        manifest = {
            "dataset": "telco_customer_churn",
            "format": "parquet",
            "records": int(len(dataframe)),
            "schema_version": "1.0",
            "source": "data/telco_customer_churn.xlsx",
            "status": "COMPLETED",
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "s3_uri_sor": f"s3://{self.bucket_name}/{key_sor}",
            "s3_uri_sot": f"s3://{self.bucket_name}/{key_sot}",
        }
        self.uploader.put_json(
            self.bucket_name,
            "metadata/telco_customer_churn.json",
            json.dumps(manifest, indent=2).encode("utf-8"),
        )
        logger.info("Carga concluída:\ns3://%s/%s (%s registros)\ns3://%s/%s (%s registros)",
                    self.bucket_name, key_sor, len(dataframe),
                    self.bucket_name, key_sot, len(dataframe_sot),
                    )
        return key_sor, key_sot
