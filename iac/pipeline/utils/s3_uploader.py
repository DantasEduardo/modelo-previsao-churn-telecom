import boto3
from botocore.exceptions import ClientError


class S3Uploader:
    def __init__(self, region_name: str | None = None):
        self.client = boto3.client("s3", region_name=region_name)

    def object_exists(self, bucket: str, key: str) -> bool:
        try:
            self.client.head_object(Bucket=bucket, Key=key)
            return True
        except ClientError as exc:
            status = exc.response.get("ResponseMetadata", {}).get(
                "HTTPStatusCode"
            )
            code = exc.response.get("Error", {}).get("Code")
            if status == 404 or code in {"404", "NoSuchKey", "NotFound"}:
                return False
            # 403 não significa que o objeto não existe: é erro de permissão.
            raise

    def upload_fileobj(self, bucket: str, key: str, file_obj) -> None:
        self.client.upload_fileobj(
            file_obj,
            bucket,
            key,
            ExtraArgs={"ContentType": "application/vnd.apache.parquet"},
        )

    def put_json(self, bucket: str, key: str, body: bytes) -> None:
        self.client.put_object(
            Bucket=bucket,
            Key=key,
            Body=body,
            ContentType="application/json",
        )
