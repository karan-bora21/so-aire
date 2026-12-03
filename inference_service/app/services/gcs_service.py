import logging
from pathlib import Path

from google.cloud import storage
from google.oauth2.service_account import Credentials

from app.utils.gcs_path import parse_gcs_uri

logger = logging.getLogger(__name__)


class GCSService:
    def __init__(self, project_id: str, credentials: Credentials):
        self.client = storage.Client(project=project_id, credentials=credentials)

    def blob_exists(self, bucket_name: str, blob_path: str) -> bool:
        blob = self.client.bucket(bucket_name).blob(blob_path)
        return blob.exists()

    def download_text(self, bucket_name: str, blob_path: str) -> str:
        print(f"Checking existence of gs://{bucket_name}/{blob_path}")

        blob = self.client.bucket(bucket_name).blob(blob_path)

        if not blob.exists():
            raise FileNotFoundError(
                f"GCS object not found: gs://{bucket_name}/{blob_path}"
            )

        logger.info("Downloading text file from gs://%s/%s", bucket_name, blob_path)
        return blob.download_as_text()

    def download_file(self, bucket_name: str, blob_path: str, local_path: Path) -> Path:
        blob = self.client.bucket(bucket_name).blob(blob_path)

        if not blob.exists():
            raise FileNotFoundError(
                f"GCS object not found: gs://{bucket_name}/{blob_path}"
            )

        local_path.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(local_path))

        logger.info(
            "Downloaded file from gs://%s/%s to %s",
            bucket_name,
            blob_path,
            local_path,
        )
        return local_path

    def download_file_from_uri(self, gcs_uri: str, local_path: Path) -> Path:
        bucket_name, blob_path = parse_gcs_uri(gcs_uri)
        return self.download_file(bucket_name, blob_path, local_path)
