import logging
from typing import Any, Dict

from google.cloud import bigquery
from google.oauth2.service_account import Credentials

logger = logging.getLogger(__name__)


class BigQueryService:
    def __init__(
        self,
        project_id: str,
        credentials: Credentials,
        table_id: str,
        device_table_id: str | None = None,
    ):
        self.client = bigquery.Client(project=project_id, credentials=credentials)
        self.table_id = table_id
        self.device_table_id = device_table_id

    def insert_row(self, row: Dict[str, Any]) -> None:
        errors = self.client.insert_rows_json(self.table_id, [row])
        if errors:
            raise RuntimeError(f"BigQuery insert failed for {self.table_id}: {errors}")

        logger.info("Inserted inference result into BigQuery table %s", self.table_id)

    def get_machine_id_by_mac_id(self, mac_id: str) -> str | None:
        if not self.device_table_id:
            logger.info(
                "Device table lookup skipped because device_table_id is not configured"
            )
            return None

        query = f"""
            SELECT machine_id
            FROM `{self.device_table_id}`
            WHERE mac_id = @mac_id
            LIMIT 1
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("mac_id", "STRING", mac_id),
            ]
        )
        rows = list(self.client.query(query, job_config=job_config).result())
        if not rows:
            logger.info(
                "No machine_id found in device table '%s' for mac_id '%s'",
                self.device_table_id,
                mac_id,
            )
            return None

        machine_id = rows[0].machine_id
        logger.info(
            "Resolved machine_id '%s' for mac_id '%s' from device table '%s'",
            machine_id,
            mac_id,
            self.device_table_id,
        )
        return machine_id
