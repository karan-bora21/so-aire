from google.cloud import bigquery
from google.api_core.exceptions import GoogleAPIError
import logging

class BigQueryHelper:
    def __init__(self, table):
        self.client = bigquery.Client()
        self.table = table

    def _query_one(self, mac_id: str):
        # Coerce is_active that might be BOOL/STRING/INT
        query = f"""
        WITH t AS (
          SELECT
            model_one,
            usecase_type,
            -- Normalize is_active to BOOL:
            CASE
              WHEN SAFE_CAST(is_active AS BOOL) IS NOT NULL
                   THEN SAFE_CAST(is_active AS BOOL)
              WHEN LOWER(CAST(is_active AS STRING)) IN ('true','1','yes','active')
                   THEN TRUE
              ELSE FALSE
            END AS is_active
          FROM `{self.table}`
          WHERE mac_id = @mac_id
          LIMIT 1
        )
        SELECT * FROM t
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("mac_id", "STRING", mac_id)]
        )
        results = self.client.query(query, job_config=job_config).result()
        return next(iter(results), None)

    def get_model_info(self, mac_id: str):
        try:
            # Try exact MAC
            row = self._query_one(mac_id)
            # Fallback: some rows might have WMS_ prefix
            if not row:
                alt_mac = f"WMS_{mac_id}" if not mac_id.startswith("WMS_") else mac_id[4:]
                logging.info("🔁 Retrying BigQuery lookup with alt mac_id: %s", alt_mac)
                row = self._query_one(alt_mac)

            if not row:
                logging.warning("⚠️ No result from BigQuery for mac_id (tried variants): %s", mac_id)
                return None, None, None

            return row.model_one, row.usecase_type, bool(row.is_active)

        except GoogleAPIError as e:
            logging.error("❌ BigQuery query failed: %s", e)
            return None, None, None
