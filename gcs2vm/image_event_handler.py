import os
import json
import tempfile
import logging
import re
from datetime import datetime

from google.cloud import pubsub_v1


class ImageEventHandler:
    def __init__(
        self,
        bucket,
        name,
        bq_helper,
        uploader,
        project_id,
        pubsub_topic,
        gcs_bucket_override=None,
        gcs_path_prefix=""
    ):
        self.bucket = bucket
        self.name = name
        self.bq_helper = bq_helper
        self.uploader = uploader
        self.gcs_bucket_override = gcs_bucket_override
        self.gcs_path_prefix = gcs_path_prefix.strip("/")

        # Pub/Sub
        self.publisher = pubsub_v1.PublisherClient()
        self.topic_path = self.publisher.topic_path(project_id, pubsub_topic)

    # -------------------------
    # Folder (MAC ID) extraction
    # -------------------------
    def extract_folder_id(self):
        parts = self.name.strip("/").split("/")

        # Handle versioned layout: WMS_V3/<MAC>/...
        if len(parts) >= 2 and parts[0].startswith("WMS_"):
            return parts[1]

        return parts[0]

    # -------------------------
    # Timestamp extraction
    # -------------------------
    def extract_timestamp_from_filename(self):
        filename = os.path.basename(self.name)
        match = re.search(r'DT(\d{8})_TM(\d{6})', filename)

        if match:
            return f"{match.group(1)}_{match.group(2)}"

        logging.warning("⚠️ Timestamp pattern not found in filename")
        return datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    # -------------------------
    # CSV Path Builder
    # -------------------------
    def _build_csv_path(self):
        image_gcs_path = self._build_gcs_path_for_json()

        # Replace .jpg/.jpeg/.png with _VL.csv
        if "." in image_gcs_path:
            base, ext = image_gcs_path.rsplit(".", 1)
            return f"{base}_VL.csv"

        # Fallback (no extension found)
        return f"{image_gcs_path}_VL.csv"


    # -------------------------
    # Build GCS path for JSON & Pub/Sub
    # -------------------------
    def _build_gcs_path_for_json(self):
        bucket_for_json = self.gcs_bucket_override or self.bucket
        name = self.name.strip("/")  # e.g. WMS_V3/<MAC>/image.jpg
        prefix = (self.gcs_path_prefix or "").strip("/")

        if prefix:
            if not (name == prefix or name.startswith(prefix + "/")):
                name = f"{prefix}/{name}"

        return f"gs://{bucket_for_json}/{name}"

    # -------------------------
    # Payload generator
    # -------------------------
    def generate_image_info(self, model_path, model_type):
        image_path = self._build_gcs_path_for_json()
        csv_path = self._build_csv_path()

        return {
            "image_path": image_path,
            "csv_path": csv_path,
            "prediction": "N/A",
            "status": "pending",
            "model_path": model_path,
            "model_type": model_type,
            "prediction_time": "N/A"
        }


    # -------------------------
    # Publish to Pub/Sub
    # -------------------------
    def publish_to_topic(self, message: dict):
        data = json.dumps(message).encode("utf-8")

        future = self.publisher.publish(
            self.topic_path,
            data=data,
            event_type="IMAGE_UPLOADED"
        )

        future.result()  # ensure publish succeeded
        logging.info("📨 Published message to Pub/Sub")

    # -------------------------
    # Main handler
    # -------------------------
    def handle(self):
        folder_id = self.extract_folder_id()
        model_path, model_type, is_active = self.bq_helper.get_model_info(folder_id)

        if is_active is False:
            logging.info("⏭️ Folder/mac_id %s is inactive. Skipping.", folder_id)
            return None

        if not model_path or not model_type:
            logging.error("❌ Missing model info for folder_id: %s", folder_id)
            raise ValueError(f"No model info for folder_id: {folder_id}")

        # Generate message payload
        image_info = self.generate_image_info(model_path, model_type)

        # ✅ Publish to Pub/Sub
        self.publish_to_topic(image_info)

        # (Optional) Keep JSON upload to GCS
        timestamp = self.extract_timestamp_from_filename()
        filename = f"{folder_id}_{timestamp}.json"

        local_path = os.path.join(tempfile.gettempdir(), filename)
        with open(local_path, "w") as f:
            json.dump([image_info], f, indent=2)

        return self.uploader.upload(local_path, filename)
