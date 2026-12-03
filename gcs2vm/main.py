# import logging
# import functions_framework
# from config import (
#     VM_USER, VM_IP, VM_KEY_PATH, JSON_VM_FOLDER, BQ_TABLE,
#     GCS_BUCKET_OVERRIDE, GCS_PATH_PREFIX  # ✅ new
# )
# from bigquery_helper import BigQueryHelper
# from vm_uploader import VMUploader
# from image_event_handler import ImageEventHandler

# logging.basicConfig(
#     level=logging.INFO,
#     format='[%(levelname)s] %(asctime)s - %(message)s'
# )

# # def extract_mac_id(image_path: str) -> str:
# #     return image_path.split('/')[0]
# def extract_mac_id(object_name: str) -> str:
#     parts = object_name.strip("/").split("/")
#     # If the path starts with a version folder like WMS_V3/, use the next segment
#     if len(parts) >= 2 and parts[0].startswith("WMS_"):
#         return parts[1]
#     return parts[0]

# # ...existing imports...

# @functions_framework.cloud_event
# def on_new_image_upload(cloud_event):
#     logging.info("🚀 GCS trigger received. Starting processing...")

#     try:
#         data = cloud_event.data
#         if not isinstance(data, dict):
#             raise TypeError("❌ Invalid event data format. Expected a dict.")

#         bucket = data.get("bucket")
#         name = data.get("name")
#         if not bucket or not name:
#             raise ValueError("❌ Missing 'bucket' or 'name' in event data")

#         image_path = f"gs://{bucket}/{name}"
#         logging.info("📦 Image path: %s", image_path)

#         bq_helper = BigQueryHelper(BQ_TABLE)
#         uploader = VMUploader(VM_USER, VM_IP, VM_KEY_PATH, JSON_VM_FOLDER)

#         handler = ImageEventHandler(
#             bucket=bucket,
#             name=name,
#             bq_helper=bq_helper,
#             uploader=uploader,
#             gcs_bucket_override=GCS_BUCKET_OVERRIDE,
#             gcs_path_prefix=GCS_PATH_PREFIX
#         )

#         # Log the exact mac that will be used
#         mac_id = handler.extract_folder_id()
#         logging.info("📦 Extracted mac_id: %s", mac_id)

#         remote_path = handler.handle()

#         if remote_path:
#             logging.info("✅ JSON file uploaded to VM at: %s", remote_path)
#         else:
#             logging.info("ℹ️ Processing skipped (inactive folder).")

#     except Exception as e:
#         logging.error("❌ Error processing image upload: %s", e)

import os
import logging
import functions_framework
from config import (
    VM_USER, VM_IP, VM_KEY_PATH, JSON_VM_FOLDER, BQ_TABLE,
    GCS_BUCKET_OVERRIDE, GCS_PATH_PREFIX  
)
from bigquery_helper import BigQueryHelper
from vm_uploader import VMUploader
from image_event_handler import ImageEventHandler

logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(asctime)s - %(message)s'
)

# ---- Image-only filter -------------------------------------------------------
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".jfif"}

def is_image_object(name: str, content_type: str | None, size_str: str | None) -> bool:
    """
    True only for real image files we want to process.
    - Skips GCS 'folders' (names ending with '/')
    - Skips temp/partial files and common junk
    - Uses contentType if available; falls back to extension
    - Skips zero-byte objects
    """
    if not name or name.endswith("/"):
        return False

    # Zero-byte guard
    try:
        if size_str is not None and int(size_str) == 0:
            return False
    except ValueError:
        # If size is weird, continue with other checks
        pass

    lower_name = name.lower()
    basename = lower_name.rsplit("/", 1)[-1]

    # Skip common temp/partial artifacts
    if basename.endswith((".tmp", ".part", ".crdownload")):
        return False
    if basename in (".ds_store", "_success"):  # junk markers
        return False

    # Prefer contentType if present
    if content_type:
        if content_type.startswith("image/"):
            return True
        # If contentType is octet-stream or missing, fall back to extension

    # Extension fallback
    _, ext = os.path.splitext(lower_name)
    return ext in IMAGE_EXTS
# -----------------------------------------------------------------------------

def extract_mac_id(object_name: str) -> str:
    parts = object_name.strip("/").split("/")
    # If the path starts with a version folder like WMS_V3/, use the next segment
    if len(parts) >= 2 and parts[0].startswith("WMS_"):
        return parts[1]
    return parts[0]

@functions_framework.cloud_event
def on_new_image_upload(cloud_event):
    logging.info("🚀 GCS trigger received. Starting processing...")

    try:
        data = cloud_event.data
        if not isinstance(data, dict):
            raise TypeError("❌ Invalid event data format. Expected a dict.")

        bucket = data.get("bucket")
        name = data.get("name")
        content_type = data.get("contentType") or data.get("content_type")  # guard both spellings
        size_str = data.get("size") or data.get("contentLength")            # size is a string in GCS events

        if not bucket or not name:
            raise ValueError("❌ Missing 'bucket' or 'name' in event data")

        # ✅ Image-only filter (early exit if not an image)
        if not is_image_object(name, content_type, size_str):
            logging.info("⏭️ Skipping non-image object: name=%s, contentType=%s, size=%s",
                         name, content_type, size_str)
            return "skipped_non_image"

        image_path = f"gs://{bucket}/{name}"
        logging.info("📦 Image path: %s", image_path)

        bq_helper = BigQueryHelper(BQ_TABLE)
        uploader = VMUploader(VM_USER, VM_IP, VM_KEY_PATH, JSON_VM_FOLDER)

        import os

        handler = ImageEventHandler(
            bucket=bucket,
            name=name,
            bq_helper=bq_helper,
            uploader=uploader,
            project_id=os.environ["PROJECT_ID"],
            pubsub_topic=os.environ["PUBSUB_TOPIC"],
            gcs_bucket_override=os.environ.get("GCS_BUCKET_OVERRIDE"),
            gcs_path_prefix=os.environ.get("GCS_PATH_PREFIX", "")
        )


        # Log the exact mac that will be used
        mac_id = handler.extract_folder_id()
        logging.info("📦 Extracted mac_id: %s", mac_id)

        remote_path = handler.handle()

        if remote_path:
            logging.info("✅ JSON file uploaded to VM at: %s", remote_path)
            return "ok"
        else:
            logging.info("ℹ️ Processing skipped (inactive folder).")
            return "skipped_inactive"

    except Exception as e:
        logging.error("❌ Error processing image upload: %s", e, exc_info=True)
        # Optionally re-raise to signal failure to Cloud Functions
        # raise
        return "error"