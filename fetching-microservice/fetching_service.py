import json
import os
import time
import logging
from google.cloud import pubsub_v1
from google.cloud import storage

# ---------------- CONFIG ---------------- #
PROJECT_ID = "central-database-454408"
SUBSCRIPTION_ID = "image-test-sub"
BASE_DIR = "/home/karananushka/fetching-microservice/data"
os.makedirs(BASE_DIR, exist_ok=True)

# ---------------- CLIENTS ---------------- #
storage_client = storage.Client(project=PROJECT_ID)
subscriber = pubsub_v1.SubscriberClient()

subscription_path = subscriber.subscription_path(
    PROJECT_ID, SUBSCRIPTION_ID
)

# ---------------- LOGGING ---------------- #
logging.basicConfig(    
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

# ---------------- HELPERS ---------------- #
def parse_gcs_path(gcs_path: str):
    """Returns bucket and blob path"""
    bucket, blob_path = gcs_path.replace("gs://", "").split("/", 1)
    return bucket, blob_path

# ---------------- PUBSUB (EMITTER) ---------------- #
PREPROCESSING_TOPIC_ID = "image-preprocessing-events"
publisher = pubsub_v1.PublisherClient()

preprocessing_topic_path = publisher.topic_path(
    PROJECT_ID,
    PREPROCESSING_TOPIC_ID
)


def download_from_gcs(gcs_path: str, local_path: str) -> bool:
    try:
        bucket_name, blob_path = parse_gcs_path(gcs_path)
        blob = storage_client.bucket(bucket_name).blob(blob_path)

        if not blob.exists():
            logging.warning(f"GCS object does not exist: {gcs_path}")
            return False

        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        blob.download_to_filename(local_path)
        return True

    except Exception as e:
        logging.error(f"Download failed for {gcs_path}: {e}")
        return False


def extract_mac_id(image_path: str) -> str:
    """
    gs://bucket/WMS_V3/<MAC_ID>/<DATE>/file.jpg
    """
    parts = image_path.replace("gs://", "").split("/")
    return parts[2] if len(parts) > 2 else "unknown_mac"


def extract_date_folder(image_path: str) -> str:
    parts = image_path.replace("gs://", "").split("/")
    return parts[3] if len(parts) > 3 else "unknown_date"


def callback(message):
    try:
        payload = json.loads(message.data.decode())
        image_path = payload.get("image_path")

        if not image_path:
            logging.error("Payload missing image_path")
            message.ack()  # permanent issue
            return

        mac_id = extract_mac_id(image_path)

        target_dir = os.path.join(BASE_DIR, mac_id)
        image_local_path = os.path.join(target_dir, os.path.basename(image_path))

        logging.info(f"📥 Processing image for MAC ID: {mac_id}")

        if not download_from_gcs(image_path, image_local_path):
            logging.warning(
                f"Image not available yet, retrying later | {image_path}"
            )
            message.nack()  # retry + DLQ after max attempts
            return

        logging.info("✅ Image downloaded")

        csv_local_path = None

        csv_path = payload.get("csv_path")
        if csv_path:
            csv_local_path = os.path.join(target_dir, os.path.basename(csv_path))
            if not download_from_gcs(csv_path, csv_local_path):
                logging.warning("CSV missing, continuing without CSV")
                csv_local_path = None

        emit_preprocessing_event(
            mac_id=mac_id,
            image_local_path=image_local_path,
            image_gcs_path=image_path,
            csv_local_path=csv_local_path
        )

        message.ack()


        message.ack()

    except json.JSONDecodeError:
        logging.error("Invalid JSON payload")
        message.ack()  # never retry bad messages

    except Exception as e:
        logging.exception("Unhandled error")
        message.nack()

def emit_preprocessing_event(mac_id, image_local_path, image_gcs_path, csv_local_path=None):
    event = {
        "event_type": "IMAGE_READY_FOR_PREPROCESSING",
        "mac_id": mac_id,
        "image_local_path": image_local_path,
        "image_gcs_path": image_gcs_path,
        "csv_local_path": csv_local_path,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ")
    }

    future = publisher.publish(
        preprocessing_topic_path,
        json.dumps(event).encode("utf-8")
    )
    message_id = future.result(timeout=30)

    logging.info(f"📤 Emitted preprocessing event for {mac_id}, message_id={message_id}")

# ---------------- MAIN ---------------- #
def main():
    logging.info("🚀 Fetching microservice started")

    streaming_pull_future = subscriber.subscribe(
        subscription_path,
        callback=callback
    )

    logging.info("📡 Waiting for Pub/Sub messages...")

    try:
        streaming_pull_future.result()
    except KeyboardInterrupt:
        streaming_pull_future.cancel()



if __name__ == "__main__":
    main()
