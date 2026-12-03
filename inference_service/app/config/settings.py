import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


BASE_DIR = Path(__file__).resolve().parents[2]

PROJECT_ID = os.getenv("PROJECT_ID", "central-database-454408")
SUBSCRIPTION_ID = os.getenv("SUBSCRIPTION_ID", "image-preprocessing-events-sub")
CONFIG_BUCKET = os.getenv("CONFIG_BUCKET", "wms-image-storage")
YAML_FILE_NAME = os.getenv("YAML_FILE_NAME", "pipeline.yaml")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "LmOGW3I8lpJACYIdSIrG")
BIGQUERY_TABLE_ID = os.getenv(
    "BIGQUERY_TABLE_ID",
    f"{PROJECT_ID}.tempdb_dataset.bar_system_table_test",
)
CUSTOMER_DEVICE_TABLE_ID = os.getenv(
    "CUSTOMER_DEVICE_TABLE_ID",
    f"{PROJECT_ID}.customer_management.device_table",
)
GOOGLE_CREDENTIALS_PATH = Path(
    os.getenv(
        "GOOGLE_CREDENTIALS_PATH",
        str(BASE_DIR / "central-database-454408-11fee7b799ed.json"),
    )
).resolve()
LOCAL_STORAGE_DIR = Path(
    os.getenv("LOCAL_STORAGE_DIR", str(BASE_DIR / "local_storage"))
).resolve()
LOCAL_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_DIR = Path(
    os.getenv("CONFIG_DIR", str(BASE_DIR / "configs"))
).resolve()

LOCAL_CONFIG_DIR = Path(
    os.getenv("LOCAL_CONFIG_DIR", str(LOCAL_STORAGE_DIR / "configs"))
).resolve()
LOCAL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_RUNTIME_DIR = Path(
    os.getenv("LOCAL_RUNTIME_DIR", str(LOCAL_STORAGE_DIR / "runtime"))
).resolve()
LOCAL_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_INPUT_DIR = Path(
    os.getenv("LOCAL_INPUT_DIR", str(LOCAL_RUNTIME_DIR / "inputs"))
).resolve()
LOCAL_INPUT_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_MODEL_DIR = Path(
    os.getenv("LOCAL_MODEL_DIR", str(LOCAL_STORAGE_DIR / "models"))
).resolve()
LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

YOLO_CONFIG_DIR = Path(
    os.getenv("YOLO_CONFIG_DIR", str(LOCAL_STORAGE_DIR / "ultralytics"))
).resolve()
YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))

LOCAL_LOG_DIR = Path(
    os.getenv("LOCAL_LOG_DIR", str(LOCAL_STORAGE_DIR / "logs"))
).resolve()
LOCAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
