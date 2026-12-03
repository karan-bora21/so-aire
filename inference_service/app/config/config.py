import os

PROJECT_ID = os.getenv("PROJECT_ID", "central-database-454408")
SUBSCRIPTION_ID = os.getenv("SUBSCRIPTION_ID", "test-preprocessing-sub")
CONFIG_BUCKET = os.getenv("CONFIG_BUCKET", "wms-image-storage")
YAML_FILE_NAME = os.getenv("YAML_FILE_NAME", "pipeline.yaml")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")