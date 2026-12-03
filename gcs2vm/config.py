import os

# -----------------------------
# VM / JSON transfer
# -----------------------------
VM_USER = os.getenv("VM_USER")
VM_IP = os.getenv("VM_IP")
JSON_VM_FOLDER = os.getenv("JSON_VM_FOLDER")
VM_KEY_CONTENT = os.getenv("VM_KEY_SECRET")
VM_KEY_PATH = "/tmp/gpu_vm_key.pem"

# -----------------------------
# BigQuery
# -----------------------------
BQ_TABLE = os.getenv("BQ_TABLE")

# -----------------------------
# Pub/Sub (NEW)
# -----------------------------
PROJECT_ID = os.getenv("PROJECT_ID")
PUBSUB_TOPIC = os.getenv("PUBSUB_TOPIC")

# -----------------------------
# GCS path overrides (optional)
# -----------------------------
GCS_BUCKET_OVERRIDE = os.getenv("GCS_BUCKET_OVERRIDE")
GCS_PATH_PREFIX = os.getenv("GCS_PATH_PREFIX", "").strip("/")

# -----------------------------
# Validation
# -----------------------------
required_env_vars = {
    "VM_USER": VM_USER,
    "VM_IP": VM_IP,
    "JSON_VM_FOLDER": JSON_VM_FOLDER,
    "BQ_TABLE": BQ_TABLE,
    "VM_KEY_SECRET": VM_KEY_CONTENT,
    "PROJECT_ID": PROJECT_ID,
    "PUBSUB_TOPIC": PUBSUB_TOPIC,
}

for key, value in required_env_vars.items():
    if not value:
        raise EnvironmentError(f"❌ Environment variable {key} is not set")

# -----------------------------
# Save VM SSH key securely
# -----------------------------
with open(VM_KEY_PATH, "w") as f:
    f.write(VM_KEY_CONTENT)

os.chmod(VM_KEY_PATH, 0o600)
