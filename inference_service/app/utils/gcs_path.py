from typing import Tuple


def parse_gcs_uri(path: str) -> Tuple[str, str]:
    if not path:
        raise ValueError("GCS path cannot be empty")

    normalized_path = path.strip()

    if normalized_path.startswith("gs://"):
        without_scheme = normalized_path[5:]
        parts = without_scheme.split("/", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Invalid GCS URI: {path}")
        return parts[0], parts[1]

    parts = normalized_path.split("/", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid GCS path: {path}")

    return parts[0], parts[1]
