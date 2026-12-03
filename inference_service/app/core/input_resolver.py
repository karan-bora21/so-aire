from pathlib import Path

from app.schemas.event_schema import ImageReadyEvent
from app.services.gcs_service import GCSService


class InputResolver:
    def __init__(self, gcs_service: GCSService) -> None:
        self.gcs_service = gcs_service

    def resolve(self, event: ImageReadyEvent, destination_dir: Path) -> Path:
        local_path = Path(event.image_local_path)
        if local_path.exists():
            return local_path

        if event.image_gcs_path:
            return self._download_from_gcs(event.image_gcs_path, destination_dir)

        raise FileNotFoundError(
            f"Input image not found locally and no GCS fallback available for {event.mac_id}"
        )

    def _download_from_gcs(self, image_gcs_path: str, destination_dir: Path) -> Path:
        filename = Path(image_gcs_path).name
        local_path = destination_dir / filename
        return self.gcs_service.download_file_from_uri(image_gcs_path, local_path)
