from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class ImageReadyEvent:
    event_type: str
    mac_id: str
    image_local_path: str
    image_gcs_path: str
    csv_local_path: Optional[str]
    timestamp: Optional[str]

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ImageReadyEvent":
        event_type = payload.get("event_type")
        if event_type != "IMAGE_READY_FOR_PREPROCESSING":
            raise ValueError(
                "Unsupported event_type. Expected IMAGE_READY_FOR_PREPROCESSING"
            )

        required_fields = [
            "event_type",
            "mac_id",
            "image_local_path",
            "image_gcs_path",
        ]

        missing_fields = [field for field in required_fields if not payload.get(field)]
        if missing_fields:
            raise ValueError(
                f"Missing required fields in payload: {', '.join(missing_fields)}"
            )

        return cls(
            event_type=event_type,
            mac_id=payload["mac_id"],
            image_local_path=payload["image_local_path"],
            image_gcs_path=payload["image_gcs_path"],
            csv_local_path=payload.get("csv_local_path"),
            timestamp=payload.get("timestamp"),
        )
