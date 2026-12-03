import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from app.config.settings import YOLO_CONFIG_DIR
from app.models.base import BaseModelRunner
from app.schemas.pipeline_schema import StageConfig

# Import after settings initialize YOLO_CONFIG_DIR in the workspace.
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class UltralyticsModelRunner(BaseModelRunner):
    framework = "ultralytics"

    def run(
        self,
        stage: StageConfig,
        image_path: Path,
        artifact_paths: Dict[str, str],
        output_dir: Path,
        preprocessing_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)

        model_path = artifact_paths.get("model")
        if not model_path:
            raise ValueError(
                f"Stage '{stage.stage}' requires a downloaded model artifact for Ultralytics"
            )

        model = YOLO(model_path)
        confidence_threshold = 0.25
        if stage.model and "confidence_threshold" in stage.model.extra:
            confidence_threshold = float(stage.model.extra["confidence_threshold"])
        logger.info(
            "Ultralytics stage '%s' loading model '%s' with confidence threshold %.4f",
            stage.stage,
            model_path,
            confidence_threshold,
        )

        results = model.predict(
            source=str(image_path),
            conf=confidence_threshold,
            verbose=False,
            save=False,
        )

        if not results:
            return {
                "status": "no_results",
                "detections": [],
                "best_detection": None,
                "next_input_path": None,
            }

        result = results[0]
        detections = self._extract_detections(result)
        best_detection = self._select_best_detection(detections)
        logger.info(
            "Ultralytics stage '%s' produced %s detection(s)",
            stage.stage,
            len(detections),
        )
        for detection in detections:
            logger.info(
                "YOLO detection index=%s class=%s confidence=%.4f bbox=%s mask_area_pixels=%.2f",
                detection["index"],
                detection["class_name"],
                detection["confidence"],
                detection["bbox_xyxy"],
                detection["mask_area_pixels"],
            )
        sanity_check_passed = False
        debug_crop_path = None

        if best_detection:
            debug_crop_path = self._save_crop(
                image_path=image_path,
                detection=best_detection,
                output_path=output_dir / "best_detection_debug_crop.png",
            )
            best_detection["debug_crop_path"] = str(debug_crop_path)
            logger.info(
                "Ultralytics stage '%s' saved debug crop to '%s'",
                stage.stage,
                debug_crop_path,
            )

        if best_detection and self._passes_area_sanity_check(
            stage=stage,
            best_detection=best_detection,
            image_size=result.orig_shape,
        ):
            sanity_check_passed = True
            next_input_path = self._save_crop(
                image_path=image_path,
                detection=best_detection,
                output_path=output_dir / "best_detection_crop.png",
            )
            best_detection["saved_crop_path"] = str(next_input_path)
            logger.info(
                "Ultralytics stage '%s' saved next_input crop to '%s'",
                stage.stage,
                next_input_path,
            )
        else:
            next_input_path = None

        if not detections:
            status = "no_detections"
        elif next_input_path:
            status = "completed_with_next_input"
        elif best_detection and not sanity_check_passed:
            status = "detections_failed_sanity_check"
        else:
            status = "completed_without_next_input"

        return {
            "status": status,
            "detections": detections,
            "best_detection": best_detection,
            "next_input_path": str(next_input_path) if next_input_path else None,
            "yolo_config_dir": str(YOLO_CONFIG_DIR),
        }

    def _extract_detections(self, result) -> List[Dict[str, Any]]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        masks_data = None
        if result.masks is not None and result.masks.data is not None:
            masks_data = result.masks.data.cpu().numpy()

        detections: List[Dict[str, Any]] = []
        for index in range(len(boxes)):
            xyxy = boxes.xyxy[index].cpu().numpy().tolist()
            confidence = float(boxes.conf[index].cpu().numpy())
            cls_id = int(boxes.cls[index].cpu().numpy())

            detection: Dict[str, Any] = {
                "index": index,
                "bbox_xyxy": [float(value) for value in xyxy],
                "confidence": confidence,
                "class_id": cls_id,
                "class_name": result.names.get(cls_id, str(cls_id)),
            }

            if masks_data is not None and index < len(masks_data):
                mask = masks_data[index]
                detection["mask_area_pixels"] = float(mask.sum())
            else:
                x1, y1, x2, y2 = detection["bbox_xyxy"]
                detection["mask_area_pixels"] = float(max(0.0, x2 - x1) * max(0.0, y2 - y1))

            detections.append(detection)

        return detections

    def _select_best_detection(self, detections: List[Dict[str, Any]]) -> Dict[str, Any] | None:
        if not detections:
            return None

        return max(detections, key=lambda item: item["confidence"])

    def _passes_area_sanity_check(
        self,
        stage: StageConfig,
        best_detection: Dict[str, Any],
        image_size,
    ) -> bool:
        if not stage.postprocessing:
            return True

        check = next(
            (item for item in stage.postprocessing if item.get("name") == "mask_area_sanity_check"),
            None,
        )
        if not check:
            return True

        height, width = image_size
        image_area = float(height * width)
        if image_area <= 0:
            return False

        ratio = float(best_detection["mask_area_pixels"]) / image_area
        best_detection["mask_area_ratio"] = ratio
        min_ratio = float(check.get("min_ratio", 0.0))
        max_ratio = float(check.get("max_ratio", 1.0))
        passed = min_ratio <= ratio <= max_ratio
        logger.info(
            "Ultralytics stage '%s' sanity check ratio=%.6f min=%.6f max=%.6f passed=%s",
            stage.stage,
            ratio,
            min_ratio,
            max_ratio,
            passed,
        )
        return passed

    def _save_crop(
        self,
        image_path: Path,
        detection: Dict[str, Any],
        output_path: Path,
    ) -> Path:
        image = Image.open(image_path).convert("RGB")
        x1, y1, x2, y2 = [int(round(value)) for value in detection["bbox_xyxy"]]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.width, x2)
        y2 = min(image.height, y2)

        crop = image.crop((x1, y1, x2, y2))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(output_path)
        return output_path
