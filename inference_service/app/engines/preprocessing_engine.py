import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageOps

from app.schemas.pipeline_schema import PreprocessingStepConfig

logger = logging.getLogger(__name__)


class PreprocessingEngine:
    def run(
        self,
        image_path: Path,
        steps: List[PreprocessingStepConfig],
        output_dir: Path,
        save_intermediate: bool = False,
    ) -> Dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)

        image = Image.open(image_path)
        metadata: Dict[str, Any] = {
            "source_path": str(image_path),
            "initial_mode": image.mode,
            "initial_size": list(image.size),
            "applied_steps": [],
        }
        intermediate_paths: List[str] = []
        normalized_array = None

        for index, step in enumerate(steps):
            logger.info("Applying preprocessing step '%s'", step.name)
            image, step_metadata, normalized_array = self._apply_step(
                image=image,
                step=step,
                current_normalized_array=normalized_array,
            )
            metadata["applied_steps"].append(step_metadata)

            should_save_step = save_intermediate or index == len(steps) - 1
            if should_save_step and self._can_save_image(image):
                step_path = output_dir / f"{index + 1:02d}_{step.name}.png"
                image.save(step_path)
                intermediate_paths.append(str(step_path))

        final_image_path = None
        if intermediate_paths:
            final_image_path = intermediate_paths[-1]

        metadata["final_mode"] = image.mode
        metadata["final_size"] = list(image.size)
        metadata["normalized_shape"] = (
            list(normalized_array.shape) if normalized_array is not None else None
        )

        return {
            "final_path": final_image_path,
            "final_image": image,
            "normalized_array": normalized_array,
            "metadata": metadata,
            "intermediate_paths": intermediate_paths,
        }

    def _apply_step(
        self,
        image: Image.Image,
        step: PreprocessingStepConfig,
        current_normalized_array: Any,
    ) -> tuple[Image.Image, Dict[str, Any], Any]:
        if step.name == "original":
            return self._apply_original(image, step)

        if step.name == "exif_transpose":
            transformed = ImageOps.exif_transpose(image)
            return transformed, {"name": step.name}, current_normalized_array

        if step.name == "convert_color":
            target_mode = str(step.params.get("to", "rgb")).upper()
            transformed = image.convert(target_mode)
            return transformed, {"name": step.name, "to": target_mode}, None

        if step.name == "resize_with_padding":
            transformed = self._apply_resize_with_padding(image, step)
            return transformed, {
                "name": step.name,
                "target_size": step.params.get("target_size"),
            }, None

        if step.name == "normalize":
            normalized_array = self._apply_normalize(image, step)
            return image, {"name": step.name}, normalized_array

        raise ValueError(f"Unsupported preprocessing step: {step.name}")

    def _apply_original(
        self, image: Image.Image, step: PreprocessingStepConfig
    ) -> tuple[Image.Image, Dict[str, Any], Any]:
        width = step.params.get("width")
        height = step.params.get("height")

        if width and height and image.size != (int(width), int(height)):
            resized = image.resize((int(width), int(height)))
            return resized, {"name": step.name, "resized_to": [int(width), int(height)]}, None

        return image.copy(), {"name": step.name, "resized_to": None}, None

    def _apply_resize_with_padding(
        self,
        image: Image.Image,
        step: PreprocessingStepConfig,
    ) -> Image.Image:
        target_size = int(step.params["target_size"])
        pad_color = tuple(step.params.get("pad_color", [0, 0, 0]))

        resized = image.copy()
        resized.thumbnail((target_size, target_size))

        background = Image.new(resized.mode, (target_size, target_size), pad_color)
        offset = (
            (target_size - resized.width) // 2,
            (target_size - resized.height) // 2,
        )
        background.paste(resized, offset)
        return background

    def _apply_normalize(
        self,
        image: Image.Image,
        step: PreprocessingStepConfig,
    ) -> np.ndarray:
        image_array = np.asarray(image).astype(np.float32) / 255.0
        mean = np.asarray(step.params.get("mean", [0.0, 0.0, 0.0]), dtype=np.float32)
        std = np.asarray(step.params.get("std", [1.0, 1.0, 1.0]), dtype=np.float32)
        return (image_array - mean) / std

    def _can_save_image(self, image: Image.Image) -> bool:
        return isinstance(image, Image.Image)
