import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import timm
import torch
import yaml

from app.models.base import BaseModelRunner
from app.schemas.pipeline_schema import StageConfig

logger = logging.getLogger(__name__)


class PyTorchClassificationRunner(BaseModelRunner):
    framework = "pytorch"

    def __init__(self) -> None:
        self._model_cache: Dict[str, torch.nn.Module] = {}
        self._class_map_cache: Dict[str, Dict[int, str]] = {}

    def run(
        self,
        stage: StageConfig,
        image_path: Path,
        artifact_paths: Dict[str, str],
        output_dir: Path,
        preprocessing_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        model_path = artifact_paths.get("model")
        class_map_path = artifact_paths.get("classes")
        if not model_path:
            raise ValueError(
                f"Stage '{stage.stage}' requires a downloaded PyTorch model artifact"
            )
        if not class_map_path:
            raise ValueError(
                f"Stage '{stage.stage}' requires a downloaded class mapping artifact"
            )

        class_map = self._load_class_map(class_map_path)
        model = self._load_model(model_path, len(class_map))
        input_tensor = self._build_input_tensor(preprocessing_result)

        model.eval()
        with torch.no_grad():
            logits = model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)
            top_probabilities, top_indices = torch.topk(
                probabilities,
                k=min(5, probabilities.shape[1]),
                dim=1,
            )

        top_predictions = []
        for probability, class_index in zip(
            top_probabilities[0].tolist(),
            top_indices[0].tolist(),
        ):
            top_predictions.append(
                {
                    "class_id": int(class_index),
                    "class_name": class_map.get(int(class_index), str(class_index)),
                    "probability": float(probability),
                }
            )

        predicted_class_id = int(top_indices[0][0].item())
        predicted_class_name = class_map.get(predicted_class_id, str(predicted_class_id))
        logger.info(
            "PyTorch stage '%s' predicted class '%s' (id=%s)",
            stage.stage,
            predicted_class_name,
            predicted_class_id,
        )
        for prediction in top_predictions:
            logger.info(
                "PyTorch top prediction class=%s id=%s probability=%.6f",
                prediction["class_name"],
                prediction["class_id"],
                prediction["probability"],
            )

        return {
            "status": "completed",
            "predicted_class_id": predicted_class_id,
            "predicted_class_name": predicted_class_name,
            "top_predictions": top_predictions,
            "logits_shape": list(logits.shape),
            "next_input_path": None,
        }

    def _load_model(self, model_path: str, num_classes: int) -> torch.nn.Module:
        if model_path in self._model_cache:
            logger.info("Using cached PyTorch model '%s'", model_path)
            return self._model_cache[model_path]

        state_dict = torch.load(model_path, map_location="cpu")
        model = timm.create_model("convnext_base", pretrained=False, num_classes=num_classes)
        model.load_state_dict(state_dict, strict=True)
        logger.info(
            "Loaded PyTorch ConvNeXt model '%s' with %s classes",
            model_path,
            num_classes,
        )
        self._model_cache[model_path] = model
        return model

    def _load_class_map(self, class_map_path: str) -> Dict[int, str]:
        if class_map_path in self._class_map_cache:
            logger.info("Using cached class mapping '%s'", class_map_path)
            return self._class_map_cache[class_map_path]

        with open(class_map_path, "r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

        names = data.get("names", {})
        class_map = {int(key): str(value) for key, value in names.items()}
        logger.info(
            "Loaded class mapping '%s' with %s classes",
            class_map_path,
            len(class_map),
        )
        self._class_map_cache[class_map_path] = class_map
        return class_map

    def _build_input_tensor(self, preprocessing_result: Dict[str, Any]) -> torch.Tensor:
        normalized_array = preprocessing_result.get("normalized_array")
        if normalized_array is None:
            raise ValueError(
                "PyTorch classification runner requires normalized preprocessing output"
            )

        tensor = torch.from_numpy(np.asarray(normalized_array, dtype=np.float32))
        if tensor.ndim != 3:
            raise ValueError(f"Expected normalized image tensor with 3 dims, got {tensor.shape}")

        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        return tensor
