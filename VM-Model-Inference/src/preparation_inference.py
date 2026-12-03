import asyncio
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
import yaml

import torch
import numpy as np
from PIL import Image, ImageOps

from config import ModelConfig
from src.gpu_manager import GPUManager, ModelType


class PreparationInference:
    """
    Preparation inference for the preparation usecase.
    Uses dual models: CS (SKU) and Vessel models.
    Preprocessing mirrors training DALI pipeline:
      - Resize with aspect ratio so both sides <= 512
      - Pad to 512x512 with white
      - Normalize with ImageNet mean/std
    """

    IMG_SIZE = 512  # must match training

    def __init__(self, gpu_manager: GPUManager, model_config: ModelConfig):
        self.gpu_manager = gpu_manager
        self.model_config = model_config
        self.logger = logging.getLogger("vm_inference.preparation_inference")

        # Load class definitions for both models
        cs_classes_path = (
            model_config.preparation_cs_classes_path if model_config
            else "classes/preparation-usecase/convnext-cs-kcco_class_mapping.yaml"
        )
        vessel_classes_path = (
            model_config.preparation_vessel_classes_path if model_config
            else "classes/preparation-usecase/convnext-vessel-kcco_class_mapping.yaml"
        )
        
        self.cs_classes = self._load_classes_from_yaml(cs_classes_path)
        self.vessel_classes = self._load_classes_from_yaml(vessel_classes_path)
        
        self.logger.info(f"Loaded CS classes from: {cs_classes_path} ({len(self.cs_classes)} classes)")
        self.logger.info(f"Loaded Vessel classes from: {vessel_classes_path} ({len(self.vessel_classes)} classes)")

        # Error directory
        self.error_dir = Path("images/errors")
        self.error_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info("Preparation Inference Engine initialized")

    async def predict_batch(self, image_paths: List[str], local_image_paths: List[Path]) -> List[Dict[str, Any]]:
        self.logger.info(f"Processing {len(image_paths)} preparation images")

        # Get models (already loaded by batch processor)
        cs_model = self.gpu_manager.loaded_models.get(ModelType.PREPARATION_CS)
        vessel_model = self.gpu_manager.loaded_models.get(ModelType.PREPARATION_VESSEL)

        if cs_model is None:
            raise RuntimeError("PREPARATION_CS model is not loaded in GPUManager.")
        if vessel_model is None:
            raise RuntimeError("PREPARATION_VESSEL model is not loaded in GPUManager.")

        results = []
        for img_path, local_path in zip(image_paths, local_image_paths):
            try:
                prediction = await self._predict_single(img_path, local_path, cs_model, vessel_model)
                results.append(prediction)
            except Exception as e:
                self.logger.error(f"Prediction failed for {img_path}: {e}")
                results.append(self._create_error_result(img_path, str(e)))

        return results

    def _assert_output_size(self, model: Any, classes: List[str], model_name: str):
        # Robustly determine num_classes
        num_classes = getattr(model, "num_classes", None)
        if num_classes is None:
            # fallbacks
            if hasattr(model, "get_classifier"):
                try:
                    head = model.get_classifier()
                    num_classes = getattr(head, "out_features", None)
                    if isinstance(num_classes, torch.Tensor):
                        num_classes = int(num_classes.item())
                except Exception:
                    num_classes = None
            if num_classes is None and hasattr(model, "fc"):
                num_classes = getattr(model.fc, "out_features", None)
            if num_classes is None and hasattr(model, "classifier"):
                try:
                    num_classes = model.classifier[-1].out_features
                except Exception:
                    pass

        if num_classes is None:
            num_classes = len(classes)

        if int(num_classes) != len(classes):
            raise ValueError(
                f"{model_name} model output size ({int(num_classes)}) doesn't match class mapping size ({len(classes)})"
            )

    @staticmethod
    def _letterbox_white(img: Image.Image, size: int) -> Image.Image:
        """Resize w/ aspect ratio so both sides <= size, then pad to size×size (white)."""
        if img.mode != "RGB":
            img = img.convert("RGB")

        w, h = img.size
        if w == 0 or h == 0:
            raise ValueError("Invalid image size (zero dimension).")

        scale = min(size / w, size / h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        img_resized = img.resize((new_w, new_h), Image.BILINEAR)

        # Create white canvas
        canvas = Image.new("RGB", (size, size), (255, 255, 255))
        left = (size - new_w) // 2
        top = (size - new_h) // 2
        canvas.paste(img_resized, (left, top))
        return canvas

    async def _predict_single(self, image_path: str, local_path: Path, cs_model: Any, vessel_model: Any) -> Dict[str, Any]:
        start_time = time.time()

        # Verify classifier sizes
        self._assert_output_size(cs_model, self.cs_classes, "CS")
        self._assert_output_size(vessel_model, self.vessel_classes, "Vessel")

        cs_model.eval()
        vessel_model.eval()
        device = self.gpu_manager.get_device()
        use_cuda = device.type == "cuda"
        autocast_device = "cuda" if use_cuda else "cpu"

        with torch.no_grad():
            # Load image
            image = Image.open(local_path)
            try:
                image = ImageOps.exif_transpose(image)
            except Exception:
                pass
            image = image.convert("RGB")

            # === DALI-matching preprocessing ===
            # 1) Resize (not larger) + pad to 512x512 white
            image_padded = self._letterbox_white(image, self.IMG_SIZE)

            # 2) To tensor float32 CHW in [0,1]
            np_img = np.asarray(image_padded, dtype=np.float32) / 255.0  # HWC, [0..1]
            tensor = torch.from_numpy(np_img).permute(2, 0, 1).unsqueeze(0)  # 1x3xHxW

            # 3) Normalize with ImageNet stats (same as mean/std*255 in DALI)
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            tensor = (tensor - mean) / std

            # Move to device
            tensor = tensor.to(device, non_blocking=True).to(memory_format=torch.channels_last)

            # Forward pass for CS model (SKU prediction)
            with torch.amp.autocast(autocast_device):
                cs_outputs = cs_model(tensor)
                if isinstance(cs_outputs, (list, tuple)):
                    cs_outputs = cs_outputs[0]
                cs_probs = torch.softmax(cs_outputs, dim=1)

            cs_conf_val, cs_class_index = torch.max(cs_probs, dim=1)
            sku_confidence = float(cs_conf_val.item())
            cs_class_idx = int(cs_class_index.item())
            sku_name = (
                self.cs_classes[cs_class_idx] if 0 <= cs_class_idx < len(self.cs_classes) else "Unknown"
            )

            # Forward pass for Vessel model
            with torch.amp.autocast(autocast_device):
                vessel_outputs = vessel_model(tensor)
                if isinstance(vessel_outputs, (list, tuple)):
                    vessel_outputs = vessel_outputs[0]
                vessel_probs = torch.softmax(vessel_outputs, dim=1)

            vessel_conf_val, vessel_class_index = torch.max(vessel_probs, dim=1)
            vessel_confidence = float(vessel_conf_val.item())
            vessel_class_idx = int(vessel_class_index.item())
            vessel_name = (
                self.vessel_classes[vessel_class_idx] if 0 <= vessel_class_idx < len(self.vessel_classes) else "Unknown"
            )

        result = {
            "image_path": image_path,
            "sku_name": sku_name,
            "sku_confidence": sku_confidence,
            "vessel_name": vessel_name,
            "vessel_confidence": vessel_confidence,
            "inference_time_ms": (time.time() - start_time) * 1000.0,
            "models_used": [
                Path(self.gpu_manager.model_paths[ModelType.PREPARATION_CS]).name,
                Path(self.gpu_manager.model_paths[ModelType.PREPARATION_VESSEL]).name
            ]
        }

        if sku_confidence < 0.5 or vessel_confidence < 0.5:
            result["warning"] = "Low confidence - consider manual review"

        return result

    def _create_error_result(self, image_path: str, error: str) -> Dict[str, Any]:
        return {
            "image_path": image_path,
            "sku_name": None,
            "sku_confidence": 0.0,
            "vessel_name": None,
            "vessel_confidence": 0.0,
            "inference_time_ms": 0.0,
            "models_used": ["failed"],
            "error": error
        }

    async def cleanup(self) -> None:
        self.logger.info("Preparation Inference Engine cleanup completed")

    def _load_classes_from_yaml(self, yaml_path: str) -> List[str]:
        """Load class names from YAML; supports both dict {id:name} and list [name,...]."""
        try:
            yaml_file = Path(yaml_path)
            if not yaml_file.exists():
                self.logger.error(f"Class file not found: {yaml_path}")
                return ["Unknown"]

            with open(yaml_file, "r") as f:
                data = yaml.safe_load(f) or {}

            names = data.get("names")
            if names is None:
                self.logger.error(f"No 'names' section found in {yaml_path}")
                return ["Unknown"]

            if isinstance(names, dict):
                # keys might be strings; normalize to int
                keyed = {int(k): v for k, v in names.items()}
                class_list = [keyed.get(i, "Unknown") for i in range(len(keyed))]
            elif isinstance(names, list):
                class_list = list(names)
            else:
                self.logger.error(f"Unsupported 'names' type in {yaml_path}: {type(names)}")
                return ["Unknown"]

            self.logger.info(f"Loaded {len(class_list)} classes from {yaml_path}")
            return class_list

        except Exception as e:
            self.logger.error(f"Failed to load classes from {yaml_path}: {e}")
            return ["Unknown"]

