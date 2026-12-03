# import asyncio
# import logging
# import time
# from pathlib import Path
# from typing import Dict, List, Optional, Any, Tuple
# import yaml

# import torch
# import torch.nn.functional as F
# import numpy as np
# from PIL import Image
# import torchvision.transforms as transforms

# from config import ModelConfig
# from src.gpu_manager import GPUManager, ModelType


# class CountInference:
#     # Simple count inference for counting usecase
    
#     def __init__(self, gpu_manager: GPUManager, model_config: ModelConfig):
#         self.gpu_manager = gpu_manager
#         self.model_config = model_config
#         self.logger = logging.getLogger("vm_inference.count_inference")
        
#         # Load class definitions from count-classes.yaml
#         count_classes_path = model_config.count_classes_path if model_config else "classes/count-usecase/kcoo-count.yaml"
#         self.product_classes = self._load_classes_from_yaml(count_classes_path)
#         self.logger.info(f"Loaded count classes from: {count_classes_path}")
        
#         # Error directory
#         self.error_dir = Path("images/errors")
#         self.error_dir.mkdir(parents=True, exist_ok=True)
        
#         self.logger.info("Count Inference Engine initialized")
    
#     async def predict_batch(self, image_paths: List[str], local_image_paths: List[Path]) -> List[Dict[str, Any]]:
#         # Process batch of images
#         self.logger.info(f"Processing {len(image_paths)} count images")
        
#         # Get model (already loaded by batch processor)
#         count_model = self.gpu_manager.loaded_models.get(ModelType.COUNT)
        
#         results = []
#         failed_images = []
        
#         # Process each image
#         for img_path, local_path in zip(image_paths, local_image_paths):
#             try:
#                 prediction = await self._predict_single(img_path, local_path, count_model)
#                 results.append(prediction)
#             except Exception as e:
#                 self.logger.error(f"Prediction failed for {img_path}: {e}")
#                 results.append(self._create_error_result(img_path, str(e)))
        
#         return results
    
#     async def _predict_single(self, image_path: str, local_path: Path, count_model: Any) -> Dict[str, Any]:
#         # Predict on single image using single torch model
#         start_time = time.time()
        
#         # Verify model and class mapping compatibility
#         if hasattr(count_model, 'get_classifier'):
#             model_output_size = count_model.get_classifier().out_features
#         elif hasattr(count_model, 'fc'):
#             model_output_size = count_model.fc.out_features
#         elif hasattr(count_model, 'classifier'):
#             model_output_size = count_model.classifier[-1].out_features
#         else:
#             model_output_size = len(self.product_classes)  # Fallback
        
#         if model_output_size != len(self.product_classes):
#             raise ValueError(f"Model output size ({model_output_size}) doesn't match class mapping size ({len(self.product_classes)})")
        
#         # Put model in evaluation mode
#         count_model.eval()
        
#         with torch.no_grad():
#             # Load image and apply same preprocessing as DALI validation pipeline
#             image = Image.open(local_path)
            
#             # Handle EXIF orientation
#             try:
#                 from PIL import ImageOps
#                 image = ImageOps.exif_transpose(image)
#             except:
#                 pass  # If EXIF handling fails, continue with original
            
#             image = image.convert('RGB')
            
#             # Step 1: Resize to 256 (maintaining aspect ratio)
#             # This matches DALI's fn.resize(images, size=256)
#             w, h = image.size
#             if h < w:
#                 new_h = 256
#                 new_w = int(256 * w / h)
#             else:
#                 new_w = 256
#                 new_h = int(256 * h / w)
#             image_resized = image.resize((new_w, new_h), Image.BILINEAR)
            
#             # Step 2: Center crop to 224x224
#             # This matches DALI's fn.crop(images, crop=(224, 224))
#             left = (new_w - 224) // 2
#             top = (new_h - 224) // 2
#             right = left + 224
#             bottom = top + 224
#             image_cropped = image_resized.crop((left, top, right, bottom))
            
#             # Step 3: Convert to tensor and normalize with ImageNet stats
#             # Convert to numpy array and scale to [0, 1]
#             image_array = np.array(image_cropped).astype(np.float32) / 255.0
#             # HWC -> CHW
#             image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
            
#             # Apply ImageNet normalization (mean and std in 0-255 range to match DALI)
#             # This exactly matches DALI's normalization scale
#             mean = torch.tensor([0.485 * 255, 0.456 * 255, 0.406 * 255]).view(1, 3, 1, 1) / 255.0
#             std = torch.tensor([0.229 * 255, 0.224 * 255, 0.225 * 255]).view(1, 3, 1, 1) / 255.0
#             image_tensor = (image_tensor - mean) / std
            
#             # Move to GPU
#             image_tensor = image_tensor.to(self.gpu_manager.get_device())
            
#             # Forward pass
#             outputs = count_model(image_tensor)
#             # Handle different output formats
#             if isinstance(outputs, (list, tuple)):
#                 outputs = outputs[0]
            
#             # Apply softmax to get probabilities
#             probs = torch.softmax(outputs, dim=1)
            
#             confidence_value, class_index = torch.max(probs, dim=1)
#             product_conf = float(confidence_value.item())
#             class_idx = int(class_index.item())
#             product_name = self.product_classes[class_idx] if 0 <= class_idx < len(self.product_classes) else "Unknown"
            
#         result = {
#             "image_path": image_path,
#             "product_name": product_name,
#             "confidence_product": product_conf,
#             "inference_time_ms": (time.time() - start_time) * 1000,
#             "models_used": [Path(self.gpu_manager.model_paths[ModelType.COUNT]).name]
#         }
        
#         # Add warning for low confidence
#         if product_conf < 0.5:
#             result["warning"] = "Low confidence - consider manual review"
        
#         return result
    
#     def _create_error_result(self, image_path: str, error: str) -> Dict[str, Any]:
#         # Create error result
#         return {
#             "image_path": image_path,
#             "product_name": None,
#             "confidence_product": 0.0,
#             "inference_time_ms": 0.0,
#             "models_used": ["failed"],
#             "error": error
#         }
    
#     async def cleanup(self) -> None:
#         # Simple cleanup
#         self.logger.info("Count Inference Engine cleanup completed") 
    
#     def _load_classes_from_yaml(self, yaml_path: str) -> List[str]:
#         # Load class names from YAML file
#         try:
#             yaml_file = Path(yaml_path)
#             if not yaml_file.exists():
#                 self.logger.error(f"Class file not found: {yaml_path}")
#                 return ["Unknown"]
            
#             with open(yaml_file, 'r') as f:
#                 data = yaml.safe_load(f)
            
#             # Extract class names in order
#             if 'names' in data:
#                 names = data['names']
#                 # Convert to list maintaining order by class ID
#                 class_list = []
#                 for i in range(len(names)):
#                     if i in names:
#                         class_list.append(names[i])
#                     else:
#                         class_list.append("Unknown")
                
#                 self.logger.info(f"Loaded {len(class_list)} classes from {yaml_path}")
#                 return class_list
#             else:
#                 self.logger.error(f"No 'names' section found in {yaml_path}")
#                 return ["Unknown"]
                
#         except Exception as e:
#             self.logger.error(f"Failed to load classes from {yaml_path}: {e}")
#             return ["Unknown"]



import asyncio
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
import yaml

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageOps

from config import ModelConfig
from src.gpu_manager import GPUManager, ModelType


class CountInference:
    """
    Count inference for the counting usecase.
    Preprocessing mirrors training DALI pipeline:
      - Resize with aspect ratio so both sides <= 512
      - Pad to 512x512 with white
      - Normalize with ImageNet mean/std
    """

    IMG_SIZE = 512  # must match training

    def __init__(self, gpu_manager: GPUManager, model_config: ModelConfig):
        self.gpu_manager = gpu_manager
        self.model_config = model_config
        self.logger = logging.getLogger("vm_inference.count_inference")

        # Load class definitions
        count_classes_path = (
            model_config.count_classes_path if model_config
            else "classes/count-usecase/convnext-nkcco_class_mapping.yaml"
        )
        self.product_classes = self._load_classes_from_yaml(count_classes_path)
        self.logger.info(f"Loaded count classes from: {count_classes_path}")

        # Error directory
        self.error_dir = Path("images/errors")
        self.error_dir.mkdir(parents=True, exist_ok=True)

        # Optional temperature scaling (if produced during training)
        self.temperature: Optional[float] = None
        try:
            model_path = self.gpu_manager.model_paths.get(ModelType.COUNT)
            if model_path:
                tpath = Path(model_path).with_name(
                    Path(model_path).stem + "_temperature.txt"
                )
                if tpath.exists():
                    self.temperature = float(tpath.read_text().strip())
                    self.logger.info(f"Loaded temperature: {self.temperature:.4f}")
        except Exception as e:
            self.logger.warning(f"Failed to load temperature scaling: {e}")

        self.logger.info("Count Inference Engine initialized")

    async def predict_batch(self, image_paths: List[str], local_image_paths: List[Path]) -> List[Dict[str, Any]]:
        self.logger.info(f"Processing {len(image_paths)} count images")

        # Get model (already loaded by batch processor)
        count_model = self.gpu_manager.loaded_models.get(ModelType.COUNT)

        results = []
        for img_path, local_path in zip(image_paths, local_image_paths):
            try:
                prediction = await self._predict_single(img_path, local_path, count_model)
                results.append(prediction)
            except Exception as e:
                self.logger.error(f"Prediction failed for {img_path}: {e}")
                results.append(self._create_error_result(img_path, str(e)))

        return results

    def _assert_output_size(self, model: Any):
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
            num_classes = len(self.product_classes)

        if int(num_classes) != len(self.product_classes):
            raise ValueError(
                f"Model output size ({int(num_classes)}) doesn't match class mapping size ({len(self.product_classes)})"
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

    async def _predict_single(self, image_path: str, local_path: Path, count_model: Any) -> Dict[str, Any]:
        start_time = time.time()

        if count_model is None:
            raise RuntimeError("COUNT model is not loaded in GPUManager.")

        # Verify classifier size
        self._assert_output_size(count_model)

        count_model.eval()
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

            # Forward
            with torch.amp.autocast(autocast_device):
                outputs = count_model(tensor)

                if isinstance(outputs, (list, tuple)):
                    outputs = outputs[0]

                # Optional temperature scaling (if present)
                if self.temperature and self.temperature > 0:
                    outputs = outputs / float(self.temperature)

                probs = torch.softmax(outputs, dim=1)

            conf_val, class_index = torch.max(probs, dim=1)
            product_conf = float(conf_val.item())
            class_idx = int(class_index.item())
            product_name = (
                self.product_classes[class_idx] if 0 <= class_idx < len(self.product_classes) else "Unknown"
            )

        result = {
            "image_path": image_path,
            "product_name": product_name,
            "confidence_product": product_conf,
            "inference_time_ms": (time.time() - start_time) * 1000.0,
            "models_used": [Path(self.gpu_manager.model_paths[ModelType.COUNT]).name]
        }

        if product_conf < 0.5:
            result["warning"] = "Low confidence - consider manual review"

        return result

    def _create_error_result(self, image_path: str, error: str) -> Dict[str, Any]:
        return {
            "image_path": image_path,
            "product_name": None,
            "confidence_product": 0.0,
            "inference_time_ms": 0.0,
            "models_used": ["failed"],
            "error": error
        }

    async def cleanup(self) -> None:
        self.logger.info("Count Inference Engine cleanup completed")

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
