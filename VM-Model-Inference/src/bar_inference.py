# # # import asyncio
# # # import logging
# # # import time
# # # import os
# # # from pathlib import Path
# # # from typing import Dict, List, Optional, Any, Tuple
# # # import yaml

# # # import torch
# # # import torch.nn.functional as F
# # # import numpy as np
# # # from PIL import Image
# # # import torchvision.transforms as transforms
# # # import cv2
# # # from ultralytics import YOLO

# # # from config import ModelConfig
# # # from src.gpu_manager import GPUManager, ModelType


# # # class BarInference:
# # #     # Simple bar inference with dual predictions and fallback
    
# # #     def __init__(self, gpu_manager: GPUManager, model_config: ModelConfig):
# # #         self.gpu_manager = gpu_manager
# # #         self.model_config = model_config
# # #         self.logger = logging.getLogger("vm_inference.bar_inference")
        
# # #         # Load class definitions from bar-classes.yaml
# # #         bar_classes_path = model_config.bar_classes_path if model_config else "classes/bar-usecase/bar-classes.yaml"
# # #         self.product_classes = self._load_classes_from_yaml(bar_classes_path)
# # #         self.logger.info(f"Loaded bar classes from: {bar_classes_path}")
        
# # #         # Error directory
# # #         self.error_dir = Path("images/errors")
# # #         self.error_dir.mkdir(parents=True, exist_ok=True)
        
# # #         self.logger.info("Bar Inference Engine initialized")
    
# # #     async def predict_batch(self, image_paths: List[str], local_image_paths: List[Path]) -> List[Dict[str, Any]]:
# # #         # Process batch of images
# # #         self.logger.info(f"Processing {len(image_paths)} bar images")
        
# # #         # Get model (already loaded by batch processor)
# # #         bar_model = self.gpu_manager.loaded_models.get(ModelType.BAR)
        
# # #         results = []
# # #         failed_images = []
        
# # #         # Process each image
# # #         for img_path, local_path in zip(image_paths, local_image_paths):
# # #             try:
# # #                 prediction = await self._predict_single(img_path, local_path, bar_model)
# # #                 results.append(prediction)
# # #             except Exception as e:
# # #                 self.logger.error(f"Prediction failed for {img_path}: {e}")
# # #                 results.append(self._create_error_result(img_path, str(e)))
        
# # #         return results
    
# # #     async def _predict_single(self, image_path: str, local_path: Path, bar_model: Any) -> Dict[str, Any]:
# # #         # Predict on single image with segmentation preprocessing
# # #         start_time = time.time()
        
# # #         # Verify model and class mapping compatibility
# # #         if hasattr(bar_model, 'get_classifier'):
# # #             model_output_size = bar_model.get_classifier().out_features
# # #         elif hasattr(bar_model, 'fc'):
# # #             model_output_size = bar_model.fc.out_features
# # #         elif hasattr(bar_model, 'classifier'):
# # #             model_output_size = bar_model.classifier[-1].out_features
# # #         else:
# # #             model_output_size = len(self.product_classes)  # Fallback
        
# # #         if model_output_size != len(self.product_classes):
# # #             raise ValueError(f"Model output size ({model_output_size}) doesn't match class mapping size ({len(self.product_classes)})")
        
# # #         # Put model in evaluation mode
# # #         bar_model.eval()
        
# # #         # Get YOLO model for segmentation
# # #         yolo_model = self.gpu_manager.loaded_models.get(ModelType.BAR_YOLO)
# # #         if yolo_model is None:
# # #             loaded_models = list(self.gpu_manager.loaded_models.keys())
# # #             raise RuntimeError(f"YOLO segmentation model not loaded. Loaded models: {loaded_models}. Bar use case requires both ResNet and YOLO models.")
        
# # #         # Step 1: Segment the bottle first (outside torch.no_grad for scope)
# # #         bottle_entity, img_array = self._segment_bottle(local_path, yolo_model)
        
# # #         with torch.no_grad():
# # #             # Step 2: Extract segmented bottle or fallback to original
# # #             if bottle_entity is not None and img_array is not None:
# # #                 # Use segmented bottle for classification
# # #                 segmented_image = self._save_segmented_bottle(img_array, bottle_entity, local_path)
# # #                 if segmented_image is not None:
# # #                     # Convert numpy array to PIL Image
# # #                     image = Image.fromarray(segmented_image)
# # #                     self.logger.debug("Using segmented bottle for classification")
# # #                 else:
# # #                     # Fallback to original image if segmentation extraction failed
# # #                     image = Image.open(local_path)
# # #                     self.logger.warning("Segmentation extraction failed, using original image")
# # #             else:
# # #                 # Fallback to original image if segmentation failed
# # #                 image = Image.open(local_path)
# # #                 self.logger.warning("Bottle segmentation failed, using original image")
            
# # #             # Handle EXIF orientation
# # #             try:
# # #                 from PIL import ImageOps
# # #                 image = ImageOps.exif_transpose(image)
# # #             except:
# # #                 pass  # If EXIF handling fails, continue with original
            
# # #             image = image.convert('RGB')
            
# # #             # Step 1: Resize to 256 (maintaining aspect ratio)
# # #             # This matches DALI's fn.resize(images, size=256)
# # #             w, h = image.size
# # #             if h < w:
# # #                 new_h = 256
# # #                 new_w = int(256 * w / h)
# # #             else:
# # #                 new_w = 256
# # #                 new_h = int(256 * h / w)
# # #             image_resized = image.resize((new_w, new_h), Image.BILINEAR)
            
# # #             # Step 2: Center crop to 224x224
# # #             # This matches DALI's fn.crop(images, crop=(224, 224))
# # #             left = (new_w - 224) // 2
# # #             top = (new_h - 224) // 2
# # #             right = left + 224
# # #             bottom = top + 224
# # #             image_cropped = image_resized.crop((left, top, right, bottom))
            
# # #             # Step 3: Convert to tensor and normalize with ImageNet stats
# # #             # Convert to numpy array and scale to [0, 1]
# # #             image_array = np.array(image_cropped).astype(np.float32) / 255.0
# # #             # HWC -> CHW
# # #             image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
            
# # #             # Apply ImageNet normalization (mean and std in 0-255 range to match DALI)
# # #             # This exactly matches DALI's normalization scale
# # #             mean = torch.tensor([0.485 * 255, 0.456 * 255, 0.406 * 255]).view(1, 3, 1, 1) / 255.0
# # #             std = torch.tensor([0.229 * 255, 0.224 * 255, 0.225 * 255]).view(1, 3, 1, 1) / 255.0
# # #             image_tensor = (image_tensor - mean) / std
            
# # #             # Move to GPU
# # #             image_tensor = image_tensor.to(self.gpu_manager.get_device())
            
# # #             # Forward pass
# # #             outputs = bar_model(image_tensor)
# # #             # Handle different output formats
# # #             if isinstance(outputs, (list, tuple)):
# # #                 outputs = outputs[0]
            
# # #             # Apply softmax to get probabilities
# # #             probs = torch.softmax(outputs, dim=1)
            
# # #             confidence_value, class_index = torch.max(probs, dim=1)
# # #             product_conf = float(confidence_value.item())
# # #             class_idx = int(class_index.item())
# # #             product_name = self.product_classes[class_idx] if 0 <= class_idx < len(self.product_classes) else "Unknown"
            
# # #         # Determine models used
# # #         models_used = [Path(self.gpu_manager.model_paths[ModelType.BAR]).name]
# # #         if bottle_entity is not None:
# # #             models_used.append(Path(self.gpu_manager.model_paths[ModelType.BAR_YOLO]).name)
        
# # #         result = {
# # #             "image_path": image_path,
# # #             "product_name": product_name,
# # #             "confidence_product": product_conf,
# # #             "inference_time_ms": (time.time() - start_time) * 1000,
# # #             "models_used": models_used
# # #         }
        
# # #         # Add warning for low confidence
# # #         if product_conf < 0.5:
# # #             result["warning"] = "Low confidence - consider manual review"
        
# # #         return result
    
# # #     # Removed YOLO decoding and fallback logic; single classification only
    
# # #     # Removed fallback processing
    
# # #     def _create_error_result(self, image_path: str, error: str) -> Dict[str, Any]:
# # #         # Create error result
# # #         return {
# # #             "image_path": image_path,
# # #             "product_name": None,
# # #             "confidence_product": 0.0,
# # #             "inference_time_ms": 0.0,
# # #             "models_used": ["failed"],
# # #             "error": error
# # #         }
    
# # #     async def cleanup(self) -> None:
# # #         # Simple cleanup
# # #         self.logger.info("Bar Inference Engine cleanup completed")
    
# # #     def _segment_bottle(self, local_path: Path, yolo_model: Any) -> Tuple[Optional[Dict], Optional[np.ndarray]]:
# # #         """Segment bottle from image using YOLO model (adapted from inference.py)"""
# # #         try:
# # #             # Load image
# # #             image = Image.open(local_path).convert('RGB')
# # #             img_array = np.array(image)
            
# # #             # Get confidence threshold from config
# # #             confidence_threshold = getattr(self.model_config, 'yolo_confidence_threshold', 0.85)
            
# # #             # Run YOLO inference
# # #             with torch.no_grad():
# # #                 results = yolo_model(image, conf=confidence_threshold, device=self.gpu_manager.get_device())
# # #                 result = results[0]
            
# # #             # Process detections - ONLY take the BEST detection per image
# # #             if result.masks is not None and len(result.masks) > 0:
# # #                 boxes = result.boxes.xyxy.cpu().numpy()
# # #                 scores = result.boxes.conf.cpu().numpy()
# # #                 classes = result.boxes.cls.cpu().numpy().astype(int)
# # #                 masks = result.masks.data.cpu().numpy()
                
# # #                 # Find the detection with highest confidence
# # #                 best_idx = np.argmax(scores)
# # #                 best_score = scores[best_idx]
                
# # #                 # Only keep the best detection if it's high confidence
# # #                 if best_score >= confidence_threshold:
# # #                     h, w = img_array.shape[:2]
# # #                     mask_resized = cv2.resize(masks[best_idx], (w, h))
# # #                     mask_binary = (mask_resized > 0.5).astype(np.uint8)
                    
# # #                     # Additional quality check: mask should cover reasonable area
# # #                     mask_area = np.sum(mask_binary)
# # #                     total_area = h * w
# # #                     mask_ratio = mask_area / total_area
                    
# # #                     # Only accept masks that cover 1-70% of image (reasonable bottle size)
# # #                     if 0.01 <= mask_ratio <= 0.70:
# # #                         bottle_entity = {
# # #                             'type': "Alcohol Bottle",
# # #                             'confidence': best_score,
# # #                             'mask': mask_binary,
# # #                             'box': boxes[best_idx],
# # #                             'class': 'Alcohol Bottle'
# # #                         }
                        
# # #                         self.logger.debug(f"Segmentation successful: confidence={best_score:.3f}, area_ratio={mask_ratio:.3f}")
# # #                         return bottle_entity, img_array
            
# # #             self.logger.debug("Segmentation failed: no valid bottle detected")
# # #             return None, None
            
# # #         except Exception as e:
# # #             self.logger.error(f"Segmentation error: {e}")
# # #             return None, None
    
# # #     def _save_segmented_bottle(self, img_array: np.ndarray, entity: Dict, local_path: Path) -> Optional[np.ndarray]:
# # #         """Extract segmented bottle with white background (adapted from inference.py)"""
# # #         try:
# # #             # Create white background image (RGB)
# # #             h, w = img_array.shape[:2]
# # #             extracted = np.ones((h, w, 3), dtype=np.uint8) * 255  # White background
            
# # #             # Copy pixels where mask is true
# # #             mask = entity['mask']
# # #             extracted[mask == 1] = img_array[mask == 1]
            
# # #             # Crop to bounding box with padding
# # #             x1, y1, x2, y2 = entity['box'].astype(int)
# # #             padding = 20
# # #             x1, y1 = max(0, x1-padding), max(0, y1-padding)
# # #             x2, y2 = min(w, x2+padding), min(h, y2+padding)
            
# # #             # Crop the extracted image
# # #             cropped = extracted[y1:y2, x1:x2]
            
# # #             self.logger.debug(f"Bottle extracted: shape={cropped.shape}")
# # #             return cropped
            
# # #         except Exception as e:
# # #             self.logger.error(f"Error extracting segmented bottle: {e}")
# # #             return None
    
# # #     def _load_classes_from_yaml(self, yaml_path: str) -> List[str]:
# # #         # Load class names from YAML file
# # #         try:
# # #             yaml_file = Path(yaml_path)
# # #             if not yaml_file.exists():
# # #                 self.logger.error(f"Class file not found: {yaml_path}")
# # #                 return ["Unknown"]
            
# # #             with open(yaml_file, 'r') as f:
# # #                 data = yaml.safe_load(f)
            
# # #             # Extract class names in order
# # #             if 'names' in data:
# # #                 names = data['names']
# # #                 # Convert to list maintaining order by class ID
# # #                 class_list = []
# # #                 for i in range(len(names)):
# # #                     if i in names:
# # #                         class_list.append(names[i])
# # #                     else:
# # #                         class_list.append("Unknown")
                
# # #                 self.logger.info(f"Loaded {len(class_list)} classes from {yaml_path}")
# # #                 return class_list
# # #             else:
# # #                 self.logger.error(f"No 'names' section found in {yaml_path}")
# # #                 return ["Unknown"]
                
# # #         except Exception as e:
# # #             self.logger.error(f"Failed to load classes from {yaml_path}: {e}")
# # #             return ["Unknown"]
    


# # import asyncio
# # import logging
# # import time
# # import os
# # from pathlib import Path
# # from typing import Dict, List, Optional, Any, Tuple
# # import yaml

# # import torch
# # import torch.nn.functional as F
# # import numpy as np
# # from PIL import Image
# # import torchvision.transforms as transforms
# # import cv2
# # from ultralytics import YOLO

# # from config import ModelConfig, QRConfig
# # from src.gpu_manager import GPUManager, ModelType

# # # Import Roboflow inference SDK for QR code detection
# # INFERENCE_SDK_AVAILABLE = False
# # InferenceHTTPClient = None
# # try:
# #     from inference_sdk import InferenceHTTPClient
# #     INFERENCE_SDK_AVAILABLE = True
# # except ImportError:
# #     INFERENCE_SDK_AVAILABLE = False
# #     InferenceHTTPClient = None

# # # Import requests as fallback (if SDK unavailable)
# # try:
# #     import requests
# #     REQUESTS_AVAILABLE = True
# # except ImportError:
# #     REQUESTS_AVAILABLE = False

# # # Import pyzbar (optional - requires zbar system library)
# # PYZBAR_AVAILABLE = False
# # pyzbar_decode = None
# # try:
# #     from pyzbar.pyzbar import decode as pyzbar_decode
# #     PYZBAR_AVAILABLE = True
# # except (ImportError, OSError) as e:
# #     # OSError occurs when zbar shared library is not found
# #     # ImportError occurs when pyzbar package is not installed
# #     PYZBAR_AVAILABLE = False
# #     pyzbar_decode = None


# # class BarInference:
# #     # Simple bar inference with dual predictions and fallback

# #     def __init__(self, gpu_manager: GPUManager, model_config: ModelConfig):
# #         self.gpu_manager = gpu_manager
# #         self.model_config = model_config
# #         self.logger = logging.getLogger("vm_inference.bar_inference")

# #         # Load class definitions from bar-classes.yaml
# #         bar_classes_path = model_config.bar_classes_path if model_config else "classes/bar-usecase/bar-classes.yaml"
# #         self.product_classes = self._load_classes_from_yaml(bar_classes_path)
# #         self.logger.info(f"Loaded bar classes from: {bar_classes_path}")

# #         # Error directory
# #         self.error_dir = Path("images/errors")
# #         self.error_dir.mkdir(parents=True, exist_ok=True)

# #         # Preprocessing config (defaults mirror your script)
# #         self.IMG_SIZE = getattr(self.model_config, "img_size", 512)
# #         self.YOLO_CONF = getattr(self.model_config, "yolo_confidence_threshold", 0.85)
# #         self.CROP_PADDING = getattr(self.model_config, "crop_padding", 20)

# #         # Define the post-seg transforms (keep aspect ratio & white padding -> ToTensor -> Normalize)
# #         self.post_seg_transform = transforms.Compose([
# #             self.ResizeWithPadding(self.IMG_SIZE, fill_color=(255, 255, 255)),
# #             transforms.ToTensor(),
# #             transforms.Normalize(mean=[0.485, 0.456, 0.406],
# #                                  std=[0.229, 0.224, 0.225]),
# #         ])

# #         # Initialize QR detection config and client
# #         self.qr_config = None
# #         self.qr_client = None
# #         try:
# #             from config import get_config
# #             system_config = get_config()
# #             self.qr_config = system_config.qr
# #             if self.qr_config.enable_qr_detection:
# #                 if INFERENCE_SDK_AVAILABLE:
# #                     # Initialize Roboflow inference client
# #                     self.qr_client = InferenceHTTPClient(
# #                         api_url=self.qr_config.api_url,
# #                         api_key=self.qr_config.api_key
# #                     )
# #                     self.logger.info(f"QR detection enabled with inference-sdk (workspace: {self.qr_config.workspace}, workflow: {self.qr_config.workflow_id})")
# #                 elif REQUESTS_AVAILABLE:
# #                     self.logger.warning("QR detection enabled but inference-sdk not available, falling back to requests")
# #                 else:
# #                     self.logger.warning("QR detection enabled but neither inference-sdk nor requests available")
# #         except Exception as e:
# #             self.logger.warning(f"Failed to initialize QR detection: {e}")

# #         self.logger.info("Bar Inference Engine initialized")

# #     # -------------------------
# #     # Utilities (preprocessing)
# #     # -------------------------
# #     class ResizeWithPadding:
# #         """
# #         Keep aspect ratio, resize so longer side == target_size, then center-pad with white to target_size x target_size.
# #         """
# #         def __init__(self, target_size=512, fill_color=(255, 255, 255)):
# #             self.target_size = target_size
# #             self.fill_color = fill_color

# #         def __call__(self, img: Image.Image) -> Image.Image:
# #             w, h = img.size
# #             if w == 0 or h == 0:
# #                 # fallback
# #                 return Image.new("RGB", (self.target_size, self.target_size), self.fill_color)

# #             scale = self.target_size / max(w, h)
# #             new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
# #             img = img.resize((new_w, new_h), Image.BICUBIC)

# #             canvas = Image.new("RGB", (self.target_size, self.target_size), self.fill_color)
# #             left = (self.target_size - new_w) // 2
# #             top = (self.target_size - new_h) // 2
# #             canvas.paste(img, (left, top))
# #             return canvas

# #     # -------------------------
# #     # Public API
# #     # -------------------------
# #     async def predict_batch(self, image_paths: List[str], local_image_paths: List[Path]) -> List[Dict[str, Any]]:
# #         # Process batch of images
# #         self.logger.info(f"Processing {len(image_paths)} bar images")

# #         # Get model (already loaded by batch processor)
# #         bar_model = self.gpu_manager.loaded_models.get(ModelType.BAR)

# #         results = []
# #         failed_images = []

# #         # Process each image
# #         for img_path, local_path in zip(image_paths, local_image_paths):
# #             try:
# #                 prediction = await self._predict_single(img_path, local_path, bar_model)
# #                 results.append(prediction)
# #             except Exception as e:
# #                 self.logger.error(f"Prediction failed for {img_path}: {e}")
# #                 results.append(self._create_error_result(img_path, str(e)))

# #         return results

# #     async def _predict_single(self, image_path: str, local_path: Path, bar_model: Any) -> Dict[str, Any]:
# #         # Predict on single image with segmentation preprocessing
# #         start_time = time.time()

# #         # Verify model and class mapping compatibility
# #         if hasattr(bar_model, 'get_classifier'):
# #             model_output_size = bar_model.get_classifier().out_features
# #         elif hasattr(bar_model, 'fc'):
# #             model_output_size = bar_model.fc.out_features
# #         elif hasattr(bar_model, 'classifier'):
# #             model_output_size = bar_model.classifier[-1].out_features
# #         else:
# #             model_output_size = len(self.product_classes)  # Fallback

# #         if model_output_size != len(self.product_classes):
# #             raise ValueError(f"Model output size ({model_output_size}) doesn't match class mapping size ({len(self.product_classes)})")

# #         # Put model in evaluation mode
# #         bar_model.eval()

# #         # Step 0: Detect and decode QR code from original image (before YOLO)
# #         # Always set qr_code to empty string - never let QR detection block processing
# #         qr_code = ""
# #         if self.qr_config and self.qr_config.enable_qr_detection and REQUESTS_AVAILABLE:
# #             try:
# #                 original_image = Image.open(local_path).convert('RGB')
# #                 self.logger.info(f"Attempting QR detection for {local_path.name}")
# #                 detected_qr = await self._detect_and_decode_qr(local_path, original_image)
# #                 if detected_qr:
# #                     qr_code = detected_qr
# #                     self.logger.info(f"QR code detected: {qr_code[:50]}...")
# #                 else:
# #                     self.logger.info(f"No QR code detected for {local_path.name}, using empty string")
# #             except Exception as e:
# #                 # Never let QR detection errors stop processing
# #                 self.logger.warning(f"QR detection failed for {local_path.name}: {e}, continuing with empty QR code")
# #                 qr_code = ""  # Ensure empty string on any error
# #         elif self.qr_config and self.qr_config.enable_qr_detection:
# #             self.logger.warning("QR detection enabled but requests not available")
# #         else:
# #             self.logger.debug(f"QR detection skipped: config={self.qr_config is not None}, enabled={self.qr_config.enable_qr_detection if self.qr_config else False}, requests={REQUESTS_AVAILABLE}")

# #         # Get YOLO model for segmentation
# #         yolo_model = self.gpu_manager.loaded_models.get(ModelType.BAR_YOLO)
# #         if yolo_model is None:
# #             loaded_models = list(self.gpu_manager.loaded_models.keys())
# #             raise RuntimeError(f"YOLO segmentation model not loaded. Loaded models: {loaded_models}. Bar use case requires both ConvNeXt and YOLO models.")

# #         # Step 1: Segment the bottle first (using full original image)
# #         bottle_entity, img_array = self._segment_bottle(local_path, yolo_model)

# #         with torch.no_grad():
# #             # Step 2: Extract segmented bottle or fallback to original
# #             if bottle_entity is not None and img_array is not None:
# #                 # Use segmented bottle for classification; returns PIL Image
# #                 segmented_pil = self._save_segmented_bottle(img_array, bottle_entity, local_path)
# #                 if segmented_pil is not None:
# #                     image = segmented_pil
# #                     self.logger.debug("Using segmented bottle (PIL) for classification")
# #                 else:
# #                     image = Image.open(local_path)
# #                     self.logger.warning("Segmentation extraction failed, using original image")
# #             else:
# #                 image = Image.open(local_path)
# #                 self.logger.warning("Bottle segmentation failed, using original image")

# #             # Handle EXIF orientation
# #             try:
# #                 from PIL import ImageOps
# #                 image = ImageOps.exif_transpose(image)
# #             except Exception:
# #                 pass

# #             image = image.convert('RGB')

# #             # ---- NEW PREPROCESSING (from your prediction script) ----
# #             # Apply resize-with-padding -> ToTensor -> Normalize
# #             input_tensor = self.post_seg_transform(image).unsqueeze(0)

# #             # Move to GPU / device
# #             device = self.gpu_manager.get_device()
# #             input_tensor = input_tensor.to(device)

# #             # Forward pass
# #             outputs = bar_model(input_tensor)
# #             # Handle different output formats
# #             if isinstance(outputs, (list, tuple)):
# #                 outputs = outputs[0]

# #             # Apply softmax to get probabilities
# #             probs = torch.softmax(outputs, dim=1)

# #             confidence_value, class_index = torch.max(probs, dim=1)
# #             product_conf = float(confidence_value.item())
# #             class_idx = int(class_index.item())
# #             product_name = self.product_classes[class_idx] if 0 <= class_idx < len(self.product_classes) else "Unknown"

# #         # Determine models used
# #         models_used = [Path(self.gpu_manager.model_paths[ModelType.BAR]).name]
# #         if bottle_entity is not None:
# #             models_used.append(Path(self.gpu_manager.model_paths[ModelType.BAR_YOLO]).name)

# #         result = {
# #             "image_path": image_path,
# #             "product_name": product_name,
# #             "confidence_product": product_conf,
# #             "inference_time_ms": (time.time() - start_time) * 1000,
# #             "models_used": models_used,
# #             "qr_code": qr_code if qr_code else ""  # Add QR code to result (always string, never None)
# #         }

# #         # Add warning for low confidence
# #         if product_conf < 0.5:
# #             result["warning"] = "Low confidence - consider manual review"

# #         return result

# #     # -------------------------
# #     # Error helper
# #     # -------------------------
# #     def _create_error_result(self, image_path: str, error: str) -> Dict[str, Any]:
# #         # Create error result
# #         return {
# #             "image_path": image_path,
# #             "product_name": None,
# #             "confidence_product": 0.0,
# #             "inference_time_ms": 0.0,
# #             "models_used": ["failed"],
# #             "qr_code": "",
# #             "error": error
# #         }

# #     async def cleanup(self) -> None:
# #         # Simple cleanup
# #         self.logger.info("Bar Inference Engine cleanup completed")

# #     # -------------------------
# #     # Segmentation logic (kept but mask handling improved)
# #     # -------------------------
# #     def _segment_bottle(self, local_path: Path, yolo_model: Any) -> Tuple[Optional[Dict], Optional[np.ndarray]]:
# #         """Segment bottle from image using YOLO model (adapted from your prediction script)"""
# #         try:
# #             # Load image
# #             image = Image.open(local_path).convert('RGB')
# #             img_array = np.array(image)

# #             # Use configured confidence (fallback to default)
# #             confidence_threshold = getattr(self.model_config, 'yolo_confidence_threshold', self.YOLO_CONF)

# #             # Run YOLO inference (no grad)
# #             with torch.no_grad():
# #                 results = yolo_model(image, conf=confidence_threshold, device=self.gpu_manager.get_device())
# #                 if not results or results[0] is None:
# #                     self.logger.debug("YOLO returned no results")
# #                     return None, None
# #                 result = results[0]

# #             # Ensure masks exist
# #             if getattr(result, "masks", None) is None or getattr(result.masks, "data", None) is None or len(result.masks.data) == 0:
# #                 self.logger.debug("YOLO result contains no masks")
# #                 return None, None

# #             # Extract arrays
# #             masks = result.masks.data.cpu().numpy()  # (N, h, w) possibly
# #             boxes = result.boxes.xyxy.cpu().numpy() if getattr(result, "boxes", None) is not None else np.array([[0, 0, img_array.shape[1], img_array.shape[0]]])
# #             scores = result.boxes.conf.cpu().numpy() if getattr(result, "boxes", None) is not None else np.ones((masks.shape[0],), dtype=float)

# #             # Choose best detection by confidence
# #             best_idx = int(np.argmax(scores))
# #             best_score = float(scores[best_idx])

# #             if best_score < confidence_threshold:
# #                 self.logger.debug(f"Best detection below threshold: {best_score:.3f} < {confidence_threshold}")
# #                 return None, None

# #             h, w = img_array.shape[:2]
# #             # Resize mask to original image size using nearest to preserve binary regions
# #             best_mask = masks[best_idx]
# #             mask_resized = cv2.resize(best_mask, (w, h), interpolation=cv2.INTER_NEAREST)
# #             mask_binary = (mask_resized > 0.5).astype(np.uint8)

# #             # Quality check on mask area
# #             mask_area = int(np.sum(mask_binary))
# #             total_area = h * w
# #             mask_ratio = mask_area / total_area if total_area > 0 else 0.0

# #             if not (0.01 <= mask_ratio <= 0.70):
# #                 self.logger.debug(f"Mask area ratio out of bounds: {mask_ratio:.4f}")
# #                 return None, None

# #             bottle_entity = {
# #                 'type': "Alcohol Bottle",
# #                 'confidence': best_score,
# #                 'mask': mask_binary,
# #                 'box': boxes[best_idx],
# #                 'class': 'Alcohol Bottle'
# #             }

# #             self.logger.debug(f"Segmentation successful: confidence={best_score:.3f}, area_ratio={mask_ratio:.3f}")
# #             return bottle_entity, img_array

# #         except Exception as e:
# #             self.logger.error(f"Segmentation error: {e}")
# #             return None, None

# #     def _save_segmented_bottle(self, img_array: np.ndarray, entity: Dict, local_path: Path) -> Optional[Image.Image]:
# #         """Extract segmented bottle with white background and return a PIL Image (matches your script)"""
# #         try:
# #             h, w = img_array.shape[:2]
# #             extracted = np.ones((h, w, 3), dtype=np.uint8) * 255  # White background

# #             mask = entity['mask']
# #             # Ensure mask boolean indexing works
# #             if mask.shape[:2] != (h, w):
# #                 # If mask shape mismatches, resize with nearest
# #                 mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
# #                 mask = (mask > 0).astype(np.uint8)

# #             extracted[mask == 1] = img_array[mask == 1]

# #             # Crop to bounding box with padding
# #             x1, y1, x2, y2 = entity['box'].astype(int)
# #             padding = int(getattr(self.model_config, "crop_padding", self.CROP_PADDING))
# #             x1, y1 = max(0, x1 - padding), max(0, y1 - padding)
# #             x2, y2 = min(w, x2 + padding), min(h, y2 + padding)

# #             if x2 <= x1 or y2 <= y1:
# #                 # fallback to full masked image as PIL
# #                 return Image.fromarray(extracted)

# #             cropped = extracted[y1:y2, x1:x2]

# #             # Return PIL Image (RGB)
# #             return Image.fromarray(cropped)

# #         except Exception as e:
# #             self.logger.error(f"Error extracting segmented bottle: {e}")
# #             return None

# #     # -------------------------
# #     # YAML loader (unchanged behavior but kept here)
# #     # -------------------------
# #     def _load_classes_from_yaml(self, yaml_path: str) -> List[str]:
# #         # Load class names from YAML file
# #         try:
# #             yaml_file = Path(yaml_path)
# #             if not yaml_file.exists():
# #                 self.logger.error(f"Class file not found: {yaml_path}")
# #                 return ["Unknown"]

# #             with open(yaml_file, 'r') as f:
# #                 data = yaml.safe_load(f)

# #             # Extract class names in order
# #             if 'names' in data:
# #                 names = data['names']
# #                 # Convert to list maintaining order by class ID
# #                 # Support both list and dict formats
# #                 if isinstance(names, list):
# #                     class_list = names
# #                 elif isinstance(names, dict):
# #                     # order by numeric key
# #                     keys = sorted(names.keys(), key=lambda k: int(k))
# #                     class_list = [names[k] for k in keys]
# #                 else:
# #                     self.logger.error("Unexpected 'names' format in yaml")
# #                     return ["Unknown"]

# #                 self.logger.info(f"Loaded {len(class_list)} classes from {yaml_path}")
# #                 return class_list
# #             else:
# #                 self.logger.error(f"No 'names' section found in {yaml_path}")
# #                 return ["Unknown"]

# #         except Exception as e:
# #             self.logger.error(f"Failed to load classes from {yaml_path}: {e}")
# #             return ["Unknown"]

# #     # -------------------------
# #     # QR Code Detection & Decoding
# #     # -------------------------
# #     def _find_bbox_candidates(self, obj, found=None):
# #         """Recursively find bounding box candidates in API response"""
# #         if found is None:
# #             found = []
        
# #         if isinstance(obj, dict):
# #             if all(k in obj for k in ('x', 'y', 'width', 'height')):
# #                 found.append({'type': 'cxcywh', 'x': obj['x'], 'y': obj['y'], 
# #                              'w': obj['width'], 'h': obj['height'], 'src': obj})
# #             if 'bbox' in obj:
# #                 found.append({'type': 'bbox', 'bbox': obj['bbox'], 'src': obj})
# #             if all(k in obj for k in ('x1', 'y1', 'x2', 'y2')):
# #                 found.append({'type': 'xyxy', 'x1': obj['x1'], 'y1': obj['y1'], 
# #                              'x2': obj['x2'], 'y2': obj['y2'], 'src': obj})
# #             for v in obj.values():
# #                 self._find_bbox_candidates(v, found)
# #         elif isinstance(obj, list):
# #             for item in obj:
# #                 self._find_bbox_candidates(item, found)
        
# #         return found

# #     def _candidate_to_xyxy(self, cand, img_w=None, img_h=None):
# #         """Convert bbox candidate to xyxy format"""
# #         t = cand.get('type')
        
# #         if t == 'cxcywh':
# #             cx = float(cand['x'])
# #             cy = float(cand['y'])
# #             w = float(cand['w'])
# #             h = float(cand['h'])
# #             if img_w and img_h and (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
# #                 cx *= img_w
# #                 cy *= img_h
# #                 w *= img_w
# #                 h *= img_h
# #             x1 = cx - w/2
# #             y1 = cy - h/2
# #             x2 = cx + w/2
# #             y2 = cy + h/2
# #             return (x1, y1, x2, y2)
        
# #         if t == 'bbox':
# #             b = cand['bbox']
# #             if isinstance(b, dict) and all(k in b for k in ('xmin', 'ymin', 'xmax', 'ymax')):
# #                 xmin = float(b['xmin'])
# #                 ymin = float(b['ymin'])
# #                 xmax = float(b['xmax'])
# #                 ymax = float(b['ymax'])
# #                 if img_w and img_h and xmin <= 1 and ymin <= 1 and xmax <= 1 and ymax <= 1:
# #                     xmin *= img_w
# #                     xmax *= img_w
# #                     ymin *= img_h
# #                     ymax *= img_h
# #                 return (xmin, ymin, xmax, ymax)
# #             if isinstance(b, (list, tuple)) and len(b) == 4:
# #                 x1 = float(b[0])
# #                 y1 = float(b[1])
# #                 x2 = float(b[2])
# #                 y2 = float(b[3])
# #                 if img_w and img_h and x1 <= 1 and y1 <= 1 and x2 <= 1 and y2 <= 1:
# #                     x1 *= img_w
# #                     x2 *= img_w
# #                     y1 *= img_h
# #                     y2 *= img_h
# #                 return (x1, y1, x2, y2)
# #             if isinstance(b, dict) and all(k in b for k in ('x', 'y', 'width', 'height')):
# #                 return self._candidate_to_xyxy({
# #                     'type': 'cxcywh', 'x': b['x'], 'y': b['y'], 
# #                     'w': b['width'], 'h': b['height']
# #                 }, img_w, img_h)
        
# #         if t == 'xyxy':
# #             x1 = float(cand['x1'])
# #             y1 = float(cand['y1'])
# #             x2 = float(cand['x2'])
# #             y2 = float(cand['y2'])
# #             if img_w and img_h and x1 <= 1 and y1 <= 1 and x2 <= 1 and y2 <= 1:
# #                 x1 *= img_w
# #                 x2 *= img_w
# #                 y1 *= img_h
# #                 y2 *= img_h
# #             return (x1, y1, x2, y2)
        
# #         return None

# #     def _clamp_box(self, box, W, H, pad=8):
# #         """Clamp box coordinates with padding"""
# #         x1, y1, x2, y2 = box
# #         x1 = int(max(0, round(x1 - pad)))
# #         y1 = int(max(0, round(y1 - pad)))
# #         x2 = int(min(W, round(x2 + pad)))
# #         y2 = int(min(H, round(y2 + pad)))
# #         return x1, y1, x2, y2

# #     def _decode_opencv_from_bgr(self, bgr):
# #         """Decode QR using OpenCV"""
# #         try:
# #             qrd = cv2.QRCodeDetector()
# #             txt, pts, _ = qrd.detectAndDecode(bgr)
# #             return txt if txt else None
# #         except Exception:
# #             return None

# #     def _decode_pyzbar_from_rgb(self, rgb_arr):
# #         """Decode QR using pyzbar (optional fallback)"""
# #         if not PYZBAR_AVAILABLE or pyzbar_decode is None:
# #             return None
# #         try:
# #             decs = pyzbar_decode(rgb_arr)
# #             if decs:
# #                 return decs[0].data.decode('utf-8')
# #             return None
# #         except Exception:
# #             return None

# #     async def _detect_and_decode_qr(self, local_path: Path, image: Image.Image) -> Optional[str]:
# #         """Detect and decode QR code from image using Roboflow inference SDK.
# #         Returns None on any error - never raises exceptions."""
# #         if not self.qr_config or not self.qr_config.enable_qr_detection:
# #             self.logger.debug("QR detection skipped: config disabled")
# #             return None
        
# #         # Try SDK-based detection first
# #         if self.qr_client and INFERENCE_SDK_AVAILABLE:
# #             try:
# #                 start_time = time.time()
# #                 self.logger.info(f"Attempting QR detection with inference-sdk for {local_path.name}")
                
# #                 # Run Roboflow workflow using SDK
# #                 loop = asyncio.get_event_loop()
# #                 result = await loop.run_in_executor(
# #                     None,
# #                     lambda: self.qr_client.run_workflow(
# #                         workspace_name=self.qr_config.workspace,
# #                         workflow_id=self.qr_config.workflow_id,
# #                         images={"image": str(local_path)},
# #                         use_cache=True  # Cache workflow definition for 15 minutes
# #                     )
# #                 )
                
# #                 elapsed_ms = (time.time() - start_time) * 1000
# #                 self.logger.info(f"QR workflow completed in {elapsed_ms:.1f}ms")
                
# #                 # Extract decoded QR text from workflow result
# #                 # Roboflow workflow returns predictions in various formats
# #                 # Try to extract text from the result structure
# #                 decoded_text = self._extract_qr_text_from_result(result)
                
# #                 if decoded_text:
# #                     self.logger.info(f"QR code decoded via SDK: {decoded_text[:50]}...")
# #                     return decoded_text
# #                 else:
# #                     self.logger.debug("SDK workflow returned result but no QR text found")
# #                     # Fall through to fallback decoders
                    
# #             except Exception as e:
# #                 self.logger.warning(f"QR SDK detection failed for {local_path.name}: {e}, trying fallback")
# #                 # Fall through to fallback methods
        
# #         # Fallback: Try direct HTTP request (if SDK unavailable)
# #         if REQUESTS_AVAILABLE and not INFERENCE_SDK_AVAILABLE:
# #             try:
# #                 import requests
# #                 base_url = self.qr_config.api_url
# #                 api_url = f"{base_url}/workflows/{self.qr_config.workspace}/{self.qr_config.workflow_id}"
# #                 api_url_with_key = f"{api_url}?api_key={self.qr_config.api_key}"
                
# #                 def make_request():
# #                     with open(local_path, 'rb') as img_file:
# #                         files = {'image': (local_path.name, img_file, 'image/jpeg')}
# #                         return requests.post(api_url_with_key, files=files, timeout=30)
                
# #                 loop = asyncio.get_event_loop()
# #                 response = await loop.run_in_executor(None, make_request)
                
# #                 if response and response.status_code == 200:
# #                     rf_result = response.json()
# #                     decoded_text = self._extract_qr_text_from_result(rf_result)
# #                     if decoded_text:
# #                         self.logger.info(f"QR code decoded via HTTP fallback: {decoded_text[:50]}...")
# #                         return decoded_text
# #             except Exception as e:
# #                 self.logger.debug(f"QR HTTP fallback failed: {e}")
        
# #         # Final fallback: Try local OpenCV/pyzbar decoding on whole image
# #         try:
# #             self.logger.debug("Trying local QR decode on whole image")
# #             arr_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
# #             decoded = self._decode_opencv_from_bgr(arr_bgr)
# #             if not decoded and PYZBAR_AVAILABLE:
# #                 decoded = self._decode_pyzbar_from_rgb(np.array(image))
# #             if decoded:
# #                 self.logger.info(f"QR decoded locally: {decoded[:50]}...")
# #                 return decoded
# #         except Exception as e:
# #             self.logger.debug(f"Local QR decode failed: {e}")
        
# #         self.logger.debug(f"No QR code detected for {local_path.name}")
# #         return None
    
# #     def _extract_qr_text_from_result(self, result: Any) -> Optional[str]:
# #         """Extract decoded QR text from Roboflow workflow result.
# #         Handles various response formats from Roboflow workflows."""
# #         if not result:
# #             return None
        
# #         try:
# #             # Roboflow workflow results can have different structures
# #             # Try common patterns for QR code text extraction
            
# #             # Pattern 1: Direct text field
# #             if isinstance(result, dict):
# #                 # Check for direct 'text' or 'decoded_text' field
# #                 if 'text' in result:
# #                     text = result['text']
# #                     if text and isinstance(text, str) and text.strip():
# #                         return text.strip()
# #                 if 'decoded_text' in result:
# #                     text = result['decoded_text']
# #                     if text and isinstance(text, str) and text.strip():
# #                         return text.strip()
                
# #                 # Pattern 2: Predictions array with text
# #                 if 'predictions' in result:
# #                     predictions = result['predictions']
# #                     if isinstance(predictions, list) and predictions:
# #                         # Get first prediction with text
# #                         for pred in predictions:
# #                             if isinstance(pred, dict):
# #                                 if 'text' in pred:
# #                                     text = pred['text']
# #                                     if text and isinstance(text, str) and text.strip():
# #                                         return text.strip()
# #                                 if 'decoded_text' in pred:
# #                                     text = pred['decoded_text']
# #                                     if text and isinstance(text, str) and text.strip():
# #                                         return text.strip()
                
# #                 # Pattern 3: Nested workflow output
# #                 if 'output' in result:
# #                     return self._extract_qr_text_from_result(result['output'])
                
# #                 # Pattern 4: Check all string values that look like QR codes
# #                 # (fallback for unknown structure)
# #                 def find_text_recursive(obj, max_depth=3):
# #                     if max_depth <= 0:
# #                         return None
# #                     if isinstance(obj, str) and len(obj) > 5:  # Likely QR code
# #                         return obj
# #                     if isinstance(obj, dict):
# #                         for v in obj.values():
# #                             found = find_text_recursive(v, max_depth - 1)
# #                             if found:
# #                                 return found
# #                     if isinstance(obj, list):
# #                         for item in obj:
# #                             found = find_text_recursive(item, max_depth - 1)
# #                             if found:
# #                                 return found
# #                     return None
                
# #                 found_text = find_text_recursive(result)
# #                 if found_text:
# #                     return found_text.strip()
            
# #             # Pattern 5: String result directly
# #             if isinstance(result, str) and len(result) > 5:
# #                 return result.strip()
                
# #         except Exception as e:
# #             self.logger.debug(f"Error extracting QR text from result: {e}")
        
# #         return None


# import asyncio
# import logging
# import time
# import os
# from pathlib import Path
# from typing import Dict, List, Optional, Any, Tuple
# import yaml

# import torch
# import torch.nn.functional as F
# import numpy as np
# from PIL import Image
# import torchvision.transforms as transforms
# import cv2
# from ultralytics import YOLO

# from config import ModelConfig, QRConfig
# from src.gpu_manager import GPUManager, ModelType

# # Import Roboflow inference SDK for QR code detection
# INFERENCE_SDK_AVAILABLE = False
# InferenceHTTPClient = None
# try:
#     from inference_sdk import InferenceHTTPClient
#     INFERENCE_SDK_AVAILABLE = True
# except ImportError:
#     INFERENCE_SDK_AVAILABLE = False
#     InferenceHTTPClient = None

# # Import requests as fallback (if SDK unavailable)
# try:
#     import requests
#     REQUESTS_AVAILABLE = True
# except ImportError:
#     REQUESTS_AVAILABLE = False

# # Import pyzbar (optional - requires zbar system library)
# PYZBAR_AVAILABLE = False
# pyzbar_decode = None
# try:
#     from pyzbar.pyzbar import decode as pyzbar_decode
#     PYZBAR_AVAILABLE = True
# except (ImportError, OSError) as e:
#     PYZBAR_AVAILABLE = False
#     pyzbar_decode = None


# class BarInference:
#     # Simple bar inference with dual predictions and fallback

#     def __init__(self, gpu_manager: GPUManager, model_config: ModelConfig):
#         self.gpu_manager = gpu_manager
#         self.model_config = model_config
#         self.logger = logging.getLogger("vm_inference.bar_inference")

#         # Load class definitions from bar-classes.yaml
#         bar_classes_path = model_config.bar_classes_path if model_config else "classes/bar-usecase/bar-classes.yaml"
#         self.product_classes = self._load_classes_from_yaml(bar_classes_path)
#         self.logger.info(f"Loaded bar classes from: {bar_classes_path}")

#         # Error directory
#         self.error_dir = Path("images/errors")
#         self.error_dir.mkdir(parents=True, exist_ok=True)

#         # Preprocessing config
#         self.IMG_SIZE = getattr(self.model_config, "img_size", 512)
#         self.YOLO_CONF = getattr(self.model_config, "yolo_confidence_threshold", 0.85)
#         self.CROP_PADDING = getattr(self.model_config, "crop_padding", 20)

#         # Define the post-seg transforms (keep aspect ratio & white padding -> ToTensor -> Normalize)
#         self.post_seg_transform = transforms.Compose([
#             self.ResizeWithPadding(self.IMG_SIZE, fill_color=(255, 255, 255)),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                                  std=[0.229, 0.224, 0.225]),
#         ])

#         # Initialize QR detection config and client
#         self.qr_config = None
#         self.qr_client = None
#         try:
#             from config import get_config
#             system_config = get_config()
#             self.qr_config = system_config.qr
#             if self.qr_config.enable_qr_detection:
#                 if INFERENCE_SDK_AVAILABLE:
#                     # Initialize Roboflow inference client
#                     self.qr_client = InferenceHTTPClient(
#                         api_url=self.qr_config.api_url,
#                         api_key=self.qr_config.api_key
#                     )
#                     self.logger.info(
#                         f"QR detection enabled with inference-sdk (workspace: {self.qr_config.workspace}, "
#                         f"workflow: {self.qr_config.workflow_id})"
#                     )
#                 elif REQUESTS_AVAILABLE:
#                     self.logger.warning("QR detection enabled but inference-sdk not available, falling back to requests")
#                 else:
#                     self.logger.warning("QR detection enabled but neither inference-sdk nor requests available")
#         except Exception as e:
#             self.logger.warning(f"Failed to initialize QR detection: {e}")

#         self.logger.info("Bar Inference Engine initialized")

#     # -------------------------
#     # Utilities (preprocessing)
#     # -------------------------
#     class ResizeWithPadding:
#         """
#         Keep aspect ratio, resize so longer side == target_size, then center-pad with white to target_size x target_size.
#         """
#         def __init__(self, target_size=512, fill_color=(255, 255, 255)):
#             self.target_size = target_size
#             self.fill_color = fill_color

#         def __call__(self, img: Image.Image) -> Image.Image:
#             w, h = img.size
#             if w == 0 or h == 0:
#                 return Image.new("RGB", (self.target_size, self.target_size), self.fill_color)

#             scale = self.target_size / max(w, h)
#             new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
#             img = img.resize((new_w, new_h), Image.BICUBIC)

#             canvas = Image.new("RGB", (self.target_size, self.target_size), self.fill_color)
#             left = (self.target_size - new_w) // 2
#             top = (self.target_size - new_h) // 2
#             canvas.paste(img, (left, top))
#             return canvas

#     # -------------------------
#     # Public API
#     # -------------------------
#     async def predict_batch(self, image_paths: List[str], local_image_paths: List[Path]) -> List[Dict[str, Any]]:
#         self.logger.info(f"Processing {len(image_paths)} bar images")

#         bar_model = self.gpu_manager.loaded_models.get(ModelType.BAR)

#         results = []

#         for img_path, local_path in zip(image_paths, local_image_paths):
#             try:
#                 prediction = await self._predict_single(img_path, local_path, bar_model)
#                 results.append(prediction)
#             except Exception as e:
#                 self.logger.error(f"Prediction failed for {img_path}: {e}")
#                 results.append(self._create_error_result(img_path, str(e)))

#         return results

#     async def _predict_single(self, image_path: str, local_path: Path, bar_model: Any) -> Dict[str, Any]:
#         start_time = time.time()

#         # Verify model and class mapping compatibility
#         if hasattr(bar_model, 'get_classifier'):
#             model_output_size = bar_model.get_classifier().out_features
#         elif hasattr(bar_model, 'fc'):
#             model_output_size = bar_model.fc.out_features
#         elif hasattr(bar_model, 'classifier'):
#             model_output_size = bar_model.classifier[-1].out_features
#         else:
#             model_output_size = len(self.product_classes)

#         if model_output_size != len(self.product_classes):
#             raise ValueError(
#                 f"Model output size ({model_output_size}) doesn't match class mapping size ({len(self.product_classes)})"
#             )

#         bar_model.eval()

#         # -------- QR detection (before YOLO)  --------
#         qr_code = ""
#         if self.qr_config and self.qr_config.enable_qr_detection:
#             try:
#                 original_image = Image.open(local_path).convert('RGB')
#                 self.logger.info(f"Attempting QR detection for {local_path.name}")
#                 detected_qr = await self._detect_and_decode_qr(local_path, original_image)
#                 if detected_qr:
#                     qr_code = detected_qr
#                     self.logger.info(f"QR code detected: {qr_code[:50]}...")
#                 else:
#                     self.logger.info(f"No QR code detected for {local_path.name}, using empty string")
#             except Exception as e:
#                 self.logger.warning(f"QR detection failed for {local_path.name}: {e}, continuing with empty QR code")
#                 qr_code = ""
#         else:
#             self.logger.debug(
#                 f"QR detection skipped: config={self.qr_config is not None}, "
#                 f"enabled={self.qr_config.enable_qr_detection if self.qr_config else False}"
#             )

#         # -------- Bottle segmentation + classification --------
#         yolo_model = self.gpu_manager.loaded_models.get(ModelType.BAR_YOLO)
#         if yolo_model is None:
#             loaded_models = list(self.gpu_manager.loaded_models.keys())
#             raise RuntimeError(
#                 f"YOLO segmentation model not loaded. Loaded models: {loaded_models}. "
#                 f"Bar use case requires both ConvNeXt and YOLO models."
#             )

#         bottle_entity, img_array = self._segment_bottle(local_path, yolo_model)

#         with torch.no_grad():
#             if bottle_entity is not None and img_array is not None:
#                 segmented_pil = self._save_segmented_bottle(img_array, bottle_entity, local_path)
#                 if segmented_pil is not None:
#                     image = segmented_pil
#                     self.logger.debug("Using segmented bottle (PIL) for classification")
#                 else:
#                     image = Image.open(local_path)
#                     self.logger.warning("Segmentation extraction failed, using original image")
#             else:
#                 image = Image.open(local_path)
#                 self.logger.warning("Bottle segmentation failed, using original image")

#             try:
#                 from PIL import ImageOps
#                 image = ImageOps.exif_transpose(image)
#             except Exception:
#                 pass

#             image = image.convert('RGB')

#             input_tensor = self.post_seg_transform(image).unsqueeze(0)

#             device = self.gpu_manager.get_device()
#             input_tensor = input_tensor.to(device)

#             outputs = bar_model(input_tensor)
#             if isinstance(outputs, (list, tuple)):
#                 outputs = outputs[0]

#             probs = torch.softmax(outputs, dim=1)

#             confidence_value, class_index = torch.max(probs, dim=1)
#             product_conf = float(confidence_value.item())
#             class_idx = int(class_index.item())
#             product_name = self.product_classes[class_idx] if 0 <= class_idx < len(self.product_classes) else "Unknown"

#         models_used = [Path(self.gpu_manager.model_paths[ModelType.BAR]).name]
#         if bottle_entity is not None:
#             models_used.append(Path(self.gpu_manager.model_paths[ModelType.BAR_YOLO]).name)

#         result = {
#             "image_path": image_path,
#             "product_name": product_name,
#             "confidence_product": product_conf,
#             "inference_time_ms": (time.time() - start_time) * 1000,
#             "models_used": models_used,
#             "qr_code": qr_code if qr_code else ""
#         }

#         if product_conf < 0.5:
#             result["warning"] = "Low confidence - consider manual review"

#         return result

#     # -------------------------
#     # Error helper
#     # -------------------------
#     def _create_error_result(self, image_path: str, error: str) -> Dict[str, Any]:
#         return {
#             "image_path": image_path,
#             "product_name": None,
#             "confidence_product": 0.0,
#             "inference_time_ms": 0.0,
#             "models_used": ["failed"],
#             "qr_code": "",
#             "error": error
#         }

#     async def cleanup(self) -> None:
#         self.logger.info("Bar Inference Engine cleanup completed")

#     # -------------------------
#     # Segmentation logic
#     # -------------------------
#     def _segment_bottle(self, local_path: Path, yolo_model: Any) -> Tuple[Optional[Dict], Optional[np.ndarray]]:
#         try:
#             image = Image.open(local_path).convert('RGB')
#             img_array = np.array(image)

#             confidence_threshold = getattr(self.model_config, 'yolo_confidence_threshold', self.YOLO_CONF)

#             with torch.no_grad():
#                 results = yolo_model(image, conf=confidence_threshold, device=self.gpu_manager.get_device())
#                 if not results or results[0] is None:
#                     self.logger.debug("YOLO returned no results")
#                     return None, None
#                 result = results[0]

#             if getattr(result, "masks", None) is None or getattr(result.masks, "data", None) is None or len(result.masks.data) == 0:
#                 self.logger.debug("YOLO result contains no masks")
#                 return None, None

#             masks = result.masks.data.cpu().numpy()
#             boxes = result.boxes.xyxy.cpu().numpy() if getattr(result, "boxes", None) is not None else np.array(
#                 [[0, 0, img_array.shape[1], img_array.shape[0]]])
#             scores = result.boxes.conf.cpu().numpy() if getattr(result, "boxes", None) is not None else np.ones(
#                 (masks.shape[0],), dtype=float)

#             best_idx = int(np.argmax(scores))
#             best_score = float(scores[best_idx])

#             if best_score < confidence_threshold:
#                 self.logger.debug(f"Best detection below threshold: {best_score:.3f} < {confidence_threshold}")
#                 return None, None

#             h, w = img_array.shape[:2]
#             best_mask = masks[best_idx]
#             mask_resized = cv2.resize(best_mask, (w, h), interpolation=cv2.INTER_NEAREST)
#             mask_binary = (mask_resized > 0.5).astype(np.uint8)

#             mask_area = int(np.sum(mask_binary))
#             total_area = h * w
#             mask_ratio = mask_area / total_area if total_area > 0 else 0.0

#             if not (0.01 <= mask_ratio <= 0.70):
#                 self.logger.debug(f"Mask area ratio out of bounds: {mask_ratio:.4f}")
#                 return None, None

#             bottle_entity = {
#                 'type': "Alcohol Bottle",
#                 'confidence': best_score,
#                 'mask': mask_binary,
#                 'box': boxes[best_idx],
#                 'class': 'Alcohol Bottle'
#             }

#             self.logger.debug(f"Segmentation successful: confidence={best_score:.3f}, area_ratio={mask_ratio:.3f}")
#             return bottle_entity, img_array

#         except Exception as e:
#             self.logger.error(f"Segmentation error: {e}")
#             return None, None

#     def _save_segmented_bottle(self, img_array: np.ndarray, entity: Dict, local_path: Path) -> Optional[Image.Image]:
#         try:
#             h, w = img_array.shape[:2]
#             extracted = np.ones((h, w, 3), dtype=np.uint8) * 255

#             mask = entity['mask']
#             if mask.shape[:2] != (h, w):
#                 mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
#                 mask = (mask > 0).astype(np.uint8)

#             extracted[mask == 1] = img_array[mask == 1]

#             x1, y1, x2, y2 = entity['box'].astype(int)
#             padding = int(getattr(self.model_config, "crop_padding", self.CROP_PADDING))
#             x1, y1 = max(0, x1 - padding), max(0, y1 - padding)
#             x2, y2 = min(w, x2 + padding), min(h, y2 + padding)

#             if x2 <= x1 or y2 <= y1:
#                 return Image.fromarray(extracted)

#             cropped = extracted[y1:y2, x1:x2]
#             return Image.fromarray(cropped)

#         except Exception as e:
#             self.logger.error(f"Error extracting segmented bottle: {e}")
#             return None

#     # -------------------------
#     # YAML loader
#     # -------------------------
#     def _load_classes_from_yaml(self, yaml_path: str) -> List[str]:
#         try:
#             yaml_file = Path(yaml_path)
#             if not yaml_file.exists():
#                 self.logger.error(f"Class file not found: {yaml_path}")
#                 return ["Unknown"]

#             with open(yaml_file, 'r') as f:
#                 data = yaml.safe_load(f)

#             if 'names' in data:
#                 names = data['names']
#                 if isinstance(names, list):
#                     class_list = names
#                 elif isinstance(names, dict):
#                     keys = sorted(names.keys(), key=lambda k: int(k))
#                     class_list = [names[k] for k in keys]
#                 else:
#                     self.logger.error("Unexpected 'names' format in yaml")
#                     return ["Unknown"]

#                 self.logger.info(f"Loaded {len(class_list)} classes from {yaml_path}")
#                 return class_list
#             else:
#                 self.logger.error(f"No 'names' section found in {yaml_path}")
#                 return ["Unknown"]

#         except Exception as e:
#             self.logger.error(f"Failed to load classes from {yaml_path}: {e}")
#             return ["Unknown"]

#     # -------------------------
#     # QR Code Detection & Decoding
#     # -------------------------
#     def _find_bbox_candidates(self, obj, found=None):
#         """Recursively find bounding box candidates in API response"""
#         if found is None:
#             found = []

#         if isinstance(obj, dict):
#             if all(k in obj for k in ('x', 'y', 'width', 'height')):
#                 found.append({'type': 'cxcywh', 'x': obj['x'], 'y': obj['y'],
#                               'w': obj['width'], 'h': obj['height'], 'src': obj})
#             if 'bbox' in obj:
#                 found.append({'type': 'bbox', 'bbox': obj['bbox'], 'src': obj})
#             if all(k in obj for k in ('x1', 'y1', 'x2', 'y2')):
#                 found.append({'type': 'xyxy', 'x1': obj['x1'], 'y1': obj['y1'],
#                               'x2': obj['x2'], 'y2': obj['y2'], 'src': obj})
#             for v in obj.values():
#                 self._find_bbox_candidates(v, found)
#         elif isinstance(obj, list):
#             for item in obj:
#                 self._find_bbox_candidates(item, found)

#         return found

#     def _candidate_to_xyxy(self, cand, img_w=None, img_h=None):
#         """Convert bbox candidate to xyxy format"""
#         t = cand.get('type')

#         if t == 'cxcywh':
#             cx = float(cand['x'])
#             cy = float(cand['y'])
#             w = float(cand['w'])
#             h = float(cand['h'])
#             if img_w and img_h and (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
#                 cx *= img_w
#                 cy *= img_h
#                 w *= img_w
#                 h *= img_h
#             x1 = cx - w / 2
#             y1 = cy - h / 2
#             x2 = cx + w / 2
#             y2 = cy + h / 2
#             return (x1, y1, x2, y2)

#         if t == 'bbox':
#             b = cand['bbox']
#             if isinstance(b, dict) and all(k in b for k in ('xmin', 'ymin', 'xmax', 'ymax')):
#                 xmin = float(b['xmin'])
#                 ymin = float(b['ymin'])
#                 xmax = float(b['xmax'])
#                 ymax = float(b['ymax'])
#                 if img_w and img_h and xmin <= 1 and ymin <= 1 and xmax <= 1 and ymax <= 1:
#                     xmin *= img_w
#                     xmax *= img_w
#                     ymin *= img_h
#                     ymax *= img_h
#                 return (xmin, ymin, xmax, ymax)
#             if isinstance(b, (list, tuple)) and len(b) == 4:
#                 x1 = float(b[0])
#                 y1 = float(b[1])
#                 x2 = float(b[2])
#                 y2 = float(b[3])
#                 if img_w and img_h and x1 <= 1 and y1 <= 1 and x2 <= 1 and y2 <= 1:
#                     x1 *= img_w
#                     x2 *= img_w
#                     y1 *= img_h
#                     y2 *= img_h
#                 return (x1, y1, x2, y2)
#             if isinstance(b, dict) and all(k in b for k in ('x', 'y', 'width', 'height')):
#                 return self._candidate_to_xyxy({
#                     'type': 'cxcywh', 'x': b['x'], 'y': b['y'],
#                     'w': b['width'], 'h': b['height']
#                 }, img_w, img_h)

#         if t == 'xyxy':
#             x1 = float(cand['x1'])
#             y1 = float(cand['y1'])
#             x2 = float(cand['x2'])
#             y2 = float(cand['y2'])
#             if img_w and img_h and x1 <= 1 and y1 <= 1 and x2 <= 1 and y2 <= 1:
#                 x1 *= img_w
#                 x2 *= img_w
#                 y1 *= img_h
#                 y2 *= img_h
#             return (x1, y1, x2, y2)

#         return None

#     def _clamp_box(self, box, W, H, pad=8):
#         """Clamp box coordinates with padding"""
#         x1, y1, x2, y2 = box
#         x1 = int(max(0, round(x1 - pad)))
#         y1 = int(max(0, round(y1 - pad)))
#         x2 = int(min(W, round(x2 + pad)))
#         y2 = int(min(H, round(y2 + pad)))
#         return x1, y1, x2, y2

#     def _decode_opencv_from_bgr(self, bgr):
#         """Decode QR using OpenCV"""
#         try:
#             qrd = cv2.QRCodeDetector()
#             txt, pts, _ = qrd.detectAndDecode(bgr)
#             return txt if txt else None
#         except Exception:
#             return None

#     def _decode_pyzbar_from_rgb(self, rgb_arr):
#         """Decode QR using pyzbar (optional fallback)"""
#         if not PYZBAR_AVAILABLE or pyzbar_decode is None:
#             return None
#         try:
#             decs = pyzbar_decode(rgb_arr)
#             if decs:
#                 return decs[0].data.decode('utf-8')
#             return None
#         except Exception:
#             return None

#     async def _detect_and_decode_qr(self, local_path: Path, image: Image.Image) -> Optional[str]:
#         """
#         Detect and decode QR code from image using Roboflow workflow +
#         local OpenCV/pyzbar. Never raises; returns None on failure.
#         """
#         if not self.qr_config or not self.qr_config.enable_qr_detection:
#             self.logger.debug("QR detection skipped: config disabled")
#             return None

#         W, H = image.size

#         # ------------ 1) SDK-based detection ------------
#         if self.qr_client and INFERENCE_SDK_AVAILABLE:
#             try:
#                 start_time = time.time()
#                 self.logger.info(f"Attempting QR detection with inference-sdk for {local_path.name}")

#                 loop = asyncio.get_event_loop()
#                 result = await loop.run_in_executor(
#                     None,
#                     lambda: self.qr_client.run_workflow(
#                         workspace_name=self.qr_config.workspace,
#                         workflow_id=self.qr_config.workflow_id,
#                         images={"image": str(local_path)},
#                         use_cache=True
#                     )
#                 )

#                 elapsed_ms = (time.time() - start_time) * 1000
#                 self.logger.info(f"QR workflow completed in {elapsed_ms:.1f}ms")
#                 self.logger.debug(f"QR workflow raw result (trimmed): {str(result)[:800]}")

#                 # 1a) if workflow already returns decoded text
#                 decoded_text = self._extract_qr_text_from_result(result)
#                 if decoded_text:
#                     self.logger.info(f"QR code decoded via SDK text: {decoded_text[:50]}...")
#                     return decoded_text

#                 # 1b) otherwise, use bounding boxes from result and decode locally
#                 try:
#                     candidates = self._find_bbox_candidates(result)
#                     self.logger.debug(f"QR workflow bbox candidates: {len(candidates)} found")

#                     for cand in candidates:
#                         box_xyxy = self._candidate_to_xyxy(cand, img_w=W, img_h=H)
#                         if not box_xyxy:
#                             continue

#                         x1, y1, x2, y2 = self._clamp_box(box_xyxy, W, H, pad=8)
#                         if x2 <= x1 or y2 <= y1:
#                             continue

#                         crop = image.crop((x1, y1, x2, y2))

#                         crop_small = crop
#                         if crop_small.width < 200 or crop_small.height < 200:
#                             crop_small = crop_small.resize(
#                                 (crop_small.width * 3, crop_small.height * 3),
#                                 Image.NEAREST
#                             )

#                         crop_bgr = cv2.cvtColor(np.array(crop_small), cv2.COLOR_RGB2BGR)
#                         decoded = self._decode_opencv_from_bgr(crop_bgr)

#                         if not decoded and PYZBAR_AVAILABLE:
#                             decoded = self._decode_pyzbar_from_rgb(np.array(crop))

#                         if decoded:
#                             self.logger.info(
#                                 f"QR decoded from cropped bbox ({x1},{y1},{x2},{y2}): {decoded[:50]}..."
#                             )
#                             return decoded
#                 except Exception as e:
#                     self.logger.debug(f"QR bbox-based decode failed: {e}")

#             except Exception as e:
#                 self.logger.warning(f"QR SDK detection failed for {local_path.name}: {e}, trying fallback")

#         # ------------ 2) HTTP fallback (only if SDK unavailable) ------------
#         if REQUESTS_AVAILABLE and not INFERENCE_SDK_AVAILABLE:
#             try:
#                 import requests
#                 base_url = self.qr_config.api_url
#                 api_url = f"{base_url}/workflows/{self.qr_config.workspace}/{self.qr_config.workflow_id}"
#                 api_url_with_key = f"{api_url}?api_key={self.qr_config.api_key}"

#                 def make_request():
#                     with open(local_path, 'rb') as img_file:
#                         # Roboflow expects the field name "file"
#                         files = {'file': (local_path.name, img_file, 'image/jpeg')}
#                         return requests.post(api_url_with_key, files=files, timeout=30)

#                 loop = asyncio.get_event_loop()
#                 response = await loop.run_in_executor(None, make_request)

#                 if not response:
#                     self.logger.warning("QR HTTP fallback: no response object")
#                 elif response.status_code != 200:
#                     self.logger.warning(
#                         f"QR HTTP fallback failed: status={response.status_code}, "
#                         f"body={response.text[:500]}"
#                     )
#                 else:
#                     rf_result = response.json()
#                     self.logger.debug(f"QR HTTP raw result (trimmed): {str(rf_result)[:800]}")

#                     decoded_text = self._extract_qr_text_from_result(rf_result)
#                     if decoded_text:
#                         self.logger.info(f"QR code decoded via HTTP fallback: {decoded_text[:50]}...")
#                         return decoded_text

#                     # (Optional: you could also reuse the bbox→crop→decode logic here)

#             except Exception as e:
#                 self.logger.debug(f"QR HTTP fallback failed: {e}")

#         # ------------ 3) Local whole-image fallback ------------
#         try:
#             self.logger.debug("Trying local QR decode on whole image")
#             arr_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
#             decoded = self._decode_opencv_from_bgr(arr_bgr)
#             if not decoded and PYZBAR_AVAILABLE:
#                 decoded = self._decode_pyzbar_from_rgb(np.array(image))
#             if decoded:
#                 self.logger.info(f"QR decoded locally from full image: {decoded[:50]}...")
#                 return decoded
#         except Exception as e:
#             self.logger.debug(f"Local QR decode failed: {e}")

#         self.logger.info(f"No QR code detected for {local_path.name}, returning None")
#         return None

#     def _extract_qr_text_from_result(self, result: Any) -> Optional[str]:
#         """Extract decoded QR text from Roboflow workflow result."""
#         if not result:
#             return None

#         try:
#             if isinstance(result, dict):
#                 # Direct text / decoded_text
#                 if 'text' in result and isinstance(result['text'], str) and result['text'].strip():
#                     return result['text'].strip()
#                 if 'decoded_text' in result and isinstance(result['decoded_text'], str) and result['decoded_text'].strip():
#                     return result['decoded_text'].strip()

#                 # Predictions list
#                 if 'predictions' in result:
#                     preds = result['predictions']
#                     if isinstance(preds, list):
#                         for pred in preds:
#                             if not isinstance(pred, dict):
#                                 continue
#                             if 'text' in pred and isinstance(pred['text'], str) and pred['text'].strip():
#                                 return pred['text'].strip()
#                             if 'decoded_text' in pred and isinstance(pred['decoded_text'], str) and pred['decoded_text'].strip():
#                                 return pred['decoded_text'].strip()

#                 # Nested 'output'
#                 if 'output' in result:
#                     nested = self._extract_qr_text_from_result(result['output'])
#                     if nested:
#                         return nested

#                 # Fallback: scan for any string-ish value
#                 def find_text_recursive(obj, max_depth=3):
#                     if max_depth <= 0:
#                         return None
#                     if isinstance(obj, str) and len(obj) > 5:
#                         return obj
#                     if isinstance(obj, dict):
#                         for v in obj.values():
#                             found = find_text_recursive(v, max_depth - 1)
#                             if found:
#                                 return found
#                     if isinstance(obj, list):
#                         for item in obj:
#                             found = find_text_recursive(item, max_depth - 1)
#                             if found:
#                                 return found
#                     return None

#                 found_text = find_text_recursive(result)
#                 if found_text:
#                     return found_text.strip()

#             if isinstance(result, str) and len(result) > 5:
#                 return result.strip()

#         except Exception as e:
#             self.logger.debug(f"Error extracting QR text from result: {e}")

#         return None




import asyncio
import logging
import time
import os
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import json
import yaml

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import cv2
from ultralytics import YOLO

from config import ModelConfig, QRConfig
from src.gpu_manager import GPUManager, ModelType

# Import Roboflow inference SDK for QR code detection
INFERENCE_SDK_AVAILABLE = False
InferenceHTTPClient = None
try:
    from inference_sdk import InferenceHTTPClient
    INFERENCE_SDK_AVAILABLE = True
except ImportError:
    INFERENCE_SDK_AVAILABLE = False
    InferenceHTTPClient = None

# Import requests as fallback (if SDK unavailable)
try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

# Import pyzbar (optional - requires zbar system library)
PYZBAR_AVAILABLE = False
pyzbar_decode = None
try:
    from pyzbar.pyzbar import decode as pyzbar_decode
    PYZBAR_AVAILABLE = True
except (ImportError, OSError):
    PYZBAR_AVAILABLE = False
    pyzbar_decode = None


class BarInference:
    # Simple bar inference with dual predictions and fallback

    def __init__(self, gpu_manager: GPUManager, model_config: ModelConfig):
        self.gpu_manager = gpu_manager
        self.model_config = model_config
        self.logger = logging.getLogger("vm_inference.bar_inference")
        # make sure we see our debug logs
        self.logger.setLevel(logging.DEBUG)

        # Load class definitions from bar-classes.yaml
        bar_classes_path = model_config.bar_classes_path if model_config else "classes/bar-usecase/bar-classes.yaml"
        self.product_classes = self._load_classes_from_yaml(bar_classes_path)
        self.logger.info(f"Loaded bar classes from: {bar_classes_path}")

        # Error directory
        self.error_dir = Path("images/errors")
        self.error_dir.mkdir(parents=True, exist_ok=True)

        # Preprocessing config
        self.IMG_SIZE = getattr(self.model_config, "img_size", 512)
        self.YOLO_CONF = getattr(self.model_config, "yolo_confidence_threshold", 0.85)
        self.CROP_PADDING = getattr(self.model_config, "crop_padding", 20)

        # Post-seg transforms
        self.post_seg_transform = transforms.Compose([
            self.ResizeWithPadding(self.IMG_SIZE, fill_color=(255, 255, 255)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        # Initialize QR detection config and client
        self.qr_config: Optional[QRConfig] = None
        self.qr_client: Optional[InferenceHTTPClient] = None
        try:
            from config import get_config
            system_config = get_config()
            self.qr_config = system_config.qr
            if self.qr_config.enable_qr_detection:
                if INFERENCE_SDK_AVAILABLE:
                    self.qr_client = InferenceHTTPClient(
                        api_url=self.qr_config.api_url,
                        api_key=self.qr_config.api_key
                    )
                    self.logger.info(
                        f"QR detection enabled with inference-sdk "
                        f"(workspace: {self.qr_config.workspace}, workflow: {self.qr_config.workflow_id})"
                    )
                elif REQUESTS_AVAILABLE:
                    self.logger.warning("QR detection enabled but inference-sdk not available, falling back to requests")
                else:
                    self.logger.warning("QR detection enabled but neither inference-sdk nor requests available")
        except Exception as e:
            self.logger.warning(f"Failed to initialize QR detection: {e}")

        self.logger.info("Bar Inference Engine initialized")

    # -------------------------
    # Utilities (preprocessing)
    # -------------------------
    class ResizeWithPadding:
        """
        Keep aspect ratio, resize so longer side == target_size, then center-pad with white to target_size x target_size.
        """
        def __init__(self, target_size=512, fill_color=(255, 255, 255)):
            self.target_size = target_size
            self.fill_color = fill_color

        def __call__(self, img: Image.Image) -> Image.Image:
            w, h = img.size
            if w == 0 or h == 0:
                return Image.new("RGB", (self.target_size, self.target_size), self.fill_color)

            scale = self.target_size / max(w, h)
            new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            img = img.resize((new_w, new_h), Image.BICUBIC)

            canvas = Image.new("RGB", (self.target_size, self.target_size), self.fill_color)
            left = (self.target_size - new_w) // 2
            top = (self.target_size - new_h) // 2
            canvas.paste(img, (left, top))
            return canvas

    # -------------------------
    # Public API
    # -------------------------
    async def predict_batch(self, image_paths: List[str], local_image_paths: List[Path]) -> List[Dict[str, Any]]:
        self.logger.info(f"Processing {len(image_paths)} bar images")

        bar_model = self.gpu_manager.loaded_models.get(ModelType.BAR)
        results = []

        for img_path, local_path in zip(image_paths, local_image_paths):
            try:
                prediction = await self._predict_single(img_path, local_path, bar_model)
                results.append(prediction)
            except Exception as e:
                self.logger.error(f"Prediction failed for {img_path}: {e}")
                results.append(self._create_error_result(img_path, str(e)))

        return results

    async def _predict_single(self, image_path: str, local_path: Path, bar_model: Any) -> Dict[str, Any]:
        start_time = time.time()

        # verify classifier size
        if hasattr(bar_model, 'get_classifier'):
            model_output_size = bar_model.get_classifier().out_features
        elif hasattr(bar_model, 'fc'):
            model_output_size = bar_model.fc.out_features
        elif hasattr(bar_model, 'classifier'):
            model_output_size = bar_model.classifier[-1].out_features
        else:
            model_output_size = len(self.product_classes)

        if model_output_size != len(self.product_classes):
            raise ValueError(
                f"Model output size ({model_output_size}) doesn't match class mapping size ({len(self.product_classes)})"
            )

        bar_model.eval()

        # -------- QR detection (before YOLO)  --------
        qr_code = ""
        if self.qr_config and self.qr_config.enable_qr_detection:
            try:
                original_image = Image.open(local_path).convert('RGB')
                self.logger.info(f"Attempting QR detection for {local_path.name}")
                detected_qr = await self._detect_and_decode_qr(local_path, original_image)
                if detected_qr:
                    qr_code = detected_qr
                    self.logger.info(f"QR code detected: {qr_code[:80]}...")
                else:
                    self.logger.info(f"No QR code detected for {local_path.name}, using empty string")
            except Exception as e:
                self.logger.warning(f"QR detection failed for {local_path.name}: {e}, continuing with empty QR code")
                qr_code = ""
        else:
            self.logger.debug(
                f"QR detection skipped: config={self.qr_config is not None}, "
                f"enabled={self.qr_config.enable_qr_detection if self.qr_config else False}"
            )

        # -------- Bottle segmentation + classification --------
        yolo_model = self.gpu_manager.loaded_models.get(ModelType.BAR_YOLO)
        if yolo_model is None:
            loaded_models = list(self.gpu_manager.loaded_models.keys())
            raise RuntimeError(
                f"YOLO segmentation model not loaded. Loaded models: {loaded_models}. "
                f"Bar use case requires both ConvNeXt and YOLO models."
            )

        bottle_entity, img_array = self._segment_bottle(local_path, yolo_model)

        with torch.no_grad():
            if bottle_entity is not None and img_array is not None:
                segmented_pil = self._save_segmented_bottle(img_array, bottle_entity, local_path)
                if segmented_pil is not None:
                    image = segmented_pil
                    self.logger.debug("Using segmented bottle (PIL) for classification")
                else:
                    image = Image.open(local_path)
                    self.logger.warning("Segmentation extraction failed, using original image")
            else:
                image = Image.open(local_path)
                self.logger.warning("Bottle segmentation failed, using original image")

            try:
                from PIL import ImageOps
                image = ImageOps.exif_transpose(image)
            except Exception:
                pass

            image = image.convert('RGB')

            input_tensor = self.post_seg_transform(image).unsqueeze(0)
            device = self.gpu_manager.get_device()
            input_tensor = input_tensor.to(device)

            outputs = bar_model(input_tensor)
            if isinstance(outputs, (list, tuple)):
                outputs = outputs[0]

            probs = torch.softmax(outputs, dim=1)
            confidence_value, class_index = torch.max(probs, dim=1)
            product_conf = float(confidence_value.item())
            class_idx = int(class_index.item())
            product_name = self.product_classes[class_idx] if 0 <= class_idx < len(self.product_classes) else "Unknown"

        models_used = [Path(self.gpu_manager.model_paths[ModelType.BAR]).name]
        if bottle_entity is not None:
            models_used.append(Path(self.gpu_manager.model_paths[ModelType.BAR_YOLO]).name)

        result = {
            "image_path": image_path,
            "product_name": product_name,
            "confidence_product": product_conf,
            "inference_time_ms": (time.time() - start_time) * 1000,
            "models_used": models_used,
            "qr_code": qr_code if qr_code else ""
        }

        if product_conf < 0.5:
            result["warning"] = "Low confidence - consider manual review"

        return result

    # -------------------------
    # Error helper
    # -------------------------
    def _create_error_result(self, image_path: str, error: str) -> Dict[str, Any]:
        return {
            "image_path": image_path,
            "product_name": None,
            "confidence_product": 0.0,
            "inference_time_ms": 0.0,
            "models_used": ["failed"],
            "qr_code": "",
            "error": error
        }

    async def cleanup(self) -> None:
        self.logger.info("Bar Inference Engine cleanup completed")

    # -------------------------
    # Segmentation logic
    # -------------------------
    def _segment_bottle(self, local_path: Path, yolo_model: Any) -> Tuple[Optional[Dict], Optional[np.ndarray]]:
        try:
            image = Image.open(local_path).convert('RGB')
            img_array = np.array(image)

            confidence_threshold = getattr(self.model_config, 'yolo_confidence_threshold', self.YOLO_CONF)

            with torch.no_grad():
                results = yolo_model(image, conf=confidence_threshold, device=self.gpu_manager.get_device())
                if not results or results[0] is None:
                    self.logger.debug("YOLO returned no results")
                    return None, None
                result = results[0]

            if getattr(result, "masks", None) is None or getattr(result.masks, "data", None) is None or len(result.masks.data) == 0:
                self.logger.debug("YOLO result contains no masks")
                return None, None

            masks = result.masks.data.cpu().numpy()
            boxes = result.boxes.xyxy.cpu().numpy() if getattr(result, "boxes", None) is not None else np.array(
                [[0, 0, img_array.shape[1], img_array.shape[0]]])
            scores = result.boxes.conf.cpu().numpy() if getattr(result, "boxes", None) is not None else np.ones(
                (masks.shape[0],), dtype=float)

            best_idx = int(np.argmax(scores))
            best_score = float(scores[best_idx])

            if best_score < confidence_threshold:
                self.logger.debug(f"Best detection below threshold: {best_score:.3f} < {confidence_threshold}")
                return None, None

            h, w = img_array.shape[:2]
            best_mask = masks[best_idx]
            mask_resized = cv2.resize(best_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            mask_binary = (mask_resized > 0.5).astype(np.uint8)

            mask_area = int(np.sum(mask_binary))
            total_area = h * w
            mask_ratio = mask_area / total_area if total_area > 0 else 0.0

            if not (0.01 <= mask_ratio <= 0.70):
                self.logger.debug(f"Mask area ratio out of bounds: {mask_ratio:.4f}")
                return None, None

            bottle_entity = {
                'type': "Alcohol Bottle",
                'confidence': best_score,
                'mask': mask_binary,
                'box': boxes[best_idx],
                'class': 'Alcohol Bottle'
            }

            self.logger.debug(f"Segmentation successful: confidence={best_score:.3f}, area_ratio={mask_ratio:.3f}")
            return bottle_entity, img_array

        except Exception as e:
            self.logger.error(f"Segmentation error: {e}")
            return None, None

    def _save_segmented_bottle(self, img_array: np.ndarray, entity: Dict, local_path: Path) -> Optional[Image.Image]:
        try:
            h, w = img_array.shape[:2]
            extracted = np.ones((h, w, 3), dtype=np.uint8) * 255

            mask = entity['mask']
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                mask = (mask > 0).astype(np.uint8)

            extracted[mask == 1] = img_array[mask == 1]

            x1, y1, x2, y2 = entity['box'].astype(int)
            padding = int(getattr(self.model_config, "crop_padding", self.CROP_PADDING))
            x1, y1 = max(0, x1 - padding), max(0, y1 - padding)
            x2, y2 = min(w, x2 + padding), min(h, y2 + padding)

            if x2 <= x1 or y2 <= y1:
                return Image.fromarray(extracted)

            cropped = extracted[y1:y2, x1:x2]
            return Image.fromarray(cropped)

        except Exception as e:
            self.logger.error(f"Error extracting segmented bottle: {e}")
            return None

    # -------------------------
    # YAML loader
    # -------------------------
    def _load_classes_from_yaml(self, yaml_path: str) -> List[str]:
        try:
            yaml_file = Path(yaml_path)
            if not yaml_file.exists():
                self.logger.error(f"Class file not found: {yaml_path}")
                return ["Unknown"]

            with open(yaml_file, 'r') as f:
                data = yaml.safe_load(f)

            if 'names' in data:
                names = data['names']
                if isinstance(names, list):
                    class_list = names
                elif isinstance(names, dict):
                    keys = sorted(names.keys(), key=lambda k: int(k))
                    class_list = [names[k] for k in keys]
                else:
                    self.logger.error("Unexpected 'names' format in yaml")
                    return ["Unknown"]

                self.logger.info(f"Loaded {len(class_list)} classes from {yaml_path}")
                return class_list
            else:
                self.logger.error(f"No 'names' section found in {yaml_path}")
                return ["Unknown"]

        except Exception as e:
            self.logger.error(f"Failed to load classes from {yaml_path}: {e}")
            return ["Unknown"]

    # -------------------------
    # QR Code Detection & Decoding
    # -------------------------
    def _find_bbox_candidates(self, obj, found=None):
        """Recursively find bounding box candidates in API response"""
        if found is None:
            found = []

        if isinstance(obj, dict):
            if all(k in obj for k in ('x', 'y', 'width', 'height')):
                found.append({'type': 'cxcywh', 'x': obj['x'], 'y': obj['y'],
                              'w': obj['width'], 'h': obj['height'], 'src': obj})
            if 'bbox' in obj:
                found.append({'type': 'bbox', 'bbox': obj['bbox'], 'src': obj})
            if all(k in obj for k in ('x1', 'y1', 'x2', 'y2')):
                found.append({'type': 'xyxy', 'x1': obj['x1'], 'y1': obj['y1'],
                              'x2': obj['x2'], 'y2': obj['y2'], 'src': obj})
            for v in obj.values():
                self._find_bbox_candidates(v, found)
        elif isinstance(obj, list):
            for item in obj:
                self._find_bbox_candidates(item, found)

        return found

    def _candidate_to_xyxy(self, cand, img_w=None, img_h=None):
        """Convert bbox candidate to xyxy format"""
        t = cand.get('type')

        if t == 'cxcywh':
            cx = float(cand['x'])
            cy = float(cand['y'])
            w = float(cand['w'])
            h = float(cand['h'])
            if img_w and img_h and (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
                cx *= img_w
                cy *= img_h
                w *= img_w
                h *= img_h
            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2
            return (x1, y1, x2, y2)

        if t == 'bbox':
            b = cand['bbox']
            if isinstance(b, dict) and all(k in b for k in ('xmin', 'ymin', 'xmax', 'ymax')):
                xmin = float(b['xmin'])
                ymin = float(b['ymin'])
                xmax = float(b['xmax'])
                ymax = float(b['ymax'])
                if img_w and img_h and xmin <= 1 and ymin <= 1 and xmax <= 1 and ymax <= 1:
                    xmin *= img_w
                    xmax *= img_w
                    ymin *= img_h
                    ymax *= img_h
                return (xmin, ymin, xmax, ymax)
            if isinstance(b, (list, tuple)) and len(b) == 4:
                x1 = float(b[0])
                y1 = float(b[1])
                x2 = float(b[2])
                y2 = float(b[3])
                if img_w and img_h and x1 <= 1 and y1 <= 1 and x2 <= 1 and y2 <= 1:
                    x1 *= img_w
                    x2 *= img_w
                    y1 *= img_h
                    y2 *= img_h
                return (x1, y1, x2, y2)
            if isinstance(b, dict) and all(k in b for k in ('x', 'y', 'width', 'height')):
                return self._candidate_to_xyxy({
                    'type': 'cxcywh', 'x': b['x'], 'y': b['y'],
                    'w': b['width'], 'h': b['height']
                }, img_w, img_h)

        if t == 'xyxy':
            x1 = float(cand['x1'])
            y1 = float(cand['y1'])
            x2 = float(cand['x2'])
            y2 = float(cand['y2'])
            if img_w and img_h and x1 <= 1 and y1 <= 1 and x2 <= 1 and y2 <= 1:
                x1 *= img_w
                x2 *= img_w
                y1 *= img_h
                y2 *= img_h
            return (x1, y1, x2, y2)

        return None

    def _clamp_box(self, box, W, H, pad=8):
        """Clamp box coordinates with padding"""
        x1, y1, x2, y2 = box
        x1 = int(max(0, round(x1 - pad)))
        y1 = int(max(0, round(y1 - pad)))
        x2 = int(min(W, round(x2 + pad)))
        y2 = int(min(H, round(y2 + pad)))
        return x1, y1, x2, y2

    def _decode_opencv_from_bgr(self, bgr):
        """Decode QR using OpenCV"""
        try:
            qrd = cv2.QRCodeDetector()
            txt, pts, _ = qrd.detectAndDecode(bgr)
            return txt if txt else None
        except Exception:
            return None

    def _decode_pyzbar_from_rgb(self, rgb_arr):
        """Decode QR using pyzbar (optional fallback)"""
        if not PYZBAR_AVAILABLE or pyzbar_decode is None:
            return None
        try:
            decs = pyzbar_decode(rgb_arr)
            if decs:
                return decs[0].data.decode('utf-8')
            return None
        except Exception:
            return None

    async def _detect_and_decode_qr(self, local_path: Path, image: Image.Image) -> Optional[str]:
        """
        Detect and decode QR code from image using Roboflow workflow +
        local OpenCV/pyzbar. Never raises; returns None on failure.
        """
        if not self.qr_config or not self.qr_config.enable_qr_detection:
            self.logger.debug("QR detection skipped: config disabled")
            return None

        W, H = image.size

        # ------------ 1) SDK-based detection ------------
        if self.qr_client and INFERENCE_SDK_AVAILABLE:
            try:
                start_time = time.time()
                self.logger.info(f"Attempting QR detection with inference-sdk for {local_path.name}")

                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: self.qr_client.run_workflow(
                        workspace_name=self.qr_config.workspace,
                        workflow_id=self.qr_config.workflow_id,
                        images={"image": str(local_path)},
                        use_cache=True
                    )
                )

                elapsed_ms = (time.time() - start_time) * 1000
                self.logger.info(f"QR workflow completed in {elapsed_ms:.1f}ms")
                self.logger.debug(f"QR workflow raw result (trimmed): {str(result)[:800]}")

                # Save raw JSON for debugging (one per image)
                try:
                    debug_dir = Path("qr_debug")
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    debug_json_path = debug_dir / f"{local_path.stem}_roboflow_result.json"
                    with open(debug_json_path, "w", encoding="utf-8") as f:
                        json.dump(result, f, ensure_ascii=False, indent=2)
                    self.logger.info(f"Saved QR raw result to {debug_json_path}")
                except Exception as e:
                    self.logger.warning(f"Failed to save QR debug JSON: {e}")

                # 1a) if workflow already returns decoded text
                decoded_text = self._extract_qr_text_from_result(result)
                if decoded_text:
                    self.logger.info(f"QR code decoded via SDK text: {decoded_text[:80]}...")
                    return decoded_text

                # 1b) otherwise, use bounding boxes from result and decode locally
                try:
                    candidates = self._find_bbox_candidates(result)
                    self.logger.info(f"QR workflow bbox candidates found: {len(candidates)}")

                    if not candidates:
                        self.logger.info("No bbox-like entries found in workflow result")

                    debug_dir = Path("qr_debug")
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    saved_first_crop = False

                    for idx, cand in enumerate(candidates):
                        self.logger.debug(f"Candidate {idx}: {cand}")

                        box_xyxy = self._candidate_to_xyxy(cand, img_w=W, img_h=H)
                        if not box_xyxy:
                            self.logger.debug(f"Candidate {idx} could not be converted to xyxy")
                            continue

                        x1, y1, x2, y2 = self._clamp_box(box_xyxy, W, H, pad=8)
                        if x2 <= x1 or y2 <= y1:
                            self.logger.debug(f"Candidate {idx} clamped box invalid: {(x1, y1, x2, y2)}")
                            continue

                        crop = image.crop((x1, y1, x2, y2))

                        # Save first crop for visual inspection
                        if not saved_first_crop:
                            crop_path = debug_dir / f"{local_path.stem}_crop0.png"
                            try:
                                crop.save(crop_path)
                                self.logger.info(f"Saved first QR crop to {crop_path}")
                            except Exception as e:
                                self.logger.warning(f"Failed to save QR crop: {e}")
                            saved_first_crop = True

                        crop_small = crop
                        if crop_small.width < 200 or crop_small.height < 200:
                            crop_small = crop_small.resize(
                                (crop_small.width * 3, crop_small.height * 3),
                                Image.NEAREST
                            )

                        crop_bgr = cv2.cvtColor(np.array(crop_small), cv2.COLOR_RGB2BGR)
                        decoded = self._decode_opencv_from_bgr(crop_bgr)

                        if not decoded and PYZBAR_AVAILABLE:
                            decoded = self._decode_pyzbar_from_rgb(np.array(crop))

                        self.logger.debug(f"Candidate {idx} decoded text: {repr(decoded)}")

                        if decoded:
                            self.logger.info(
                                f"QR decoded from cropped bbox ({x1},{y1},{x2},{y2}): {decoded[:80]}..."
                            )
                            return decoded
                except Exception as e:
                    self.logger.debug(f"QR bbox-based decode failed: {e}")

            except Exception as e:
                self.logger.warning(f"QR SDK detection failed for {local_path.name}: {e}, trying fallback")

        # ------------ 2) HTTP fallback (only if SDK unavailable) ------------
        if REQUESTS_AVAILABLE and not INFERENCE_SDK_AVAILABLE:
            try:
                base_url = self.qr_config.api_url
                api_url = f"{base_url}/workflows/{self.qr_config.workspace}/{self.qr_config.workflow_id}"
                api_url_with_key = f"{api_url}?api_key={self.qr_config.api_key}"

                def make_request():
                    with open(local_path, 'rb') as img_file:
                        # Roboflow expects the field name "file"
                        files = {'file': (local_path.name, img_file, 'image/jpeg')}
                        return requests.post(api_url_with_key, files=files, timeout=30)

                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(None, make_request)

                if not response:
                    self.logger.warning("QR HTTP fallback: no response object")
                elif response.status_code != 200:
                    self.logger.warning(
                        f"QR HTTP fallback failed: status={response.status_code}, "
                        f"body={response.text[:500]}"
                    )
                else:
                    rf_result = response.json()
                    self.logger.debug(f"QR HTTP raw result (trimmed): {str(rf_result)[:800]}")

                    decoded_text = self._extract_qr_text_from_result(rf_result)
                    if decoded_text:
                        self.logger.info(f"QR code decoded via HTTP fallback: {decoded_text[:80]}...")
                        return decoded_text

                    # could also reuse bbox logic here if needed

            except Exception as e:
                self.logger.debug(f"QR HTTP fallback failed: {e}")

        # ------------ 3) Local whole-image fallback ------------
        try:
            self.logger.debug("Trying local QR decode on whole image")
            arr_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            decoded = self._decode_opencv_from_bgr(arr_bgr)
            if not decoded and PYZBAR_AVAILABLE:
                decoded = self._decode_pyzbar_from_rgb(np.array(image))
            if decoded:
                self.logger.info(f"QR decoded locally from full image: {decoded[:80]}...")
                return decoded
        except Exception as e:
            self.logger.debug(f"Local QR decode failed: {e}")

        self.logger.info(f"No QR code detected for {local_path.name}, returning None")
        return None

    def _extract_qr_text_from_result(self, result: Any) -> Optional[str]:
        """Extract decoded QR text from Roboflow workflow result."""
        if not result:
            return None

        try:
            if isinstance(result, dict):
                # Direct text / decoded_text
                if 'text' in result and isinstance(result['text'], str) and result['text'].strip():
                    return result['text'].strip()
                if 'decoded_text' in result and isinstance(result['decoded_text'], str) and result['decoded_text'].strip():
                    return result['decoded_text'].strip()

                # Predictions list
                if 'predictions' in result:
                    preds = result['predictions']
                    if isinstance(preds, list):
                        for pred in preds:
                            if not isinstance(pred, dict):
                                continue
                            if 'text' in pred and isinstance(pred['text'], str) and pred['text'].strip():
                                return pred['text'].strip()
                            if 'decoded_text' in pred and isinstance(pred['decoded_text'], str) and pred['decoded_text'].strip():
                                return pred['decoded_text'].strip()

                # Nested 'output'
                if 'output' in result:
                    nested = self._extract_qr_text_from_result(result['output'])
                    if nested:
                        return nested

                # Fallback: scan for any string-ish value
                def find_text_recursive(obj, max_depth=3):
                    if max_depth <= 0:
                        return None
                    if isinstance(obj, str) and len(obj) > 5:
                        return obj
                    if isinstance(obj, dict):
                        for v in obj.values():
                            found = find_text_recursive(v, max_depth - 1)
                            if found:
                                return found
                    if isinstance(obj, list):
                        for item in obj:
                            found = find_text_recursive(item, max_depth - 1)
                            if found:
                                return found
                    return None

                found_text = find_text_recursive(result)
                if found_text:
                    return found_text.strip()

            if isinstance(result, str) and len(result) > 5:
                return result.strip()

        except Exception as e:
            self.logger.debug(f"Error extracting QR text from result: {e}")

        return None

