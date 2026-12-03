import asyncio
import logging
from pathlib import Path
from typing import Dict, Any, Union
from enum import Enum
import gc
from ultralytics import YOLO
import torch
import pynvml
from config import GPUConfig, ModelConfig
import yaml
import torch.nn as nn
import timm


class ModelType(Enum):
    # Model type enumeration
    BAR = "bar"
    BAR_YOLO = "bar_yolo"
    COUNT = "count"
    PREPARATION_CS = "preparation_cs"
    PREPARATION_VESSEL = "preparation_vessel"

class GPUManager:
    # Simple GPU manager for model loading
    
    def __init__(self, config: GPUConfig, model_config: ModelConfig):
        self.config = config
        self.model_config = model_config
        self.logger = logging.getLogger("vm_inference.gpu_manager")
        
        # GPU setup
        self.device = None
        
        # Model storage
        self.loaded_models: Dict[ModelType, Any] = {}
        
        # Model paths
        self.model_paths = {
            ModelType.BAR: Path(model_config.bar_model_path),
            ModelType.BAR_YOLO: Path(model_config.bar_yolo_model_path),
            ModelType.COUNT: Path(model_config.count_model_path),
            ModelType.PREPARATION_CS: Path(model_config.preparation_cs_model_path),
            ModelType.PREPARATION_VESSEL: Path(model_config.preparation_vessel_model_path),
        }
        
        self.logger.info(f"GPU Manager initialized")
    
    async def initialize(self) -> None:
        # Initialize GPU
        self.logger.info("Initializing GPU...")
        
        # Initialize NVML
        pynvml.nvmlInit()
        
        # Setup CUDA
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        
        self.device = torch.device(f"cuda:{self.config.device_id}")
        torch.cuda.set_device(self.device)
        torch.cuda.empty_cache()
        
        self.logger.info("GPU initialized")
    
    async def load_model(self, model_type: Union[str, ModelType], force_reload: bool = False) -> Any:
        # Load model
        if isinstance(model_type, str):
            model_type = ModelType(model_type)
        
        # Check if already loaded
        if not force_reload and model_type in self.loaded_models:
            return self.loaded_models[model_type]
        
        # Load model
        model_path = self.model_paths[model_type]
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load different model types
        if model_type == ModelType.BAR:
            # Load ConvNeXt classifier
            num_classes = self._get_num_classes(model_type, self.model_config.bar_classes_path)
            model = timm.create_model('convnext_base', pretrained=True, num_classes=num_classes)
            
        elif model_type == ModelType.BAR_YOLO:
            # Load YOLO segmentation model
            model = YOLO(str(model_path))
            model.to(self.device)
            self.logger.info(f"YOLO model loaded: {model_path.name}")
            
            # Store model
            self.loaded_models[model_type] = model
            self.logger.info(f"Model loaded: {model_type.value}")
            return model
            
        elif model_type == ModelType.COUNT:
            # Load ResNet classifier
            num_classes = self._get_num_classes(model_type, self.model_config.count_classes_path)
            model = timm.create_model('convnext_base', pretrained=True, num_classes=num_classes)
        elif model_type == ModelType.PREPARATION_CS:
            # Load Preparation CS classifier
            num_classes = self._get_num_classes(model_type, self.model_config.preparation_cs_classes_path)
            model = timm.create_model('convnext_base', pretrained=True, num_classes=num_classes)
        elif model_type == ModelType.PREPARATION_VESSEL:
            # Load Preparation Vessel classifier
            num_classes = self._get_num_classes(model_type, self.model_config.preparation_vessel_classes_path)
            model = timm.create_model('convnext_base', pretrained=True, num_classes=num_classes)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        # Load checkpoint
        checkpoint = torch.load(str(model_path), map_location=self.device)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            # Try to get state_dict from checkpoint
            state_dict = checkpoint.get('state_dict', checkpoint)
        else:
            # Direct state_dict
            state_dict = checkpoint
        
        # Clean state_dict keys (remove module. prefix if present)
        cleaned_state_dict = {}
        for key, value in state_dict.items():
            # Strip common DDP prefix
            clean_key = key
            if clean_key.startswith('module.'):
                clean_key = clean_key[len('module.'):]
            cleaned_state_dict[clean_key] = value
        
        # Load state dict with strict=True to ensure exact match
        model.load_state_dict(cleaned_state_dict, strict=True)

        model = model.to(self.device)
        model.eval()
        self.logger.info(f"Torch model loaded: {model_path.name}")
        
        # Store model
        self.loaded_models[model_type] = model
        self.logger.info(f"Model loaded: {model_type.value}")
        return model
    
    async def unload_model(self, model_type: ModelType) -> None:
        # Unload model
        if model_type in self.loaded_models:
            del self.loaded_models[model_type]
            gc.collect()
            torch.cuda.empty_cache()
            self.logger.info(f"Model unloaded: {model_type.value}")
    
    def get_device(self) -> torch.device:
        # Get CUDA device
        return self.device
    
    async def cleanup(self) -> None:
        # Cleanup
        self.logger.info("GPU cleanup starting...")
        
        # Unload all models
        for model_type in list(self.loaded_models.keys()):
            await self.unload_model(model_type)
        
        # Clear CUDA cache
        torch.cuda.empty_cache()
        
        # Shutdown NVML
        try:
            pynvml.nvmlShutdown()
        except:
            pass
        
        self.logger.info("GPU cleanup completed") 

    def _get_num_classes(self, model_type: ModelType, classes_yaml_path: str) -> int:
        try:
            with open(classes_yaml_path, 'r') as f:
                data = yaml.safe_load(f)
            if isinstance(data, dict):
                if 'nc' in data and isinstance(data['nc'], int):
                    return data['nc']
                if 'names' in data and isinstance(data['names'], dict):
                    return len(data['names'])
        except Exception as e:
            self.logger.warning(f"Failed to read classes from {classes_yaml_path}: {e}")
        # Fallback based on model type
        if model_type == ModelType.BAR:
            return 177  # Known bar classes count
        elif model_type == ModelType.COUNT:
            return 11    # Known count classes count
        elif model_type == ModelType.PREPARATION_CS:
            return 35  # Fallback for preparation CS classes
        elif model_type == ModelType.PREPARATION_VESSEL:
            return 13  # Fallback for preparation vessel classes
        return 1000