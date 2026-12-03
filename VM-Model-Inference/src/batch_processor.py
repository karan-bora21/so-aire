import asyncio
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Any

from config import ProcessingConfig
from src.gpu_manager import GPUManager, ModelType
from src.monitor import JSONProcessingItem


class BatchProcessor:
    # Simple cross-file batching with inference coordination
    
    def __init__(self, gpu_manager: GPUManager, config: ProcessingConfig):
        self.gpu_manager = gpu_manager
        self.config = config
        self.logger = logging.getLogger("vm_inference.batch_processor")
        
        # Simple batching (bar, count, and preparation)
        self.pending_items = {"bar": [], "count": [], "preparation": []}
        self.processing_queue = asyncio.Queue()
        self.result_queue = asyncio.Queue()
        
        # Initialize downloader once
        self.downloader = None
        
        self.logger.info("Batch Processor initialized")
    
    async def initialize(self) -> None:
        # Start processing tasks
        from src.downloader import GCSDownloader
        from config import get_config
        
        # Initialize shared downloader
        config = get_config()
        self.downloader = GCSDownloader(config.gcs)
        await self.downloader.initialize()
        
        asyncio.create_task(self._batch_coordinator())
        asyncio.create_task(self._processing_worker())
        self.logger.info("Batch Processor started")
    
    async def add_batch_item(self, json_item: JSONProcessingItem, image_paths: List[str], 
                           local_image_paths: List[Path]) -> None:
        # Add item to pending batch
        item = {
            "json_item": json_item,
            "image_paths": image_paths,
            "local_paths": local_image_paths,
            "created_at": time.time()
        }
        self.pending_items[json_item.model_type].append(item)
    
    async def _batch_coordinator(self) -> None:
        # Create batches periodically
        while True:
            try:
                for model_type in ["bar", "count", "preparation"]:
                    await self._create_batch_if_ready(model_type)
                await asyncio.sleep(0.5)
            except Exception as e:
                self.logger.error(f"Batch coordinator error: {e}")
                await asyncio.sleep(1.0)
    
    async def _create_batch_if_ready(self, model_type: str) -> None:
        # Create batch if conditions are met
        if not self.pending_items[model_type]:
            return
        
        # Simple batch creation logic
        batch_items = []
        total_images = 0
        oldest_age = 0
        
        for item in self.pending_items[model_type]:
            if total_images + len(item["image_paths"]) <= self.config.max_batch_size:
                batch_items.append(item)
                total_images += len(item["image_paths"])
                oldest_age = max(oldest_age, time.time() - item["created_at"])
        
        # Create batch if ready
        should_batch = (
            total_images >= self.config.min_batch_size or
            oldest_age > self.config.max_batch_wait_seconds
        )
        
        if should_batch and batch_items:
            # Remove from pending
            for item in batch_items:
                self.pending_items[model_type].remove(item)
            
            # Queue for processing
            batch = {
                "model_type": model_type,
                "items": batch_items,
                "total_images": total_images
            }
            await self.processing_queue.put(batch)
            
            self.logger.info(f"Created {model_type} batch: {total_images} images")
    
    async def _processing_worker(self) -> None:
        # Process batches
        while True:
            try:
                batch = await self.processing_queue.get()
                await self._process_batch(batch)
                self.processing_queue.task_done()
            except Exception as e:
                self.logger.error(f"Processing worker error: {e}")
                await asyncio.sleep(1.0)
    
    async def _process_batch(self, batch: Dict[str, Any]) -> None:
        # Process a batch
        start_time = time.time()
        model_type = batch["model_type"]
        
        # Load models
        await self._load_models(model_type)
        
        # Process each item
        results = []
        for item in batch["items"]:
            try:
                if model_type == "bar":
                    result = await self._process_bar_item(item)
                elif model_type == "count":
                    result = await self._process_count_item(item)
                elif model_type == "preparation":
                    result = await self._process_preparation_item(item)
                else:
                    raise ValueError(f"Unsupported model type: {model_type}")
                results.append(result)
            except Exception as e:
                self.logger.error(f"Item processing failed: {e}")
                results.append({"error": str(e), "json_item": item["json_item"]})
        
        # Queue results
        for result in results:
            await self.result_queue.put(result)
        
        processing_time = time.time() - start_time
        self.logger.info(f"Batch completed: {batch['total_images']} images in {processing_time:.2f}s")
    
    async def _load_models(self, model_type: str) -> None:
        # Load required models
        if model_type == "bar":
            self.logger.info("Loading ConvNeXt model for bar use case...")
            await self.gpu_manager.load_model(ModelType.BAR)
            self.logger.info("Loading YOLO model for bar use case...")
            await self.gpu_manager.load_model(ModelType.BAR_YOLO)
            self.logger.info("Both models loaded for bar use case")
        elif model_type == "count":
            await self.gpu_manager.load_model(ModelType.COUNT)
        elif model_type == "preparation":
            self.logger.info("Loading CS model for preparation use case...")
            await self.gpu_manager.load_model(ModelType.PREPARATION_CS)
            self.logger.info("Loading Vessel model for preparation use case...")
            await self.gpu_manager.load_model(ModelType.PREPARATION_VESSEL)
            self.logger.info("Both models loaded for preparation use case")
    
    async def _process_bar_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        # Process bar item using inference engine
        from src.bar_inference import BarInference
        
        # Download images using shared downloader
        download_results = await self.downloader.download_images_batch(item["image_paths"])
        
        # Get successful downloads
        local_paths = [r.local_path for r in download_results if r.success and r.local_path]
        image_paths = [r.image_path for r in download_results if r.success and r.local_path]
        
        if local_paths:
            # Run inference with proper model config
            from config import get_config
            config = get_config()
            bar_engine = BarInference(self.gpu_manager, config.models)
            predictions = await bar_engine.predict_batch(image_paths, local_paths)
        else:
            predictions = []
        
        return {
            "json_item": item["json_item"],
            "predictions": predictions,
            "status": "processed"
        }
    
    async def _process_count_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        # Process count item using inference engine
        from src.count_inference import CountInference
        
        # Download images using shared downloader
        download_results = await self.downloader.download_images_batch(item["image_paths"])
        
        # Get successful downloads
        local_paths = [r.local_path for r in download_results if r.success and r.local_path]
        image_paths = [r.image_path for r in download_results if r.success and r.local_path]
        
        if local_paths:
            # Run inference with proper model config
            from config import get_config
            config = get_config()
            count_engine = CountInference(self.gpu_manager, config.models)
            predictions = await count_engine.predict_batch(image_paths, local_paths)
        else:
            predictions = []
        
        return {
            "json_item": item["json_item"],
            "predictions": predictions,
            "status": "processed"
        }
    
    async def _process_preparation_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        # Process preparation item using inference engine
        from src.preparation_inference import PreparationInference
        
        # Download images using shared downloader
        download_results = await self.downloader.download_images_batch(item["image_paths"])
        
        # Get successful downloads
        local_paths = [r.local_path for r in download_results if r.success and r.local_path]
        image_paths = [r.image_path for r in download_results if r.success and r.local_path]
        
        if local_paths:
            # Run inference with proper model config
            from config import get_config
            config = get_config()
            preparation_engine = PreparationInference(self.gpu_manager, config.models)
            predictions = await preparation_engine.predict_batch(image_paths, local_paths)
        else:
            predictions = []
        
        return {
            "json_item": item["json_item"],
            "predictions": predictions,
            "status": "processed"
        }
    
    async def get_result(self, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
        # Get next result
        try:
            return await asyncio.wait_for(self.result_queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None
    
    async def cleanup(self) -> None:
        # Simple cleanup
        if self.downloader:
            await self.downloader.cleanup()
        self.logger.info("Batch Processor cleanup completed") 