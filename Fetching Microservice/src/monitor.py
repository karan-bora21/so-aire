import asyncio
import json
import logging
from pathlib import Path
from typing import List, Optional, Any
from dataclasses import dataclass
from watchfiles import awatch, Change
import aiofiles
from src.config import MonitoringConfig

@dataclass
class JSONProcessingItem:
    # Simple JSON file item
    file_path: Path
    model_type: str
    images: List[str]

class JSONMonitor:
    # Simple JSON file monitoring
    
    def __init__(self, config: MonitoringConfig):
        self.config = config
        self.logger = logging.getLogger("vm_inference.monitor")
        self.running = False
        self.processing_queue = asyncio.Queue()
        
        self.input_dir = Path(self.config.input_directory)
        self.input_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"JSON Monitor watching: {self.input_dir}")
    
    async def initialize(self) -> None:
        # Simple initialization
        self.logger.info("JSON Monitor initialized")
    
    async def start_monitoring(self) -> None:
        # Start file monitoring
        self.running = True
        self.logger.info("Starting JSON monitoring")
        
        # Process existing files
        for json_file in self.input_dir.glob("*.json"):
            await self._process_file(json_file)
        
        # Watch for new files
        async for changes in awatch(self.input_dir):
            if not self.running:
                break
            
            for change_type, file_path in changes:
                if Path(file_path).suffix.lower() == '.json' and change_type == Change.added:
                    await self._process_file(Path(file_path))
    
    async def _process_file(self, file_path: Path) -> None:
        # Process JSON file
        try:
            # Read and parse JSON
            async with aiofiles.open(file_path, 'r') as f:
                data = json.loads(await f.read())
            
            # Handle both single object and array formats
            if isinstance(data, dict):
                # Single object - convert to list
                data = [data]
            elif not isinstance(data, list) or not data:
                return
            
            # Get model type
            model_types = {item.get("model_type", "").lower() for item in data}
            if len(model_types) != 1:
                return
                
            model_type = model_types.pop()
            if model_type not in ["bar", "count", "preparation"]:
                return
            
            # Extract image paths
            image_paths = [item.get("image_path", "") for item in data if item.get("status") == "pending"]
            if not image_paths:
                return
            
            # Create processing item
            item = JSONProcessingItem(
                file_path=file_path,
                model_type=model_type,
                images=image_paths
            )
            
            await self.processing_queue.put(item)
            self.logger.info(f"Queued: {file_path.name} ({len(image_paths)} images)")
            
        except Exception as e:
            self.logger.error(f"Failed to process {file_path}: {e}")
    
    async def get_next_item(self, timeout: float = 1.0) -> Optional[JSONProcessingItem]:
        # Get next item to process
        try:
            return await asyncio.wait_for(self.processing_queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None
    
    async def cleanup(self) -> None:
        # Simple cleanup
        self.running = False
        self.logger.info("JSON Monitor cleanup completed")  