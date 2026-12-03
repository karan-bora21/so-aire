import asyncio
import signal
import sys
import logging
from pathlib import Path
import time
from typing import Dict, Any, Optional

from config import get_config, SystemConfig
from src.monitor import JSONMonitor
from src.downloader import GCSDownloader
from src.gpu_manager import GPUManager
from src.batch_processor import BatchProcessor
from src.result_handler import ResultHandler


class VMInferenceSystem:
    # Simple VM inference system
    
    def __init__(self, config: SystemConfig):
        self.config = config
        self.logger = self._setup_logging()
        self.running = False
        self.shutdown_event = asyncio.Event()
        
        # Core components
        self.monitor = None
        self.gpu_manager = None
        self.batch_processor = None
        self.result_handler = None
        
        self.logger.info(f"VM Inference System initialized")
    
    def _setup_logging(self) -> logging.Logger:
        # Simple logging setup
        log_level = getattr(logging, self.config.monitoring.log_level.upper())
        
        logger = logging.getLogger("vm_inference")
        logger.setLevel(log_level)
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)
        
        return logger
    
    async def initialize_components(self) -> None:
        # Initialize core components
        self.logger.info("Initializing components...")
        
        try:
            self.gpu_manager = GPUManager(self.config.gpu, self.config.models)
            await self.gpu_manager.initialize()
            
            self.monitor = JSONMonitor(self.config.monitoring)
            await self.monitor.initialize()
            
            self.batch_processor = BatchProcessor(self.gpu_manager, self.config.processing)
            await self.batch_processor.initialize()
            
            self.result_handler = ResultHandler(self.config.monitoring)
            await self.result_handler.initialize()
            
            self.logger.info("Components initialized")
            
        except Exception as e:
            self.logger.error(f"Initialization failed: {e}")
            raise
    
    async def start_processing(self) -> None:
        # Start processing
        self.logger.info("Starting pipeline...")
        
        tasks = [
            asyncio.create_task(self.monitor.start_monitoring()),
            asyncio.create_task(self._processing_loop())
        ]
        
        self.running = True
        self.logger.info("Pipeline started")
        
        # Wait for shutdown
        await self.shutdown_event.wait()
        
        # Cancel tasks
        for task in tasks:
            task.cancel()
        
        await asyncio.gather(*tasks, return_exceptions=True)
        self.running = False
    
    async def _processing_loop(self) -> None:
        # Continuous processing loop for real-time pipeline
        while self.running:
            try:
                # Get next item to process
                item = await self.monitor.get_next_item(timeout=1.0)
                
                if item:
                    await self._process_item(item)
                # No completion check - run continuously for real-time processing
                
                await asyncio.sleep(0.1)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Processing error: {e}")
                await asyncio.sleep(1.0)
    
    async def _process_item(self, item) -> None:
        # Process single item
        try:
            self.logger.info(f"Processing: {item.file_path.name} ({len(item.images)} images)")
            
            # Process through batch processor - need to create compatible structure
            batch_item = {
                "json_item": item,
                "image_paths": item.images,
                "local_paths": [],
                "created_at": 0.0
            }
            
            # Load model for this model type
            if item.model_type == "bar":
                # Load both COnvNext and YOLO models for bar use case
                await self.gpu_manager.load_model("bar")
                await self.gpu_manager.load_model("bar_yolo")
            elif item.model_type == "count":
                await self.gpu_manager.load_model("count")
            elif item.model_type == "preparation":
                # Load both CS and Vessel models for preparation use case
                await self.gpu_manager.load_model("preparation_cs")
                await self.gpu_manager.load_model("preparation_vessel")
            
            # Process directly
            if item.model_type == "bar":
                result = await self.batch_processor._process_bar_item(batch_item)
            elif item.model_type == "count":
                result = await self.batch_processor._process_count_item(batch_item)
            elif item.model_type == "preparation":
                result = await self.batch_processor._process_preparation_item(batch_item)
            else:
                raise ValueError(f"Unsupported model type: {item.model_type}")
            
            if result and self.result_handler:
                await self.result_handler.process_batch_results([result])
            else:
                self.logger.warning(f"No result for {item.file_path.name}")
                
        except Exception as e:
            self.logger.error(f"Failed to process {item.file_path.name}: {e}")
    

    
    async def cleanup(self) -> None:
        # Simple cleanup
        self.logger.info("Cleaning up...")
        
        components = [self.result_handler, self.batch_processor, self.monitor, self.gpu_manager]
        
        for component in components:
            if component:
                try:
                    await component.cleanup()
                except Exception as e:
                    self.logger.error(f"Cleanup error: {e}")
        
        self.logger.info("Cleanup completed")
    
    def signal_handler(self, signum, frame) -> None:
        # Handle shutdown signals
        self.logger.info(f"Received signal {signum}, shutting down...")
        self.shutdown_event.set()


async def main() -> None:
    # Simple main entry point
    system = None
    try:
        config = get_config()
        system = VMInferenceSystem(config)
        
        # Setup signal handlers
        def signal_handler(signum, frame):
            system.signal_handler(signum, frame)
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        # Run system
        await system.initialize_components()
        await system.start_processing()
        
    except KeyboardInterrupt:
        if system:
            system.logger.info("Keyboard interrupt")
    except Exception as e:
        if system:
            system.logger.error(f"System error: {e}")
        else:
            print(f"Startup error: {e}")
        sys.exit(1)
    finally:
        if system:
            await system.cleanup()


if __name__ == "__main__":
    # Entry point
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Shutdown completed")
    except Exception as e:
        print(f"Fatal error: {e}")
        sys.exit(1) 