"""
VM Model Inference - Result Handler  
Individual image result processing with BigQuery integration
"""

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

import aiofiles
from config import MonitoringConfig
from src.vm2bq import BigQueryUploader


class ResultHandler:
    # Individual image result handler with BigQuery integration
    
    def __init__(self, config: MonitoringConfig):
        self.config = config
        self.logger = logging.getLogger("vm_inference.result_handler")
        
        # Setup directories
        self.output_dir = Path(config.output_directory)
        self.input_dir = Path(config.input_directory)
        self.temp_dir = Path("images/temp")
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Track saved results for cleanup coordination
        self.saved_results = set()
        self.bigquery_uploaded = set()  # Track BigQuery uploads
        
        # BigQuery uploader - will be initialized later
        self.bigquery_uploader: Optional[BigQueryUploader] = None
        
        self.logger.info("Result Handler initialized")
    
    async def initialize(self) -> None:
        # Initialize result handler and BigQuery uploader
        self.logger.info("Result Handler started")
        
        # Initialize BigQuery uploader
        try:
            self.logger.info("Initializing BigQuery uploader...")
            from config import get_config
            system_config = get_config()
            self.logger.info(f"BigQuery config: {system_config.bigquery}")
            self.bigquery_uploader = BigQueryUploader(system_config.bigquery)
            self.logger.info("BigQueryUploader instance created, starting initialization...")
            await self.bigquery_uploader.initialize()
            self.logger.info("BigQuery uploader initialized successfully")
        except Exception as e:
            self.logger.error(f"BigQuery uploader initialization failed: {e}")
            import traceback
            self.logger.error(f"Full traceback: {traceback.format_exc()}")
            self.bigquery_uploader = None
    
    async def process_batch_results(self, batch_results: List[Dict[str, Any]]) -> None:
        # Process batch of inference results
        for result_item in batch_results:
            try:
                await self._process_result(result_item)
            except Exception as e:
                self.logger.error(f"Failed to process result: {e}")
    
    async def _process_result(self, result_item: Dict[str, Any]) -> None:
        # Process single result - save individual image results and cleanup
        json_item = result_item.get("json_item")
        predictions = result_item.get("predictions", [])
        
        if not json_item or not hasattr(json_item, 'file_path'):
            return
        
        json_file = json_item.file_path
        self.logger.info(f"Processing: {json_file.name}")
        
        # Save individual result for each prediction
        saved_count = 0
        for prediction in predictions:
            try:
                await self._save_individual_result(prediction, json_item.model_type, json_file)
                
                # Track saved result for cleanup
                image_path = prediction.get("image_path", "")
                if image_path:
                    self.saved_results.add(image_path)
                    saved_count += 1
                    
            except Exception as e:
                self.logger.error(f"Failed to save individual result: {e}")
        
            # Clean up processed files for this JSON
            await self._cleanup_files(json_file, predictions)
        
        # Log completion
        total = len(predictions)
        status = "Complete" if saved_count == total else f"Partial ({saved_count}/{total})"
        self.logger.info(f"{status}: {json_file.name} - {saved_count} individual results saved")
    
    async def _save_individual_result(self, prediction: Dict[str, Any], model_type: str, json_file: Path) -> None:
        # Save individual result for single image and upload to BigQuery
        try:
            image_path = prediction.get("image_path", "")
            if not image_path:
                return
            
            # Extract metadata from image path and JSON filename
            metadata = self._extract_metadata_from_path(image_path, json_file)
            if not metadata:
                return
            
            # Format result based on model type
            if model_type == "bar":
                result = self._format_bar_result(prediction, metadata)
            elif model_type == "count":
                result = self._format_count_result(prediction, metadata)
            elif model_type == "preparation":
                result = self._format_preparation_result(prediction, metadata)
            else:
                self.logger.error(f"Unsupported model type: {model_type}")
                return
            
            # Generate filename for this image result
            result_filename = self._generate_result_filename(image_path)
            result_file = self.output_dir / result_filename
            
            # Save individual result to JSON file
            async with aiofiles.open(result_file, 'w') as f:
                await f.write(json.dumps(result, indent=2))
            
            self.logger.info(f"Saved individual result: {result_filename}")
            
            # Upload to BigQuery
            bigquery_success = False
            if self.bigquery_uploader:
                try:
                    bigquery_success = await self.bigquery_uploader.upload_result(result, model_type)
                    if bigquery_success:
                        self.bigquery_uploaded.add(image_path)
                        self.logger.info(f"Uploaded to BigQuery: {result_filename}")
                    else:
                        self.logger.warning(f"BigQuery upload failed: {result_filename}")
                except Exception as e:
                    self.logger.error(f"BigQuery upload error for {result_filename}: {e}")
            
            # Only mark as fully processed if both JSON save and BigQuery upload succeed
            # (or if BigQuery is disabled)
            if bigquery_success or not self.bigquery_uploader:
                self.saved_results.add(image_path)
            
        except Exception as e:
            self.logger.error(f"Failed to save individual result: {e}")
    
    def _extract_metadata_from_path(self, image_path: str, json_file: Path) -> Optional[Dict[str, str]]:
        # Extract mac_id and date from JSON filename and image path
        try:
            # Extract mac_id and date from JSON filename
            # Support both formats:
            # Format 1: 2C-CF-67-A6-C7-4E_20250821_121000.json
            # Format 2: 2C-CF-67-A6-C7-4E_DT20250820_TM183445.json
            json_filename = json_file.stem  # Remove .json extension
            
            # Try Format 2 first: MAC_ID_DT_YYYYMMDD_TM_HHMMSS
            if "_DT" in json_filename and "_TM" in json_filename:
                # Split by _DT to get mac_id and the rest
                parts = json_filename.split("_DT")
                if len(parts) >= 2:
                    mac_id = parts[0]  # 2C-CF-67-A6-C7-4E
                    
                    # Extract date and time from the rest
                    # Format: DT20250820_TM183445
                    date_time_part = "DT" + parts[1]
                    date_match = re.search(r'DT(\d{8})_TM(\d{6})', date_time_part)
                    if date_match:
                        date = f"{date_match.group(1)}_{date_match.group(2)}"
                        
                        # Successfully extracted from JSON filename
                        return {
                            "mac_id": mac_id,
                            "date": date
                        }
            
            # Try Format 1: MAC_ID_YYYYMMDD_HHMMSS
            parts = json_filename.split("_")
            if len(parts) >= 3:
                mac_id = parts[0]  # 2C-CF-67-A6-C7-4E
                date_part = parts[1]  # 20250821
                time_part = parts[2]  # 121000
                
                # Validate date and time parts
                if len(date_part) == 8 and len(time_part) == 6:
                    if date_part.isdigit() and time_part.isdigit():
                        date = f"{date_part}_{time_part}"
                        
                        # Successfully extracted from JSON filename
                        return {
                            "mac_id": mac_id,
                            "date": date
                        }
            
            # Fallback: Extract from image path if JSON parsing fails
            # Remove gs:// prefix and split path
            path_without_prefix = image_path.replace("gs://", "")
            path_parts = path_without_prefix.split("/")
            
            if len(path_parts) < 3:
                self.logger.error(f"Invalid image path format: {image_path}")
                return None
            
            mac_id = "unknown"
            
            # Extract date from filename
            filename = path_parts[-1]
            # Pattern: DT20250708_TM121055_... -> extract 20250708_121055
            date_match = re.search(r'DT(\d{8})_TM(\d{6})', filename)
            if date_match:
                date = f"{date_match.group(1)}_{date_match.group(2)}"
            else:
                # Fallback: if path contains date folder (e.g., .../20250812/filename)
                # use that date with 000000 time
                try:
                    # Find an 8-digit folder in path_parts
                    date_folder = next((p for p in path_parts if re.fullmatch(r"\d{8}", p)), None)
                except Exception:
                    date_folder = None
                date = f"{date_folder}_000000" if date_folder else "unknown_000000"

            # Fallback mac_id format: WMS_<DEVICE_ID>
            # Example parts: [bucket, 'WMS_V3', '2C-CF-67-ED-B1-62', '20250812', filename]
            if len(path_parts) >= 3:
                mac_id = f"WMS_{path_parts[2]}"
            
            return {
                "mac_id": mac_id,
                "date": date
            }
            
        except Exception as e:
            self.logger.error(f"Failed to extract metadata from path {image_path}: {e}")
            return None
    
    def _format_bar_result(self, prediction: Dict[str, Any], metadata: Dict[str, str]) -> Dict[str, Any]:
        # Format bar inference result according to requirements
        return {
            "mac_id": metadata["mac_id"],
            "date": metadata["date"],
            "image_path": prediction.get("image_path", ""),
            "sku_name": prediction.get("product_name", "Unknown"),
            "sku_confidence": f"{prediction.get('confidence_product', 0):.2f}",
            "lid_condition": "on",
            "lid_condition_confidence": f"{100:.2f}",
            "predicted_time": datetime.now().strftime("%Y%m%d_%H:%M:%S"),
            "model_used": self._extract_model_used(prediction.get("models_used", [])),
            "qr_code": prediction.get("qr_code", ""),  # Add QR code field
            "status": "completed"
        }
    
    def _format_count_result(self, prediction: Dict[str, Any], metadata: Dict[str, str]) -> Dict[str, Any]:
        # Format count inference result according to requirements (no lid_condition)
        return {
            "mac_id": metadata["mac_id"],
            "date": metadata["date"],
            "image_path": prediction.get("image_path", ""),
            "sku_name": prediction.get("product_name", "Unknown"),
            "sku_confidence": f"{prediction.get('confidence_product', 0):.2f}",
            "predicted_time": datetime.now().strftime("%Y%m%d_%H:%M:%S"),
            "sku_model": self._extract_model_used(prediction.get("models_used", [])),
            "status": "completed"
        }
    
    def _format_preparation_result(self, prediction: Dict[str, Any], metadata: Dict[str, str]) -> Dict[str, Any]:
        # Format preparation inference result with both SKU and Vessel predictions
        models_used = prediction.get("models_used", [])
        sku_model = "failed"
        vessel_model = "failed"
        
        if models_used and models_used != ["failed"]:
            # Extract model names from models_used list
            # models_used should contain both CS and Vessel model names
            for model_name in models_used:
                if "cs" in model_name.lower() or "convnext-cs" in model_name.lower():
                    sku_model = model_name
                elif "vessel" in model_name.lower() or "convnext-vessel" in model_name.lower():
                    vessel_model = model_name
        
        return {
            "mac_id": metadata["mac_id"],
            "date": metadata["date"],
            "image_path": prediction.get("image_path", ""),
            "sku_name": prediction.get("sku_name", "Unknown"),
            "vessel_name": prediction.get("vessel_name", "Unknown"),
            "sku_confidence": f"{prediction.get('sku_confidence', 0):.2f}",
            "vessel_confidence": f"{prediction.get('vessel_confidence', 0):.2f}",
            "predicted_time": datetime.now().strftime("%Y%m%d_%H:%M:%S"),
            "sku_model": sku_model,
            "vessel_model": vessel_model,
            "status": "completed"
        }
    
    def _extract_model_used(self, models_used: List[str]) -> str:
        # Extract primary model used from models_used list
        if not models_used or models_used == ["failed"]:
            return "failed"
        
        # Return the primary model name
        return "base_model"
    
    def _generate_result_filename(self, image_path: str) -> str:
        # Generate unique filename for result based on image path
        try:
            # Extract image name from path
            filename = Path(image_path).name
            # Remove extension and use as result filename
            base_name = filename.rsplit('.', 1)[0]
            return f"{base_name}.json"
            
        except Exception as e:
            self.logger.error(f"Failed to generate filename for {image_path}: {e}")
            # Fallback to timestamp-based name
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            return f"result_{timestamp}.json"
    
    async def _cleanup_files(self, json_file: Path, predictions: List[Dict[str, Any]]) -> None:
        # Clean up processed JSON file and associated images after BigQuery upload
        try:
            images_cleaned = 0
            results_cleaned = 0
            
            # Check if all images are fully processed BEFORE cleanup
            all_fully_processed = all(
                (pred.get("image_path", "") in self.saved_results and 
                 (pred.get("image_path", "") in self.bigquery_uploaded or not self.bigquery_uploader)) or
                not pred.get("image_path", "")
                for pred in predictions
            )
            
            # Clean up images and result files that have been fully processed (including BigQuery)
            for prediction in predictions:
                image_path = prediction.get("image_path", "")
                if not image_path:
                    continue
                
                # Check if fully processed (saved to JSON and uploaded to BigQuery)
                fully_processed = (
                    image_path in self.saved_results and 
                    (image_path in self.bigquery_uploaded or not self.bigquery_uploader)
                )
                
                if fully_processed:
                    # Clean up temp image
                    image_name = Path(image_path).name
                    temp_file = self.temp_dir / image_name
                    if temp_file.exists():
                        temp_file.unlink()
                        images_cleaned += 1
                    
                    # Clean up result JSON file
                    result_filename = self._generate_result_filename(image_path)
                    result_file = self.output_dir / result_filename
                    if result_file.exists():
                        result_file.unlink()
                        results_cleaned += 1
                    
                    # Remove from tracking sets
                    self.saved_results.discard(image_path)
                    self.bigquery_uploaded.discard(image_path)
            
            # Remove input JSON file if at least one image was processed and all were fully processed
            any_predictions = any(pred.get("image_path", "") for pred in predictions)
            if any_predictions and all_fully_processed and json_file.exists():
                json_file.unlink()
                self.logger.info(f"Cleanup: {json_file.name} + {images_cleaned} images + {results_cleaned} results")
            elif images_cleaned > 0 or results_cleaned > 0:
                self.logger.info(f"Partial cleanup: {images_cleaned} images + {results_cleaned} results (waiting for BigQuery uploads)")
            
        except Exception as e:
            self.logger.error(f"Cleanup failed for {json_file}: {e}")
    
    async def cleanup(self) -> None:
        # Handler cleanup including BigQuery uploader
        if self.bigquery_uploader:
            await self.bigquery_uploader.cleanup()
        self.logger.info("Result Handler cleanup completed") 