import asyncio
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

from google.cloud import bigquery
from google.api_core import exceptions as bq_exceptions
import google.auth
from config import BigQueryConfig


class BigQueryUploader:
    # BigQuery uploader for individual inference results
    
    def __init__(self, config: BigQueryConfig):
        self.config = config
        self.logger = logging.getLogger("vm_inference.bigquery")
        
        # BigQuery client and tables
        self.client: Optional[bigquery.Client] = None
        self.bar_table = None
        self.count_table = None
        self.preparation_table = None
        
        # Upload tracking
        self.uploads_successful = 0
        self.uploads_failed = 0
        
        self.logger.info("BigQuery Uploader initialized")
    
    async def initialize(self) -> None:
        # Initialize BigQuery client and table references
        if not self.config.enable_upload:
            self.logger.info("BigQuery upload disabled in config")
            return
            
        try:
            self.logger.info("Initializing BigQuery client...")
            
            # Initialize BigQuery client
            if self.config.credentials_path:
                self.client = bigquery.Client.from_service_account_json(
                    str(self.config.credentials_path),
                    project=self.config.project_id
                )
            else:
                credentials, project = google.auth.default()
                self.client = bigquery.Client(
                    credentials=credentials,
                    project=self.config.project_id or project
                )
            
            # Get table references
            dataset_ref = self.client.dataset(self.config.dataset_id)
            self.bar_table = dataset_ref.table(self.config.bar_table_name)
            self.count_table = dataset_ref.table(self.config.count_table_name)
            self.preparation_table = dataset_ref.table(self.config.preparation_table_name)
            
            # Verify tables exist
            self.client.get_table(self.bar_table)
            self.client.get_table(self.count_table)
            self.client.get_table(self.preparation_table)
            
            self.logger.info("BigQuery client initialized successfully")
            
        except Exception as e:
            self.logger.error(f"BigQuery initialization failed: {e}")
            self.config.enable_upload = False
            raise
    
    async def upload_result(self, result_data: Dict[str, Any], model_type: str) -> bool:
        # Upload single result to appropriate BigQuery table
        if not self.config.enable_upload or not self.client:
            return True  # Skip upload but don't fail
        
        try:
            # Determine target table
            if model_type == "bar":
                table_ref = self.bar_table
                formatted_row = self._format_bar_row(result_data)
            elif model_type == "count":
                table_ref = self.count_table
                formatted_row = self._format_count_row(result_data)
            elif model_type == "preparation":
                table_ref = self.preparation_table
                formatted_row = self._format_preparation_row(result_data)
            else:
                raise ValueError(f"Unsupported model type: {model_type}")
            
            # Upload with retry logic
            success = await self._upload_with_retry(table_ref, formatted_row, model_type)
            
            if success:
                self.uploads_successful += 1
                self.logger.info(f"Uploaded to BigQuery: {model_type} result")
            else:
                self.uploads_failed += 1
                self.logger.error(f"Failed to upload {model_type} result after retries")
            
            return success
            
        except Exception as e:
            self.uploads_failed += 1
            self.logger.error(f"BigQuery upload error: {e}")
            return False
    
    def _format_bar_row(self, result_data: Dict[str, Any]) -> Dict[str, Any]:
        # Format bar result for BigQuery insertion
        try:
            # Convert predicted_time to proper datetime format
            predicted_time_str = result_data.get("predicted_time", "")
            if predicted_time_str:
                # Convert from YYYYMMDD_HH:MM:SS to datetime
                predicted_time = datetime.strptime(predicted_time_str, "%Y%m%d_%H:%M:%S")
            else:
                predicted_time = datetime.now()
            
            # Convert date string to date format
            date_str = result_data.get("date", "")
            if "_" in date_str:
                date_part = date_str.split("_")[0]  # Extract YYYYMMDD part
                date_obj = datetime.strptime(date_part, "%Y%m%d").date()
            else:
                date_obj = datetime.now().date()
            
            return {
                "mac_id": result_data.get("mac_id", ""),
                "date": date_obj,
                "image_path": result_data.get("image_path", ""),
                "sku_name": result_data.get("sku_name", ""),
                "lid_condition": result_data.get("lid_condition", ""),
                "sku_confidence": float(result_data.get("sku_confidence", 0)),
                "lid_condition_confidence": float(result_data.get("lid_condition_confidence", 0)),
                "predicted_time": predicted_time,
                "model_used": result_data.get("model_used", ""),
                "qr_code": result_data.get("qr_code", ""),  # Add QR code field
                "status": result_data.get("status", "")
            }
            
        except Exception as e:
            self.logger.error(f"Error formatting bar row: {e}")
            raise
    
    def _format_count_row(self, result_data: Dict[str, Any]) -> Dict[str, Any]:
        # Format count result for BigQuery insertion
        try:
            # Convert predicted_time to proper datetime format
            predicted_time_str = result_data.get("predicted_time", "")
            if predicted_time_str:
                # Convert from YYYYMMDD_HH:MM:SS to datetime
                predicted_time = datetime.strptime(predicted_time_str, "%Y%m%d_%H:%M:%S")
            else:
                predicted_time = datetime.now()
            
            # Convert date string to date format
            date_str = result_data.get("date", "")
            if "_" in date_str:
                date_part = date_str.split("_")[0]  # Extract YYYYMMDD part
                date_obj = datetime.strptime(date_part, "%Y%m%d").date()
            else:
                date_obj = datetime.now().date()
            
            return {
                "mac_id": result_data.get("mac_id", ""),
                "date": date_obj,
                "image_path": result_data.get("image_path", ""),
                "sku_name": result_data.get("sku_name", ""),
                "sku_confidence": float(result_data.get("sku_confidence", 0)),
                "predicted_time": predicted_time,
                "sku_model": result_data.get("sku_model", ""),
                "status": result_data.get("status", "")
            }
            
        except Exception as e:
            self.logger.error(f"Error formatting count row: {e}")
            raise
    
    def _format_preparation_row(self, result_data: Dict[str, Any]) -> Dict[str, Any]:
        # Format preparation result for BigQuery insertion
        try:
            # Convert predicted_time to proper datetime format
            predicted_time_str = result_data.get("predicted_time", "")
            if predicted_time_str:
                # Convert from YYYYMMDD_HH:MM:SS to datetime
                predicted_time = datetime.strptime(predicted_time_str, "%Y%m%d_%H:%M:%S")
            else:
                predicted_time = datetime.now()
            
            # Convert date string to date format
            date_str = result_data.get("date", "")
            if "_" in date_str:
                date_part = date_str.split("_")[0]  # Extract YYYYMMDD part
                date_obj = datetime.strptime(date_part, "%Y%m%d").date()
            else:
                date_obj = datetime.now().date()
            
            return {
                "mac_id": result_data.get("mac_ id", ""),
                "date": date_obj,
                "image_path": result_data.get("image_path", ""),
                "sku_name": result_data.get("sku_name", ""),
                "vessel_name": result_data.get("vessel_name", ""),
                "sku_confidence": float(result_data.get("sku_confidence", 0)),
                "vessel_confidence": float(result_data.get("vessel_confidence", 0)),
                "predicted_time": predicted_time,
                "sku_model": result_data.get("sku_model", ""),
                "vessel_model": result_data.get("vessel_model", ""),
                "status": result_data.get("status", "")
            }
            
        except Exception as e:
            self.logger.error(f"Error formatting preparation row: {e}")
            raise
    
    async def _upload_with_retry(self, table_ref, row_data: Dict[str, Any], model_type: str) -> bool:
        # Upload with retry logic
        for attempt in range(self.config.max_retries):
            try:
                # Convert date objects to strings for JSON serialization
                formatted_row = self._prepare_row_for_upload(row_data)
                
                # Perform the upload
                loop = asyncio.get_event_loop()
                errors = await loop.run_in_executor(
                    None, 
                    lambda: self.client.insert_rows_json(table_ref, [formatted_row])
                )
                
                if errors:
                    raise Exception(f"BigQuery insert errors: {errors}")
                
                return True
                
            except bq_exceptions.TooManyRequests:
                # Rate limit - wait with exponential backoff
                wait_time = (2 ** attempt) * 2
                self.logger.warning(f"BigQuery rate limit, waiting {wait_time}s (attempt {attempt + 1}/{self.config.max_retries})")
                await asyncio.sleep(wait_time)
                
            except Exception as e:
                if attempt == self.config.max_retries - 1:
                    self.logger.error(f"BigQuery upload failed after {self.config.max_retries} attempts: {e}")
                    return False
                else:
                    self.logger.warning(f"BigQuery upload attempt {attempt + 1} failed: {e}")
                    await asyncio.sleep(1)
        
        return False
    
    def _prepare_row_for_upload(self, row_data: Dict[str, Any]) -> Dict[str, Any]:
        # Prepare row data for BigQuery upload by formatting date/datetime objects
        formatted_row = {}
        for key, value in row_data.items():
            if hasattr(value, 'isoformat'):  # datetime or date object
                if hasattr(value, 'hour'):  # datetime object
                    formatted_row[key] = value.isoformat()
                else:  # date object
                    formatted_row[key] = value.isoformat()
            else:
                formatted_row[key] = value
        return formatted_row
    
    async def upload_from_file(self, result_file: Path, model_type: str) -> bool:
        # Upload result from JSON file
        try:
            # Read result file
            with open(result_file, 'r') as f:
                result_data = json.load(f)
            
            # Upload to BigQuery
            return await self.upload_result(result_data, model_type)
            
        except Exception as e:
            self.logger.error(f"Failed to upload from file {result_file}: {e}")
            return False
    
    def get_stats(self) -> Dict[str, int]:
        # Get upload statistics
        return {
            "uploads_successful": self.uploads_successful,
            "uploads_failed": self.uploads_failed,
            "total_attempts": self.uploads_successful + self.uploads_failed
        }
    
    async def cleanup(self) -> None:
        # Cleanup BigQuery client
        stats = self.get_stats()
        self.logger.info(f"BigQuery Uploader cleanup - Stats: {stats}")
        self.client = None 