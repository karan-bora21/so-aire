"""
VM Model Inference - GCS Downloader
Simple async Google Cloud Storage downloader
"""

import asyncio
import logging
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass

from google.cloud import storage
from google.api_core import exceptions as gcs_exceptions
import google.auth
from src.config import GCSConfig


@dataclass
class DownloadResult:
    # Download result
    image_path: str
    local_path: Optional[Path]
    success: bool
    error_message: Optional[str] = None


class GCSDownloader:
    # Simple GCS downloader
    
    def __init__(self, config: GCSConfig):
        self.config = config
        self.logger = logging.getLogger("vm_inference.downloader")
        
        # GCS client
        self.client: Optional[storage.Client] = None
        self.bucket = None
        
        # Concurrency control
        self.download_semaphore = asyncio.Semaphore(5)
        
        # Temporary directory
        self.temp_dir = Path("images/temp")
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"GCS Downloader initialized")
    
    async def initialize(self) -> None:
        # Initialize GCS client
        self.logger.info("Initializing GCS...")
        
        if self.config.credentials_path:
            self.client = storage.Client.from_service_account_json(
                str(self.config.credentials_path),
                project=self.config.project_id
            )
        else:
            credentials, project = google.auth.default()
            self.client = storage.Client(
                credentials=credentials,
                project=self.config.project_id or project
            )
        
        self.bucket = self.client.bucket(self.config.bucket_name)
        self.logger.info("GCS initialized")
    
    async def download_images_batch(self, image_paths: List[str], temp_folder: Optional[Path] = None) -> List[DownloadResult]:
        # Download batch of images
        if not image_paths:
            return []
        
        self.logger.info(f"Downloading {len(image_paths)} images")
        
        download_dir = temp_folder or self.temp_dir
        download_dir.mkdir(parents=True, exist_ok=True)
        
        # Create download tasks
        tasks = [
            asyncio.create_task(self._download_single_image(path, download_dir))
            for path in image_paths
        ]
        
        # Wait for completion
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        download_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                download_results.append(DownloadResult(
                    image_path=image_paths[i],
                    local_path=None,
                    success=False,
                    error_message=str(result)
                ))
            else:
                download_results.append(result)
        
        success_count = sum(1 for r in download_results if r.success)
        self.logger.info(f"Download completed: {success_count}/{len(image_paths)} successful")
        return download_results
    
    async def _download_single_image(self, image_path: str, download_dir: Path) -> DownloadResult:
        # Download single image
        async with self.download_semaphore:
            try:
                return await self._download_from_gcs(image_path, download_dir)
            except Exception as e:
                return DownloadResult(
                    image_path=image_path,
                    local_path=None,
                    success=False,
                    error_message=str(e)
                )
    
    async def _download_from_gcs(self, image_path: str, download_dir: Path) -> DownloadResult:
        # Download from GCS
        if not image_path.startswith("gs://"):
            raise ValueError(f"Invalid GCS path: {image_path}")
        
        # Parse GCS path
        gcs_path = image_path[5:]  # Remove 'gs://'
        parts = gcs_path.split('/', 1)
        if len(parts) != 2:
            raise ValueError(f"Invalid GCS path format: {image_path}")
        
        bucket_name, blob_path = parts
        if bucket_name != self.config.bucket_name:
            raise ValueError(f"Bucket mismatch: expected {self.config.bucket_name}, got {bucket_name}")
        
        # Create local filename
        filename = Path(blob_path).name
        local_path = download_dir / filename
        
        # Download
        try:
            blob = self.bucket.blob(blob_path)
            
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, blob.download_to_filename, str(local_path))
            
            # Verify file was actually downloaded (size > 0)
            if local_path.exists() and local_path.stat().st_size > 0:
                # Check if the downloaded file is a CSV and rename it to JPG
                if local_path.suffix.lower() == '.csv':
                    self.logger.info(f"Detected CSV file: {local_path}, renaming to JPG...")
                    # Simply rename the file from .csv to .jpg
                    jpg_path = local_path.with_suffix('.jpg')
                    local_path.rename(jpg_path)
                    local_path = jpg_path
                    self.logger.info(f"Renamed CSV to JPG: {local_path}")
                
                return DownloadResult(
                    image_path=image_path,
                    local_path=local_path,
                    success=True
                )
            else:
                # Clean up empty file
                if local_path.exists():
                    local_path.unlink()
                raise FileNotFoundError(f"Downloaded file is empty: {blob_path}")
            
        except gcs_exceptions.NotFound as e:
            # Clean up any empty file that might have been created
            if local_path.exists():
                local_path.unlink()
            raise FileNotFoundError(f"File not found: {blob_path} ({e})")
        except gcs_exceptions.Forbidden as e:
            # Clean up any empty file that might have been created
            if local_path.exists():
                local_path.unlink()
            raise PermissionError(f"Access denied: {blob_path} ({e})")
        except Exception as e:
            # Clean up any empty file that might have been created
            if local_path.exists():
                local_path.unlink()
            raise RuntimeError(f"Download error: {e}")
    
    async def cleanup(self) -> None:
        # Simple cleanup
        self.logger.info("GCS Downloader cleanup completed") 