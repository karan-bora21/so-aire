import os
from pathlib import Path
from typing import Dict, List, Optional, Union
from pydantic import BaseModel, Field, validator
import logging


class GPUConfig(BaseModel):
    # GPU Configuration for NVIDIA T4
    device_id: int = Field(default=0, description="CUDA device ID")
    enable_mixed_precision: bool = Field(default=True, description="Enable FP16 for YOLO models")
    memory_check_interval: int = Field(default=5, description="Memory check interval in seconds")


class ModelConfig(BaseModel):
    # Bar use case models
    bar_model_path: str = Field(default="models/bar-usecase/convnextB-test-177.pth")
    bar_yolo_model_path: str = Field(default="models/bar-usecase/yolo-best-bottle-seg.pt")
    
    # Count use case model (ResNet .pth)
    count_model_path: str = Field(default="models/count-usecase/convnextn3-kcco.pth")
    
    # Preparation use case models
    preparation_cs_model_path: str = Field(default="models/preparation-usecase/convnext-cs-kcco.pth")
    preparation_vessel_model_path: str = Field(default="models/preparation-usecase/convnext-vessel-kcco.pth")

    # Model settings
    confidence_threshold: float = Field(default=0.5, description="Minimum confidence for predictions")
    yolo_confidence_threshold: float = Field(default=0.85, description="YOLO segmentation confidence threshold")

    # Class definitions
    bar_classes_path: str = Field(default="classes/bar-usecase/convnextB-test-177_class_mapping.yaml")
    count_classes_path: str = Field(default="classes/count-usecase/convnextn3-kcco_class_mapping.yaml")
    preparation_cs_classes_path: str = Field(default="classes/preparation-usecase/convnext-cs-kcco_class_mapping.yaml")
    preparation_vessel_classes_path: str = Field(default="classes/preparation-usecase/convnext-vessel-kcco_class_mapping.yaml")


class ProcessingConfig(BaseModel):
    # Processing Parameters
    # Batch settings
    max_batch_size: int = Field(default=8, description="Maximum batch size for inference")
    min_batch_size: int = Field(default=1, description="Minimum batch size for processing")
    batch_timeout_seconds: int = Field(default=2, description="Maximum wait time for batch formation")
    max_batch_wait_seconds: int = Field(default=2, description="Maximum wait time before triggering batch")
    batch_coordination_interval: float = Field(default=0.5, description="Batch coordination check interval")
    
    # Retry settings
    max_download_retries: int = Field(default=3, description="Maximum retries for GCS downloads")
    max_inference_retries: int = Field(default=2, description="Maximum retries for inference")
    
    # Performance settings
    concurrent_downloads: int = Field(default=5, description="Concurrent GCS downloads")
    image_resize_max: int = Field(default=640, description="Maximum image size for processing")


class MonitoringConfig(BaseModel):
    # Monitoring and Logging Settings
    # Directories
    input_directory: str = Field(default="gcs2vm", description="Directory to monitor for JSON files")
    output_directory: str = Field(default="outputs/results", description="Directory for processed results")
    error_directory: str = Field(default="images/errors", description="Directory for failed images")
    log_directory: str = Field(default="outputs/logs", description="Directory for log files")
    
    # Monitoring settings
    max_batch_size: int = Field(default=8, description="Maximum batch size for monitoring")
    batch_timeout_seconds: int = Field(default=2, description="Maximum wait time for batch formation")
    health_check_interval: int = Field(default=30, description="Health check interval in seconds")
    metrics_interval_seconds: int = Field(default=10, description="Metrics collection interval")
    
    # Logging
    log_level: str = Field(default="INFO", description="Logging level")
    enable_performance_logging: bool = Field(default=True, description="Enable performance metrics logging")
    enable_system_monitoring: bool = Field(default=True, description="Enable system monitoring")


class GCSConfig(BaseModel):
    # Google Cloud Storage Configuration
    project_id: Optional[str] = Field(default="central-database-454408", description="GCS project ID")
    bucket_name: str = Field(default="wms-image-storage", description="GCS bucket name")
    credentials_path: Optional[str] = Field(default="credentials/central-database-454408-370d93ab364e.json", description="Path to GCS credentials JSON")
    download_timeout_seconds: int = Field(default=30, description="Download timeout per file")


class BigQueryConfig(BaseModel):
    # BigQuery Configuration
    project_id: str = Field(default="central-database-454408", description="BigQuery project ID")
    dataset_id: str = Field(default="tempdb_dataset", description="BigQuery dataset ID")
    bar_table_name: str = Field(default="bar_system_table", description="Bar use case table name")
    count_table_name: str = Field(default="count_system_table", description="Count use case table name")
    preparation_table_name: str = Field(default="preparation_system_table", description="Preparation use case table name")
    credentials_path: Optional[str] = Field(default="credentials/central-database-454408-370d93ab364e.json", description="Path to BigQuery credentials JSON")
    upload_timeout_seconds: int = Field(default=30, description="Upload timeout per row")
    max_retries: int = Field(default=3, description="Maximum retries for failed uploads")
    enable_upload: bool = Field(default=True, description="Enable BigQuery uploads")


class QRConfig(BaseModel):
    # QR Code Detection Configuration (Roboflow Workflow via inference-sdk)
    # Uses Roboflow inference SDK (inference-sdk) for reliable QR code detection
    # Falls back to HTTP requests if SDK unavailable, then local OpenCV/pyzbar
    api_url: str = Field(default="https://serverless.roboflow.com", description="Roboflow API URL for workflows")
    api_key: str = Field(default="phaQc4C3ap9vZG8OxOhW", description="Roboflow API key for authentication")
    workspace: str = Field(default="testqr-2hovp", description="Roboflow workspace name")
    workflow_id: str = Field(default="find-qr-codes", description="Roboflow workflow ID for QR detection")
    enable_qr_detection: bool = Field(default=True, description="Enable QR code detection for bar use case")
    qr_crop_padding: int = Field(default=8, description="Padding around QR crop region (legacy, used in fallback only)")


class SystemConfig(BaseModel):
    # Main System Configuration
    gpu: GPUConfig = Field(default_factory=GPUConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    gcs: GCSConfig = Field(default_factory=GCSConfig)
    bigquery: BigQueryConfig = Field(default_factory=BigQueryConfig)
    qr: QRConfig = Field(default_factory=QRConfig)
    
    # Environment settings
    environment: str = Field(default="development", description="Environment: development/production")
    debug_mode: bool = Field(default=False, description="Enable debug mode")
    
    class Config:
        env_prefix = "VM_INFERENCE_"
        case_sensitive = False


def get_config() -> SystemConfig:
    # Get the global configuration instance
    if not hasattr(get_config, '_config'):
        get_config._config = SystemConfig()
        _validate_paths(get_config._config)
    return get_config._config


def _validate_paths(config: SystemConfig) -> None:
    # Validate that required paths exist
    required_dirs = [
        config.monitoring.input_directory,
        config.monitoring.output_directory,
        config.monitoring.error_directory,
        config.monitoring.log_directory,
    ]
    
    for dir_path in required_dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    # Check model files exist (warn if missing)
    model_paths = [
        config.models.bar_model_path,
        config.models.bar_yolo_model_path,
        config.models.count_model_path,
        config.models.preparation_cs_model_path,
        config.models.preparation_vessel_model_path,
    ]
    
    missing_models = [path for path in model_paths if not Path(path).exists()]
    if missing_models:
        logging.warning(f"Missing model files: {missing_models}")


# Global configuration instance
config = get_config() 