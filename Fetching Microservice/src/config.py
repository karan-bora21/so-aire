from pydantic import BaseModel, Field
from typing import Optional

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