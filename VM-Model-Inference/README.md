# Soaire Real-time Inference

SSH Connection: 
ssh -i ~/.ssh/google_compute_engine sakshi@34.47.173.78
gcloud compute scp src/bar_inference.py sakshi@soaire-systems:~/VM-Model-Inference/src/gpu_manager.py --zone=asia-south1-b

Real-time ML inference pipeline for VM processing with dual usecase support (Bar and Count models).

## Overview

This project provides a machine learning inference system designed for real-time processing of images through GCS (Google Cloud Storage) integration. The system supports dual usecases with separate classification models for bar and count applications.

## Features

Dual Usecase Support: Bar and Count classification models
Real-time Processing: GCS-to-VM inference pipeline
GPU Acceleration: Optimized for VM environments with GPU support
Bottle Segmentation: YOLO-based segmentation for bar use case
Batch Processing: Efficient handling of multiple images
Comprehensive Logging: Detailed monitoring and error tracking
Resilient Architecture: Error handling and recovery mechanisms
Separate Result Paths: Independent processing and storage for each usecase

## Project Structure

```
VM-Model-Inference/
├── src/                    # Core inference modules
│   ├── bar_inference.py    # Bar usecase inference engine
│   ├── count_inference.py  # Count usecase inference engine
│   ├── gpu_manager.py      # GPU and model management
│   ├── batch_processor.py  # Batch processing coordination
│   ├── monitor.py          # JSON file monitoring
│   ├── result_handler.py   # Result processing and formatting
│   ├── vm2bq.py           # BigQuery upload management
│   └── downloader.py       # GCS download management
├── models/                 # ML model files
│   ├── bar-usecase/
│   │   ├── resnet-bottle-model.pth
│   │   └── yolo-best-bottle-seg.pt
│   └── count-usecase/
│       └── kcco-counting-model.pth
├── classes/                # Model class definitions
│   ├── bar-usecase/
│   │   └── bar-classes.yaml
│   └── count-usecase/
│       └── kcoo-count.yaml
├── config.py              # Configuration management
├── main.py                # Main orchestration script
├── requirements.txt       # Python dependencies
├── gcs2vm/               # Input JSON files directory
├── outputs/              # Results and logs
│   ├── results/          # Individual result files
│   └── logs/             # System logs
└── credentials/          # GCS and BigQuery credentials
```

## Models

### Bar Use Case
resnet-bottle-model.pth: Bar classification model (180 classes)
yolo-best-bottle-seg.pt: YOLO segmentation model for bottle detection
bar-classes.yaml: Class definitions for bar products

**Bar Pipeline**: Internal Segmentation → ResNet Classification

### Count Use Case  
kcco-counting-model.pth: Count classification model (6 classes)
kcoo-count.yaml: Class definitions for counting items

## Bar Processing Pipeline

The bar use case includes transparent segmentation preprocessing:

1. **Internal Segmentation**: Automatically segments alcohol bottles from images
   - Uses `yolo-best-bottle-seg.pt` model (internal preprocessing only)
   - Confidence threshold: 0.85 (configurable)
   - Extracts bottle with white background for classification
   - Completely transparent to external results

2. **ResNet Classification**: Classifies the processed image
   - Uses `resnet-bottle-model.pth` model
   - 180 alcohol bottle classes
   - Improved accuracy by focusing on bottle region only

**Benefits**:
- Higher classification accuracy
- Reduced background noise
- Better handling of complex scenes
- Seamless fallback to original image if segmentation fails
- No changes to result format or external interfaces

## QR Code Detection

The bar use case includes optional QR code detection and decoding:

1. **Roboflow Workflow Integration**: Uses Roboflow inference SDK to detect and decode QR codes
   - Requires `inference-sdk` package (installed via requirements.txt)
   - Configured via `config.py` QRConfig settings
   - Workspace: `testqr-2hovp`, Workflow: `find-qr-codes`
   - Decoded QR text is included in BigQuery `qr_code` column

2. **Fallback Methods**: If SDK unavailable, falls back to:
   - Direct HTTP requests to Roboflow API
   - Local OpenCV QR decoder
   - pyzbar decoder (requires system libzbar0)

3. **Configuration**: Enable/disable via `enable_qr_detection` in config
   - QR detection never blocks inference - failures return empty string
   - Results always include `qr_code` field (empty if not detected)

**Setup Requirements**:
```bash
pip install inference-sdk  # Already in requirements.txt
# Optional for local fallback:
sudo apt-get install libzbar0  # For pyzbar support
```

## Pipeline Flow

1. JSON File Input: Place JSON files with model_type field in gcs2vm/ directory
2. Model Detection: System reads model_type from JSON ("bar" or "count")
3. Model Loading: Appropriate model loaded based on model_type
4. Image Download: Images downloaded from GCS using shared downloader
5. Inference Processing: Dedicated inference engine processes images
   - **Bar**: Internal segmentation preprocessing → ResNet classification
   - **Count**: Direct ResNet classification
6. Result Formatting: Results formatted according to usecase schema
7. BigQuery Upload: Results uploaded to appropriate table

## JSON Input Format

### Bar Usecase JSON
```json
[
  {
    "model_type": "bar",
    "image_path": "gs://wms-image-storage/...",
    "status": "pending"
  }
]
```

### Count Usecase JSON
```json
[
  {
    "model_type": "count", 
    "image_path": "gs://wms-image-storage/...",
    "status": "pending"
  }
]
```

## Result Schemas

### Bar Results (bar_system_table)
```json
{
  "mac_id": "WMS_XX-XX-XX-XX-XX-XX",
  "date": "YYYYMMDD_HHMMSS",
  "image_path": "gs://...",
  "sku_name": "Product Name",
  "sku_confidence": "0.XX",
  "lid_condition": "on",
  "lid_condition_confidence": "100.00",
  "predicted_time": "YYYYMMDD_HH:MM:SS",
  "model_used": "base_model",
  "status": "completed"
}
```

### Count Results (count_system_table)
```json
{
  "mac_id": "WMS_XX-XX-XX-XX-XX-XX",
  "date": "YYYYMMDD_HHMMSS", 
  "image_path": "gs://...",
  "sku_name": "Chicken/Empty/Mutton/etc",
  "sku_confidence": "0.XX",
  "predicted_time": "YYYYMMDD_HH:MM:SS",
  "sku_model": "base_model",
  "status": "completed"
}
```

## Quick Start

1. Install Dependencies
   ```bash
   pip install -r requirements.txt
   ```

2. Configure GCS Credentials
   ```bash
   # Place your GCS credentials in credentials/
   export GOOGLE_APPLICATION_CREDENTIALS="credentials/your-credentials.json"
   ```

3. Run Inference
   ```bash
   python main.py
   ```

## Configuration

The system uses config.py for centralized configuration management including:

Model Configuration:
- Bar model path: models/bar-usecase/resnet50_best.pth
- Count model path: models/count-usecase/kcco-counting-model.pth
- Bar classes: classes/bar-usecase/bar-classes.yaml
- Count classes: classes/count-usecase/kcoo-count.yaml

BigQuery Configuration:
- Bar table: bar_system_table
- Count table: count_system_table
- Project: central-database-454408
- Dataset: tempdb_dataset

Processing Configuration:
- Batch sizes and timeouts
- Retry settings
- Performance parameters

## Model Selection Logic

The system automatically determines which model to use based on the model_type field in JSON files:

1. Monitor reads JSON files from gcs2vm/ directory
2. Extracts model_type from JSON items
3. Validates model_type is either "bar" or "count"
4. Routes to appropriate inference engine
5. Loads corresponding model and class definitions
6. Processes with usecase-specific preprocessing
7. Formats results according to usecase schema
8. Uploads to appropriate BigQuery table

## Deployment

The system is deployed on Google Cloud VM with the following setup:

Environment: Python 3.8+ with virtual environment
GPU: NVIDIA T4 with CUDA support
Storage: 30GB RAM minimum
Credentials: GCS and BigQuery service accounts configured

## Testing

Test the dual usecase pipeline:

1. Place test JSON files in gcs2vm/ directory
2. Verify model_type field is set correctly
3. Monitor logs for processing status
4. Check outputs/results/ for individual result files
5. Verify BigQuery uploads to correct tables

## System Requirements

Python 3.8+
CUDA-compatible GPU (NVIDIA T4 recommended)
30GB RAM minimum
GCS access credentials
BigQuery access credentials

## License

Proprietary - Soaire Technologies

## Contact

For questions or support, contact: atharva@soaire.com 