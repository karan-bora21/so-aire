# Inference Service Architecture Guide

## 1. Purpose

This document explains the inference service from end to end in simple language.
It is meant for:

- new developers joining the project
- teammates reviewing the system
- future maintenance work
- AI coding tools that need repo-level context

The goal is that a person should be able to read only this file and understand:

- why this service exists
- how one image moves through the system
- which classes and files are responsible for each step
- what data is read and written
- where models, outputs, and logs are stored
- what is implemented now
- what is planned but not finished yet

---

## 2. High-Level Business Flow

Each customer machine can have a different inference workflow.
The workflow is defined by a machine-specific YAML file in the `configs/` folder.

Example:

- Machine A: `YOLO -> ConvNeXt -> Roboflow`
- Machine B: `YOLO -> ConvNeXt -> Roboflow` with different models
- Future machine: `OCR -> Classifier -> Roboflow`

The upstream system works like this:

1. Machine uploads image to Google Cloud Storage
2. Cloud Function writes image metadata to Pub/Sub topic `image-inference-events`
3. Fetching microservice downloads the image locally on the VM
4. Fetching microservice publishes a new event to Pub/Sub topic `image-preprocessing-events`
5. This inference service consumes that event
6. This service loads the YAML for the machine and runs the defined stages

---

## 3. Main Design Principles

The code follows these design principles:

- Machine behavior is driven by YAML, not hardcoded in Python
- Stage execution is generic, but model logic is framework-specific
- Credentials are loaded explicitly, not through accidental local defaults
- Model files are cached locally after first download
- Stage outputs are stored on disk for inspection
- Each stage can change the input for the next stage

---

## 4. System Architecture

```mermaid
flowchart TD
    A["Pub/Sub message"] --> B["EventHandler"]
    B --> C["PipelineOrchestrator"]
    C --> D["YAMLService"]
    C --> E["InputResolver"]
    C --> F["ExecutionContext"]
    C --> G["StageExecutor"]
    G --> H["PreprocessingEngine"]
    G --> I["ModelArtifactService"]
    G --> J["ModelRunnerRegistry"]
    J --> K["UltralyticsModelRunner"]
    J --> L["PyTorchClassificationRunner"]
    J --> M["RoboflowWorkflowRunner"]
    I --> N["GCSService"]
    K --> O["YOLO crop output"]
    L --> P["Classification result"]
    M --> Q["Roboflow response JSON"]
```

### Simple reading of the diagram

- `EventHandler` receives one event
- `PipelineOrchestrator` prepares the run
- `StageExecutor` runs each stage one by one
- `PreprocessingEngine` transforms the image
- `ModelArtifactService` makes sure model files exist locally
- `ModelRunnerRegistry` sends the stage to the correct model runner

---

## 5. Repository Structure

### Main application

- [app/main.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\main.py)
  Builds the application dependency graph and starts the Pub/Sub consumer

### Config and environment

- [app/config/settings.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\config\settings.py)
  Loads environment values and creates runtime directories

### Core runtime flow

- [app/core/consumer.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\core\consumer.py)
  Reads Pub/Sub messages
- [app/core/event_handler.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\core\event_handler.py)
  Parses the event and starts orchestration
- [app/core/pipeline_orchestrator.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\core\pipeline_orchestrator.py)
  Runs the full pipeline for one image
- [app/core/stage_executor.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\core\stage_executor.py)
  Runs one stage
- [app/core/input_resolver.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\core\input_resolver.py)
  Resolves local image path or falls back to GCS
- [app/core/execution_context.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\core\execution_context.py)
  Stores runtime state for one event

### Typed schemas

- [app/schemas/event_schema.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\schemas\event_schema.py)
  Event payload schema
- [app/schemas/pipeline_schema.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\schemas\pipeline_schema.py)
  YAML pipeline schema

### Engines

- [app/engines/preprocessing_engine.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\engines\preprocessing_engine.py)
  Runs preprocessing steps defined in YAML

### Services

- [app/services/yaml_service.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\services\yaml_service.py)
  Loads YAML files from `configs/`
- [app/services/gcs_service.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\services\gcs_service.py)
  Downloads files from GCS
- [app/services/google_auth_service.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\services\google_auth_service.py)
  Loads service account credentials
- [app/services/model_artifact_service.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\services\model_artifact_service.py)
  Downloads and caches model files
- [app/services/roboflow_service.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\services\roboflow_service.py)
  Calls Roboflow workflow API over HTTP

### Model runners

- [app/models/base.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\models\base.py)
  Shared model runner interface
- [app/models/registry.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\models\registry.py)
  Framework name to runner mapping
- [app/models/ultralytics_runner.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\models\ultralytics_runner.py)
  YOLO runner
- [app/models/pytorch_classification_runner.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\models\pytorch_classification_runner.py)
  ConvNeXt runner
- [app/models/roboflow_runner.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\models\roboflow_runner.py)
  Roboflow workflow runner

### Local demo and validation

- [smoke_test_orchestrator.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\smoke_test_orchestrator.py)
  Runs several sample events through the full orchestrator
- [smoke_test_event_handler.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\smoke_test_event_handler.py)
  Tests the event handler path

---

## 6. External Systems

This service talks to these external systems:

- Google Pub/Sub
- Google Cloud Storage
- Roboflow hosted workflow API
- Local filesystem on the VM or local development machine

### External systems not yet written by code

These are present in configuration, but current code does not write to them yet:

- GCS result bucket in YAML `output.save_path`
- BigQuery table in YAML `output.bigquery_table`

So today the system reads from Pub/Sub and GCS, but final structured result publishing is still pending.

---

## 7. Event Contract

Incoming messages are validated by [app/schemas/event_schema.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\schemas\event_schema.py).

### Supported event type

- `IMAGE_READY_FOR_PREPROCESSING`

### Event fields

| Field | Required | Meaning |
|---|---|---|
| `event_type` | Yes | Must be `IMAGE_READY_FOR_PREPROCESSING` |
| `mac_id` | Yes | Machine identifier used to select YAML config |
| `image_local_path` | Yes | Image path on VM or local machine |
| `image_gcs_path` | Yes | Fallback GCS location for the image |
| `csv_local_path` | No | Optional CSV generated by upstream service |
| `timestamp` | No | Event time |

### Example event

```json
{
  "event_type": "IMAGE_READY_FOR_PREPROCESSING",
  "mac_id": "1A-AA-11-22-9A-15",
  "image_local_path": "/path/to/image.jpg",
  "image_gcs_path": "gs://bucket/path/to/image.jpg",
  "csv_local_path": "/path/to/file.csv",
  "timestamp": "2026-04-17T11:12:47Z"
}
```

---

## 8. YAML Configuration Contract

Each machine has one YAML file in `configs/`.

Example files:

- [configs/1A-AA-11-22-9A-15.yaml](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\configs\1A-AA-11-22-9A-15.yaml)
- [configs/1A-AA-11-22-9A-16.yaml](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\configs\1A-AA-11-22-9A-16.yaml)

### YAML top-level structure

| Section | Purpose |
|---|---|
| `mac_id` | Machine identifier |
| `input` | Expected input image settings |
| `pipeline` | Ordered list of stages |
| `output` | Planned output target settings |
| `options` | Execution flags |

### One stage contains

| Field | Purpose |
|---|---|
| `stage` | Stage name |
| `type` | Stage type, currently `model` |
| `preprocessing` | Ordered list of preprocessing steps |
| `model` | Model or remote workflow config |
| `postprocessing` | Optional postprocessing rules |
| `output` | What the stage produces |

### Model config fields supported today

| Field | Used by |
|---|---|
| `name` | All model stages |
| `framework` | Used by runner registry |
| `gcs_model_path` | Ultralytics, PyTorch |
| `gcs_classes_path` | PyTorch classification |
| `api_url` | Roboflow |
| `workspace` | Roboflow |
| `workflow_id` | Roboflow |
| `api_key` | Roboflow |

### Environment placeholders in YAML

Strings like `${ROBOFLOW_API_KEY}` are resolved when the YAML is parsed.
This is handled by [app/utils/env.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\utils\env.py).

---

## 9. Startup Flow

```mermaid
sequenceDiagram
    participant Main as main.py
    participant Auth as GoogleAuthService
    participant GCS as GCSService
    participant Registry as ModelRunnerRegistry
    participant Consumer as PubSubConsumer

    Main->>Auth: load_credentials()
    Auth-->>Main: service account credentials
    Main->>GCS: create client with credentials
    Main->>Registry: register ultralytics, pytorch, roboflow
    Main->>Consumer: create consumer
    Main->>Consumer: start()
```

### What startup does

At startup [app/main.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\main.py):

1. Configures logger
2. Loads the Google service account JSON
3. Builds GCS client
4. Builds input resolver
5. Builds preprocessing engine
6. Builds model artifact service
7. Registers all model runners
8. Builds stage executor
9. Builds pipeline orchestrator
10. Builds event handler
11. Starts Pub/Sub consumer

---

## 10. End-to-End Runtime Flow for One Image

```mermaid
sequenceDiagram
    participant PubSub as Pub/Sub
    participant Consumer as PubSubConsumer
    participant Handler as EventHandler
    participant Orch as PipelineOrchestrator
    participant YAML as YAMLService
    participant Resolver as InputResolver
    participant Exec as StageExecutor
    participant Prep as PreprocessingEngine
    participant Artifacts as ModelArtifactService
    participant Registry as ModelRunnerRegistry

    PubSub->>Consumer: message.data
    Consumer->>Handler: process(bytes)
    Handler->>Handler: parse JSON
    Handler->>Handler: build ImageReadyEvent
    Handler->>Orch: run(event)
    Orch->>YAML: load_yaml(mac_id)
    YAML-->>Orch: PipelineConfig
    Orch->>Resolver: resolve(event, input_dir)
    Resolver-->>Orch: local image path
    Orch->>Exec: execute(stage 1)
    Exec->>Prep: run preprocessing
    Exec->>Artifacts: prepare_stage_artifacts
    Exec->>Registry: get runner by framework
    Registry-->>Exec: runner
    Exec->>Exec: save stage record
    Exec->>Exec: update next input if needed
    Orch->>Exec: execute(stage 2)
    Orch->>Exec: execute(stage 3)
    Orch-->>Handler: ExecutionContext
    Handler-->>Consumer: success
    Consumer->>PubSub: ack()
```

---

## 11. Message Read/Write Flow

### Read side

The service reads from:

- Pub/Sub subscription configured by `PROJECT_ID` and `SUBSCRIPTION_ID`
- YAML files from `configs/`
- image file from local path, or GCS fallback
- model weights from GCS when cache miss happens

### Write side

The service currently writes to:

- local runtime folders
- local model cache
- local log file
- Roboflow response JSON files

### Future write side

Configured in YAML but not implemented yet:

- final result upload to GCS
- final result write to BigQuery

---

## 12. Detailed Class Responsibilities

### `PubSubConsumer`

File: [app/core/consumer.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\core\consumer.py)

Responsibilities:

- subscribe to Pub/Sub
- receive raw message bytes
- call `EventHandler.process(...)`
- `ack()` on success or permanent message format issues
- `nack()` on retryable failures

### `EventHandler`

File: [app/core/event_handler.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\core\event_handler.py)

Responsibilities:

- decode JSON
- validate event payload
- create `ImageReadyEvent`
- call orchestrator

### `PipelineOrchestrator`

File: [app/core/pipeline_orchestrator.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\core\pipeline_orchestrator.py)

Responsibilities:

- load YAML for machine
- create working directory
- resolve image path
- create `ExecutionContext`
- loop through stages in order

### `ExecutionContext`

File: [app/core/execution_context.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\core\execution_context.py)

Holds runtime state such as:

- original event
- pipeline config
- original input path
- current input path
- working directory
- stage results

### `StageExecutor`

File: [app/core/stage_executor.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\core\stage_executor.py)

Responsibilities:

1. Validate required stage handoff
2. Run preprocessing
3. Prepare artifacts
4. Invoke correct model runner
5. Build stage record
6. Update next input if stage output requires it

### `PreprocessingEngine`

File: [app/engines/preprocessing_engine.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\engines\preprocessing_engine.py)

Responsibilities:

- run YAML preprocessing in order
- save preprocessed image outputs
- preserve normalized array for classifier

### `ModelArtifactService`

File: [app/services/model_artifact_service.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\services\model_artifact_service.py)

Responsibilities:

- detect cache hit
- download missing model files from GCS
- return local artifact paths

### `ModelRunnerRegistry`

File: [app/models/registry.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\models\registry.py)

Responsibilities:

- map framework name to runner object

Current registrations:

- `ultralytics`
- `pytorch`
- `roboflow`

---

## 13. Stage Execution Lifecycle

```mermaid
flowchart TD
    A["StageExecutor.execute(stage, context)"] --> B{"Previous stage required next_input?"}
    B -- "Yes, but missing" --> C["Create skipped StageExecutionRecord"]
    B -- "No / available" --> D["Run preprocessing"]
    D --> E["Prepare model artifacts"]
    E --> F{"Model runner exists?"}
    F -- "No" --> G["Set status model_runner_not_implemented"]
    F -- "Yes" --> H["Call runner.run(...)"]
    H --> I["Read status and next_input_path"]
    I --> J["Create StageExecutionRecord"]
    J --> K{"Stage output next_input?"}
    K -- "Yes" --> L["Update context.current_input_path"]
    K -- "No" --> M["Keep current input unchanged"]
```

### StageExecutionRecord fields

Each stage writes a record containing:

| Field | Meaning |
|---|---|
| `stage_name` | Stage identifier |
| `input_path` | Input used for the stage |
| `resolved_input_path` | Current resolved input path |
| `preprocessed_path` | Final preprocessing output path |
| `model_output_path` | Output path that can become next stage input |
| `output_type` | Output type from YAML |
| `artifact_paths` | Cached model/class file paths |
| `metadata` | Full stage metadata, model result, and status |

---

## 14. Preprocessing Flow

### Implemented preprocessing operations

| Step name | Purpose |
|---|---|
| `original` | Save or use the original image |
| `exif_transpose` | Fix image orientation |
| `convert_color` | Convert image mode, usually to RGB |
| `resize_with_padding` | Resize and pad image to target size |
| `normalize` | Normalize image using mean/std values |

### How preprocessing output is used

- YOLO uses the image path
- ConvNeXt uses both the final image path and the in-memory normalized array
- Roboflow currently uses the preprocessed image path

---

## 15. Model and Workflow Execution

### 15.1 YOLO stage

File: [app/models/ultralytics_runner.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\models\ultralytics_runner.py)

Flow:

1. Load `.pt` model from cache
2. Run prediction with confidence threshold from YAML
3. Extract detections
4. Select best detection by confidence
5. Save `best_detection_debug_crop.png`
6. Run `mask_area_sanity_check`
7. If passed, save `best_detection_crop.png`
8. Return `next_input_path`

### YOLO outputs

- `detections`
- `best_detection`
- `next_input_path`
- status such as:
  - `completed_with_next_input`
  - `detections_failed_sanity_check`
  - `no_detections`

### 15.2 ConvNeXt stage

File: [app/models/pytorch_classification_runner.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\models\pytorch_classification_runner.py)

Flow:

1. Load class mapping YAML from cache
2. Load ConvNeXt checkpoint
3. Build tensor from normalized array
4. Run inference
5. Apply softmax
6. Return top predictions

### ConvNeXt outputs

- `predicted_class_id`
- `predicted_class_name`
- `top_predictions`
- `logits_shape`
- status `completed`

### 15.3 Roboflow stage

Files:

- [app/models/roboflow_runner.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\models\roboflow_runner.py)
- [app/services/roboflow_service.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\services\roboflow_service.py)

Flow:

1. Resolve API key from YAML or `.env`
2. Build Roboflow endpoint:
   - `https://serverless.roboflow.com/<workspace>/workflows/<workflow_id>`
3. Read image bytes
4. Encode image as base64
5. Send HTTP POST request
6. Save raw response to `roboflow_response.json`
7. Return summary and raw payload

### Roboflow outputs

- `workflow_output`
- `response_path`
- `summary`
- status `completed`

### Important note

Roboflow is not a locally downloaded model.
It is a remote workflow API call.
So this stage does not use `gcs_model_path`.

---

## 16. GCS Model Cache Flow

```mermaid
sequenceDiagram
    participant Stage as StageExecutor
    participant Cache as ModelArtifactService
    participant GCS as GCSService

    Stage->>Cache: prepare_stage_artifacts(mac_id, stage)
    Cache->>Cache: check local_storage/models/<mac_id>/<stage>/
    alt Cache hit
        Cache-->>Stage: local artifact path
    else Cache miss
        Cache->>GCS: download_file(bucket, blob, local_path)
        GCS-->>Cache: downloaded file
        Cache-->>Stage: local artifact path
    end
```

### Cache layout

`local_storage/models/<mac_id>/<stage_name>/`

Examples:

- YOLO `.pt` file
- ConvNeXt `.pth` file
- ConvNeXt class map YAML

---

## 17. Input Resolution Flow

The input image is resolved by [app/core/input_resolver.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\app\core\input_resolver.py).

Decision order:

1. If `image_local_path` exists, use it
2. Else parse `image_gcs_path`
3. Download image locally
4. Use downloaded image path

This makes the same code work:

- on VM with already-downloaded images
- in local development
- when local files are missing but GCS is available

---

## 18. Local Filesystem Write Layout

### Runtime directory

`local_storage/runtime/<mac_id>/<image_name>/`

Inside one run:

- `inputs/`
- `<stage_name>/preprocessing/`
- `<stage_name>/model_outputs/`

### Example runtime artifacts

- YOLO debug crop
- YOLO final crop
- normalized preprocessing image snapshot
- Roboflow response JSON

### Log directory

`local_storage/logs/`

Main log file:

- `inference_service.log`

### Ultralytics config directory

`local_storage/ultralytics/`

This avoids writes into blocked user profile directories.

---

## 19. Database Schema and Output Schema

### Important clarification

The project does not currently maintain its own application database schema.

There is no local SQL database and no ORM layer in the codebase today.

### What exists today

The YAML has an `output.bigquery_table` field, for example:

`{PROJECT_ID}.tempdb_dataset.bar_system_table`

This means the intended final storage target includes BigQuery.
However, the current code does not yet write structured pipeline results to BigQuery.

### Planned final output shape

Based on current stage results, a future result table will likely need fields such as:

| Field | Meaning |
|---|---|
| `event_id` | Unique event or image id |
| `mac_id` | Machine id |
| `image_local_path` | Local path used |
| `image_gcs_path` | GCS source path |
| `timestamp` | Event timestamp |
| `pipeline_status` | Final pipeline status |
| `yolo_status` | YOLO stage status |
| `yolo_class_name` | Best detection class |
| `yolo_confidence` | Best detection confidence |
| `yolo_crop_path` | Output crop path |
| `classifier_status` | Classification stage status |
| `predicted_class_name` | Top classification label |
| `predicted_class_id` | Top class id |
| `roboflow_status` | Roboflow stage status |
| `roboflow_response_path` | Saved response file |
| `created_at` | Processing time |

This is a proposed schema direction, not a currently implemented table contract.

---

## 20. Logging and Observability

### Current logging covers

- event processing start
- YAML load path
- stage dispatch
- preprocessing completion
- model cache hit/miss
- model runner start
- YOLO detections and sanity check
- ConvNeXt top predictions
- Roboflow request start and response/failure
- final stage status

### Why it matters

This logging is useful for:

- debugging
- demos
- proving stage execution happened
- showing why a stage was skipped or failed

---

## 21. Smoke Testing and Validation

Main local test file:

- [smoke_test_orchestrator.py](C:\Users\karan\OneDrive\Desktop\So Aire\inference_service\smoke_test_orchestrator.py)

What it does:

- clears broken proxy env vars
- creates full orchestrator stack
- runs multiple events
- uses images from more than one machine
- prints stage summary for each event

Example command:

```powershell
venv\Scripts\python.exe .\smoke_test_orchestrator.py
```

Secondary test:

```powershell
venv\Scripts\python.exe .\smoke_test_event_handler.py
```

---

## 22. Current Implemented Status

### Fully implemented

- Pub/Sub message intake
- typed event validation
- YAML parsing
- machine-specific pipeline execution
- preprocessing engine
- model artifact caching from GCS
- YOLO stage
- ConvNeXt stage
- Roboflow HTTP stage
- multi-event local smoke testing
- multi-machine local smoke testing

### Implemented but still being stabilized

- Roboflow configuration and workflow endpoint matching
- final graceful handling of Roboflow API failures

### Not implemented yet

- generic YAML postprocessing engine
- OCR runner
- final GCS result publishing
- final BigQuery writes
- formal automated test suite

---

## 23. Known Limitations

### 1. Output persistence is not complete

The pipeline executes stages and stores local artifacts, but it does not yet publish final results to the configured output targets.

### 2. BigQuery integration is only planned

The YAML mentions a BigQuery table, but the code does not write there yet.

### 3. Roboflow depends on correct workflow identifiers

If `workspace` or `workflow_id` is wrong, the stage will fail even when API key and network are correct.

### 4. Runtime folder naming is image-based

The working directory path uses image name, not a generated execution id.

---

## 24. Recommended Next Improvements

1. Add final result persistence to GCS and BigQuery
2. Add graceful stage-level error capture so one stage failure does not always stop the full smoke run
3. Implement a generic postprocessing engine based on YAML `postprocessing`
4. Add OCR or additional framework runners
5. Add proper automated unit and integration tests
6. Add an execution id separate from image file name

---

## 25. Quick Onboarding Summary

If you are new to this project, understand it in this order:

1. Read the event schema
2. Read one machine YAML
3. Read `main.py`
4. Read `pipeline_orchestrator.py`
5. Read `stage_executor.py`
6. Read `preprocessing_engine.py`
7. Read each model runner
8. Run `smoke_test_orchestrator.py`

That path gives the fastest full understanding of the system.

---

## 26. Final Summary

This service is a YAML-driven inference orchestrator.
It receives one event, finds the correct machine configuration, resolves the input image, runs preprocessing, loads cached or downloaded model artifacts, executes stage-specific runners, and stores local outputs and logs for inspection.

Today the strongest implemented path is:

- Pub/Sub event
- machine YAML load
- YOLO crop generation
- ConvNeXt classification
- Roboflow workflow call

The remaining work is mostly around:

- final result publishing
- more generalized postprocessing
- stronger error handling
- richer testing

