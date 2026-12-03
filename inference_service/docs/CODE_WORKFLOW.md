# Inference Service Code Workflow

## Purpose of This Document

This document explains how the inference service currently works in code.
It is written for:

- new developers joining the project
- teammates reviewing the repository without the full chat history
- future Codex sessions that need repo-level context

The goal is to explain the full path of one image through the service:

1. how the event is received
2. how the correct YAML config is loaded
3. how stages are executed
4. how models are downloaded and cached
5. how YOLO and ConvNeXt currently run
6. where outputs are stored
7. what is implemented and what is still pending

---

## Business Workflow

At a high level, the system is designed for multiple customer machines.
Each machine can have its own inference workflow.

Example:

- machine A may use `YOLO -> ConvNeXt -> Roboflow`
- machine B may use `OCR -> ConvNeXt -> Roboflow`

The machine-specific behavior is controlled by a YAML file in the `configs/` folder.

The inference service receives an event with:

- `mac_id`
- local image path
- GCS image path
- optional CSV path
- timestamp

The service uses `mac_id` to load the correct pipeline YAML and execute the stages defined there.

---

## Runtime Flow for One Image

The current runtime flow is:

1. A message is received from Pub/Sub
2. The message is parsed into a typed event object
3. The YAML config for that machine is loaded
4. A runtime `ExecutionContext` is created
5. Input image path is resolved
6. Each stage is executed in order
7. Preprocessing runs for the stage
8. Model artifacts are loaded from local cache or downloaded from GCS
9. The framework-specific model runner is invoked if implemented
10. Stage results are written into the execution context
11. If the stage produces `next_input`, that output becomes the next stage input

---

## Folder Structure

### `app/main.py`

This is the main application entrypoint.

It builds all major services and wires dependencies together:

- logger setup
- credentials loading
- GCS service
- YAML service
- input resolver
- preprocessing engine
- model artifact service
- model runner registry
- stage executor
- pipeline orchestrator
- event handler
- Pub/Sub consumer

This file is the dependency-composition layer of the project.

### `app/config/`

Contains runtime settings.

Important settings include:

- project id
- subscription id
- config directory
- local storage directories
- service account credentials file path
- Ultralytics local config directory

This layer centralizes environment-driven behavior.

### `app/core/`

Contains the main orchestration and runtime control flow.

- `consumer.py`
  Reads Pub/Sub events and forwards them to the event handler.

- `event_handler.py`
  Converts raw message bytes to a typed event and sends the event to the orchestrator.

- `input_resolver.py`
  Chooses the usable image source.
  It prefers `image_local_path`.
  If that local path is missing, it can fall back to `image_gcs_path`.

- `execution_context.py`
  Holds runtime state for a single event execution.

- `pipeline_orchestrator.py`
  Drives the stage-by-stage execution of a single event.

- `stage_executor.py`
  Runs one pipeline stage.

### `app/schemas/`

Contains typed schema objects.

- `event_schema.py`
  Defines the incoming event payload structure.

- `pipeline_schema.py`
  Defines typed YAML structures such as stage config, model config, output config, and preprocessing steps.

### `app/services/`

Contains integration services.

- `yaml_service.py`
  Loads machine YAML from `configs/`.

- `gcs_service.py`
  Downloads files or text from GCS.

- `google_auth_service.py`
  Loads the service-account credential file explicitly.

- `model_artifact_service.py`
  Resolves and caches model files locally.

### `app/engines/`

Contains reusable engines.

- `preprocessing_engine.py`
  Executes YAML-defined preprocessing steps.

### `app/models/`

Contains framework-specific model runners.

- `base.py`
  Base runner interface.

- `registry.py`
  Maps framework names to runner implementations.

- `ultralytics_runner.py`
  Runs YOLO inference with Ultralytics.

- `pytorch_classification_runner.py`
  Runs ConvNeXt classification with PyTorch + timm.

---

## Detailed Walkthrough of One Event

### 1. Application startup

`app/main.py` builds the runtime graph.

Important startup behavior:

- it loads service-account credentials explicitly from the configured JSON file
- it creates a GCS client with those credentials
- it creates a Pub/Sub subscriber client with the same credentials
- it registers implemented model runners:
  - `ultralytics`
  - `pytorch`

This is important because the project no longer relies on accidental local ADC behavior.

### 2. Event consumption

`PubSubConsumer` receives a message from the configured subscription.

Its callback:

- reads `message.data`
- passes it to `EventHandler.process(...)`
- acknowledges or nacks depending on the exception type

### 3. Event parsing

`EventHandler.process(...)`:

- decodes message bytes as JSON
- creates an `ImageReadyEvent`
- logs basic details
- hands the event to `PipelineOrchestrator.run(event)`

The typed event prevents downstream logic from depending on raw dictionaries.

### 4. YAML loading

`PipelineOrchestrator.run(...)`:

- calls `YAMLService.load_yaml(mac_id)`
- loads `configs/<mac_id>.yaml`
- converts YAML into a `PipelineConfig`

This means the service does not hardcode the machine workflow.
The YAML defines it.

### 5. Working directory creation

The orchestrator builds a runtime folder under:

`local_storage/runtime/<mac_id>/<image_name>/`

That folder stores runtime artifacts such as:

- preprocessing images
- model outputs
- debug crops

This makes local inspection easy.

### 6. Input resolution

`InputResolver.resolve(...)`:

- first checks if the incoming `image_local_path` exists
- if yes, it uses that file directly
- if not, it falls back to `image_gcs_path` and downloads the image locally

This allows the same code to work in:

- VM execution
- local testing
- fallback GCS scenarios

### 7. ExecutionContext creation

The orchestrator creates an `ExecutionContext`.

This object tracks:

- the event
- the parsed pipeline config
- the original input path
- the current working input path
- the runtime working directory
- stage results

This is the shared mutable state across stages.

### 8. Stage-by-stage execution

The orchestrator loops through each stage in the YAML pipeline.

For each stage, it calls:

`StageExecutor.execute(stage, context, previous_stage=...)`

The `previous_stage` is passed so the executor can enforce stage chaining rules.

---

## How StageExecutor Works

`StageExecutor` is the main single-stage runtime unit.

For a model stage, it does these things in order.

### Step A: validate stage handoff

If the previous stage declared `next_input: true`, then this stage expects the previous stage to generate a model output path.

If that output is missing, this stage is skipped with a clear status such as:

`missing_required_stage_input:<stage_name>`

This is important because classification should not silently run on the wrong image.

### Step B: preprocessing

It runs the stage preprocessing list through `PreprocessingEngine`.

The preprocessed outputs are stored inside:

`<working_directory>/<stage_name>/preprocessing/`

### Step C: model artifacts

It asks `ModelArtifactService` to prepare model files for the stage.

This service:

- checks local cache first
- downloads missing artifacts from GCS
- returns local artifact paths

Artifacts are stored under:

`local_storage/models/<mac_id>/<stage_name>/`

### Step D: model execution

If a runner exists for the stage’s framework, the executor calls it.

Current supported runners:

- `ultralytics`
- `pytorch`

If no runner exists, the stage status becomes:

`model_runner_not_implemented:<framework>`

### Step E: update stage results

The executor writes a `StageExecutionRecord` into the execution context.

That record contains:

- stage name
- input path
- preprocessed path
- model output path
- artifact paths
- structured metadata
- status

### Step F: next input propagation

If the stage is configured with `next_input: true` and a model output path is produced, the executor updates:

`context.current_input_path`

That becomes the next stage’s input.

---

## How PreprocessingEngine Works

`PreprocessingEngine` is YAML-driven.

It runs the listed preprocessing steps in order.

Currently implemented steps:

- `original`
- `exif_transpose`
- `convert_color`
- `resize_with_padding`
- `normalize`

### Important behavior

- it saves the final image output for the stage
- it stores metadata about each preprocessing step
- for classification it also keeps the normalized NumPy array in memory

That normalized array is used by the PyTorch classification runner.

---

## How YOLO Inference Works

The first stage in the sample YAML is `yolo_detection`.

This stage uses:

- framework: `ultralytics`
- model artifact: `yolo-best-bottle-seg.pt`

### What `UltralyticsModelRunner` does

1. Load the YOLO model from local cache
2. Run `model.predict(...)`
3. Extract detections
4. Compute:
   - bbox
   - confidence
   - class id
   - class name
   - mask area pixels
5. Choose the best detection by confidence
6. Save a debug crop of that best detection
7. Apply the YAML `mask_area_sanity_check`
8. If the sanity check passes:
   - save `best_detection_crop.png`
   - expose that crop as `next_input_path`

### Important debug behavior

Even if the sanity check fails, the runner now saves:

`best_detection_debug_crop.png`

This gives a visual proof image for debugging/demo purposes.

### YOLO output folder

For one image run:

`local_storage/runtime/<mac_id>/<image_name>/yolo_detection/model_outputs/`

You may see:

- `best_detection_debug_crop.png`
- `best_detection_crop.png` if sanity check passes

---

## How ConvNeXt Classification Works

The second stage in the sample YAML is `convnext_classification`.

This stage uses:

- framework: `pytorch`
- model artifact: `convnextB-test-177.pth`
- class mapping artifact: `convnextB-test-177_class_mapping.yaml`

### Why timm is used

The checkpoint did not match torchvision naming.
It matched timm’s ConvNeXt layout exactly.

So the classification runner creates:

`timm.create_model("convnext_base", pretrained=False, num_classes=177)`

and loads the checkpoint state dict into it.

### What `PyTorchClassificationRunner` does

1. Load class mapping YAML
2. Load the ConvNeXt model from the `.pth` file
3. Build a tensor from the normalized preprocessing output
4. Run a forward pass
5. Compute softmax probabilities
6. Extract top predictions
7. Return:
   - predicted class id
   - predicted class name
   - top-5 predictions

### Important safety rule

Classification should only run when YOLO produced a valid crop.

If YOLO did not generate `next_input_path`, the classifier stage is skipped with:

`missing_required_stage_input:yolo_detection`

This prevents accidental classification of the full original image.

---

## How Roboflow Stage Works Right Now

The third stage in the sample YAML is `roboflow_detection`.

At the moment:

- preprocessing runs
- artifact prep logic runs if needed
- there is no model runner implementation yet

So the stage status becomes:

`model_runner_not_implemented:roboflow`

This is intentional and honest.

---

## Current Smoke Test Files

### `smoke_test_orchestrator.py`

This is the most useful local demo script right now.

It:

- clears broken proxy vars for local execution
- loads service-account credentials explicitly
- builds the full orchestrator stack
- runs 3 sample events
- prints a summary for each event
- also writes full logs to the standard log file

### `smoke_test_event_handler.py`

This tests the handler entrypoint path instead of calling the orchestrator directly.

---

## Current Logging Behavior

Logs are written to:

`local_storage/logs/inference_service.log`

Important logging includes:

- YAML load path
- stage start
- preprocessing completion
- cache hit / cache miss
- model runner invocation
- YOLO detections
- YOLO sanity-check result
- crop save path
- classification predictions
- stage final status

This is useful for demos, debugging, and operational traceability.

---

## Current Runtime Artifacts

### Model cache

`local_storage/models/<mac_id>/<stage_name>/`

Examples:

- YOLO model
- ConvNeXt checkpoint
- ConvNeXt class mapping

### Per-run runtime outputs

`local_storage/runtime/<mac_id>/<image_name>/`

Inside each stage folder you may see:

- `preprocessing/`
- `model_outputs/`

For YOLO specifically:

- `best_detection_debug_crop.png`
- `best_detection_crop.png` if the stage passes sanity check

---

## Important Design Decisions

### 1. Explicit credentials

The service now loads the service-account JSON explicitly instead of relying on whatever ADC might exist on the local machine.

This makes GCS and Pub/Sub behavior deterministic.

### 2. YAML-driven machine behavior

Machine differences are encoded in YAML, not hardcoded in the application.

### 3. Model runners by framework

Framework-specific logic is isolated behind runner classes.

This keeps the stage executor generic.

### 4. Guarded stage chaining

If a stage is supposed to produce `next_input`, downstream stages do not silently proceed without it.

This protects data correctness.

### 5. Runtime visibility

Debug crops, logs, and stage output folders are intentionally stored on disk for inspection.

---

## Current Status Summary

### Implemented

- Pub/Sub consumer
- typed event parsing
- YAML loading
- typed pipeline config
- execution context
- input resolution
- preprocessing engine
- GCS model artifact caching
- explicit service-account auth
- Ultralytics YOLO runner
- PyTorch ConvNeXt runner
- 3-event local smoke test
- detailed logging
- debug crop saving

### Partially implemented

- stage chaining works for YOLO -> ConvNeXt
- Roboflow stage structure exists, but runner is not implemented

### Not implemented yet

- Roboflow model runner
- OCR runner
- generic postprocessing engine for all YAML postprocessing steps
- result publishing/output persistence to final destination
- broader automated test suite

---

## Known Practical Notes

### Proxy issue

Some local environments may have broken proxy variables set.
The smoke tests explicitly clear:

- `HTTP_PROXY`
- `HTTPS_PROXY`
- `ALL_PROXY`
- `GIT_HTTP_PROXY`
- `GIT_HTTPS_PROXY`

This was required to make GCS access work reliably in local runs.

### Current sample YAML threshold

The current `mask_area_sanity_check.min_ratio` in the sample YAML was relaxed for testing so YOLO crops can pass through to ConvNeXt more easily during local validation.

---

## Recommended Next Development Steps

1. Implement the Roboflow runner
2. Add a generic postprocessing engine for YAML `postprocessing`
3. Persist final per-stage / final pipeline results in a structured format
4. Add proper unit/integration tests
5. Add machine-specific sample events and fixture datasets

---

## Quick Demo Command

Run:

```powershell
venv\Scripts\python.exe .\smoke_test_orchestrator.py
```

This will:

- process 3 events
- run YOLO
- run ConvNeXt when YOLO produces a crop
- print stage summaries
- save debug crops
- write detailed logs

---

## Final Note

This document explains the repository as it exists now.
If future changes modify stage behavior, model runners, or config assumptions, this file should be updated together with the code.
