import json
import os
from pathlib import Path

from app.config.settings import (
    BIGQUERY_TABLE_ID,
    CUSTOMER_DEVICE_TABLE_ID,
    GOOGLE_CREDENTIALS_PATH,
    LOCAL_MODEL_DIR,
    LOCAL_RUNTIME_DIR,
    PROJECT_ID,
)
from app.core.event_handler import EventHandler
from app.core.input_resolver import InputResolver
from app.core.pipeline_orchestrator import PipelineOrchestrator
from app.core.stage_executor import StageExecutor
from app.engines.preprocessing_engine import PreprocessingEngine
from app.models.registry import ModelRunnerRegistry
from app.models.pytorch_classification_runner import PyTorchClassificationRunner
from app.models.roboflow_runner import RoboflowWorkflowRunner
from app.models.ultralytics_runner import UltralyticsModelRunner
from app.services.bigquery_service import BigQueryService
from app.services.gcs_service import GCSService
from app.services.google_auth_service import GoogleAuthService
from app.services.model_artifact_service import ModelArtifactService
from app.services.pipeline_result_builder import PipelineResultBuilder
from app.services.roboflow_service import RoboflowService
from app.services.yaml_service import YAMLService
from app.utils.logger import setup_logger


def build_handler() -> EventHandler:
    credentials = GoogleAuthService(GOOGLE_CREDENTIALS_PATH).load_credentials()
    gcs_service = GCSService(project_id=PROJECT_ID, credentials=credentials)
    bigquery_service = BigQueryService(
        project_id=PROJECT_ID,
        credentials=credentials,
        table_id=BIGQUERY_TABLE_ID,
        device_table_id=CUSTOMER_DEVICE_TABLE_ID,
    )

    orchestrator = PipelineOrchestrator(
        yaml_service=YAMLService(),
        input_resolver=InputResolver(gcs_service),
        stage_executor=StageExecutor(
            preprocessing_engine=PreprocessingEngine(),
            model_artifact_service=ModelArtifactService(
                gcs_service=gcs_service,
                base_dir=LOCAL_MODEL_DIR,
            ),
            model_runner_registry=ModelRunnerRegistry(
                runners={
                    "ultralytics": UltralyticsModelRunner(),
                    "pytorch": PyTorchClassificationRunner(),
                    "roboflow": RoboflowWorkflowRunner(
                        roboflow_service=RoboflowService()
                    ),
                }
            ),
        ),
        runtime_base_dir=LOCAL_RUNTIME_DIR,
    )

    return EventHandler(
        orchestrator=orchestrator,
        bigquery_service=bigquery_service,
        result_builder=PipelineResultBuilder(),
    )


def build_payloads() -> list[tuple[str, dict]]:
    image_paths = [
        (
            "event-1",
            "1A-AA-11-22-9A-15",
            Path(
                "WMS_V3_2C-CF-67-ED-B7-8F_20250822_DT20250822_TM111414_MC2CCF67EDB78F_WT385_TC61.76_TX0_RN563_DW383.jpg"
            ).resolve(),
        ),
        (
            "event-2",
            "1A-AA-11-22-9A-15",
            Path(
                "DT20250915_TM001758_MC2CCF67EDB78F_WT445_TC56.38_TX0_RN381_DW447.jpg"
            ).resolve(),
        ),
        (
            "event-3",
            "1A-AA-11-22-9A-16",
            Path(
                "WMS_V3_2C-CF-67-ED-B1-62_20250812_DT20250729_TM110247_MC88A29E0E1F13_WT502_TC37_TX30_RN690_DW506.jpg"
            ).resolve(),
        ),
        (
            "event-4",
            "1A-AA-11-22-9A-16",
            Path(
                "DT20251030_TM100612_MC2CCF67EDB162_WT887_TC55.84_TX0_RN67_DW887.jpg"
            ).resolve(),
        ),
    ]

    payloads = []
    for index, (event_name, mac_id, image_path) in enumerate(image_paths):
        payloads.append(
            (
                event_name,
                {
                    "event_type": "IMAGE_READY_FOR_PREPROCESSING",
                    "mac_id": mac_id,
                    "image_local_path": str(image_path),
                    "image_gcs_path": f"gs://dummy-bucket/{image_path.name}",
                    "csv_local_path": None,
                    "timestamp": f"2026-04-24T12:0{index}:00Z",
                },
            )
        )
    return payloads


def main() -> None:
    setup_logger()
    os.environ["HTTP_PROXY"] = ""
    os.environ["HTTPS_PROXY"] = ""
    os.environ["ALL_PROXY"] = ""
    os.environ["GIT_HTTP_PROXY"] = ""
    os.environ["GIT_HTTPS_PROXY"] = ""

    handler = build_handler()
    payloads = build_payloads()

    print(f"Running {len(payloads)} end-to-end event(s).")
    print(f"BigQuery table: {BIGQUERY_TABLE_ID}")

    for event_name, payload in payloads:
        print(f"Processing {event_name}: {payload['image_local_path']}")
        handler.process(json.dumps(payload).encode("utf-8"))
        print(f"{event_name}: completed and inserted into BigQuery")

    print("End-to-end smoke test passed.")


if __name__ == "__main__":
    main()
