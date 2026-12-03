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


def main() -> None:
    setup_logger()
    os.environ["HTTP_PROXY"] = ""
    os.environ["HTTPS_PROXY"] = ""
    os.environ["ALL_PROXY"] = ""
    os.environ["GIT_HTTP_PROXY"] = ""
    os.environ["GIT_HTTPS_PROXY"] = ""

    credentials = GoogleAuthService(GOOGLE_CREDENTIALS_PATH).load_credentials()
    gcs_service = GCSService(project_id=PROJECT_ID, credentials=credentials)
    bigquery_service = BigQueryService(
        project_id=PROJECT_ID,
        credentials=credentials,
        table_id=BIGQUERY_TABLE_ID,
        device_table_id=CUSTOMER_DEVICE_TABLE_ID,
    )
    payload = {
        "event_type": "IMAGE_READY_FOR_PREPROCESSING",
        "mac_id": "1A-AA-11-22-9A-15",
        "image_local_path": str(
            Path(
                "WMS_V3_2C-CF-67-ED-B7-8F_20250822_DT20250822_TM111414_MC2CCF67EDB78F_WT385_TC61.76_TX0_RN563_DW383.jpg"
            ).resolve()
        ),
        "image_gcs_path": "gs://dummy-bucket/dummy-object.jpg",
        "csv_local_path": None,
        "timestamp": "2026-04-19T12:00:00Z",
    }

    handler = EventHandler(
        orchestrator=PipelineOrchestrator(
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
        ),
        bigquery_service=bigquery_service,
        result_builder=PipelineResultBuilder(),
    )

    handler.process(json.dumps(payload).encode("utf-8"))

    print(
        "Smoke test passed: event handler processed the message and wrote to "
        f"{BIGQUERY_TABLE_ID}."
    )


if __name__ == "__main__":
    main()
