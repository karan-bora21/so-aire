import os
from pathlib import Path

from app.config.settings import GOOGLE_CREDENTIALS_PATH, LOCAL_MODEL_DIR, LOCAL_RUNTIME_DIR
from app.core.input_resolver import InputResolver
from app.core.pipeline_orchestrator import PipelineOrchestrator
from app.core.stage_executor import StageExecutor
from app.engines.preprocessing_engine import PreprocessingEngine
from app.models.registry import ModelRunnerRegistry
from app.models.pytorch_classification_runner import PyTorchClassificationRunner
from app.models.roboflow_runner import RoboflowWorkflowRunner
from app.models.ultralytics_runner import UltralyticsModelRunner
from app.schemas.event_schema import ImageReadyEvent
from app.services.gcs_service import GCSService
from app.services.google_auth_service import GoogleAuthService
from app.services.model_artifact_service import ModelArtifactService
from app.services.roboflow_service import RoboflowService
from app.services.yaml_service import YAMLService
from app.utils.logger import setup_logger


def build_orchestrator() -> PipelineOrchestrator:
    credentials = GoogleAuthService(GOOGLE_CREDENTIALS_PATH).load_credentials()
    gcs_service = GCSService(
        project_id="central-database-454408",
        credentials=credentials,
    )

    return PipelineOrchestrator(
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


def print_context_summary(event_name: str, context) -> None:
    print("")
    print(f"=== {event_name} ===")
    print(f"Resolved input path: {context.current_input_path}")
    print(f"Working directory: {context.working_directory}")
    print(f"Prepared stages: {list(context.stage_results.keys())}")
    for stage_name, stage_record in context.stage_results.items():
        print(
            f"{stage_name}: preprocessed={stage_record.preprocessed_path}, "
            f"model_output={stage_record.model_output_path}, "
            f"artifacts={stage_record.artifact_paths}, "
            f"status={stage_record.metadata.get('status')}"
        )


def main() -> None:
    setup_logger()
    os.environ["HTTP_PROXY"] = ""
    os.environ["HTTPS_PROXY"] = ""
    os.environ["ALL_PROXY"] = ""
    os.environ["GIT_HTTP_PROXY"] = ""
    os.environ["GIT_HTTPS_PROXY"] = ""

    orchestrator = build_orchestrator()
    image_paths = [
        Path(
            "WMS_V3_2C-CF-67-ED-B7-8F_20250822_DT20250822_TM111414_MC2CCF67EDB78F_WT385_TC61.76_TX0_RN563_DW383.jpg"
        ).resolve(),
        Path(
            "DT20250915_TM001758_MC2CCF67EDB78F_WT445_TC56.38_TX0_RN381_DW447.jpg"
        ).resolve(),
        Path(
            "WMS_V3_2C-CF-67-ED-B1-62_20250812_DT20250729_TM110247_MC88A29E0E1F13_WT502_TC37_TX30_RN690_DW506.jpg"
        ).resolve(),
        Path(
            "DT20251030_TM100612_MC2CCF67EDB162_WT887_TC55.84_TX0_RN67_DW887.jpg"
        ).resolve(),
    ]

    events = [
        (
            "event-1",
            ImageReadyEvent(
                event_type="IMAGE_READY_FOR_PREPROCESSING",
                mac_id="1A-AA-11-22-9A-15",
                image_local_path=str(image_paths[0]),
                image_gcs_path=f"gs://dummy-bucket/{image_paths[0].name}",
                csv_local_path=None,
                timestamp="2026-04-24T12:00:00Z",
            ),
        ),
        (
            "event-2",
            ImageReadyEvent(
                event_type="IMAGE_READY_FOR_PREPROCESSING",
                mac_id="1A-AA-11-22-9A-15",
                image_local_path=str(image_paths[1]),
                image_gcs_path=f"gs://dummy-bucket/{image_paths[1].name}",
                csv_local_path=None,
                timestamp="2026-04-24T12:01:00Z",
            ),
        ),
        (
            "event-3",
            ImageReadyEvent(
                event_type="IMAGE_READY_FOR_PREPROCESSING",
                mac_id="1A-AA-11-22-9A-16",
                image_local_path=str(image_paths[2]),
                image_gcs_path=f"gs://dummy-bucket/{image_paths[2].name}",
                csv_local_path=None,
                timestamp="2026-04-24T12:02:00Z",
            ),
        ),
        (
            "event-4",
            ImageReadyEvent(
                event_type="IMAGE_READY_FOR_PREPROCESSING",
                mac_id="1A-AA-11-22-9A-16",
                image_local_path=str(image_paths[3]),
                image_gcs_path=f"gs://dummy-bucket/{image_paths[3].name}",
                csv_local_path=None,
                timestamp="2026-04-24T12:03:00Z",
            ),
        ),
    ]

    print("Smoke test passed: running 4 events through the orchestrator.")
    for event_name, event in events:
        context = orchestrator.run(event)
        print_context_summary(event_name, context)


if __name__ == "__main__":
    main()
