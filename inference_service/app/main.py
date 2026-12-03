import logging

from app.config.settings import (
    BIGQUERY_TABLE_ID,
    CUSTOMER_DEVICE_TABLE_ID,
    GOOGLE_CREDENTIALS_PATH,
    LOCAL_MODEL_DIR,
    LOCAL_RUNTIME_DIR,
    PROJECT_ID,
)
from app.core.consumer import PubSubConsumer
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

    logger = logging.getLogger(__name__)
    logger.info("Inference service starting...")

    auth_service = GoogleAuthService(credentials_path=GOOGLE_CREDENTIALS_PATH)
    credentials = auth_service.load_credentials()
    yaml_service = YAMLService()
    gcs_service = GCSService(project_id=PROJECT_ID, credentials=credentials)
    bigquery_service = BigQueryService(
        project_id=PROJECT_ID,
        credentials=credentials,
        table_id=BIGQUERY_TABLE_ID,
        device_table_id=CUSTOMER_DEVICE_TABLE_ID,
    )
    input_resolver = InputResolver(gcs_service=gcs_service)
    preprocessing_engine = PreprocessingEngine()
    model_artifact_service = ModelArtifactService(
        gcs_service=gcs_service,
        base_dir=LOCAL_MODEL_DIR,
    )
    model_runner_registry = ModelRunnerRegistry(
        runners={
            "ultralytics": UltralyticsModelRunner(),
            "pytorch": PyTorchClassificationRunner(),
            "roboflow": RoboflowWorkflowRunner(roboflow_service=RoboflowService()),
        }
    )
    stage_executor = StageExecutor(
        preprocessing_engine=preprocessing_engine,
        model_artifact_service=model_artifact_service,
        model_runner_registry=model_runner_registry,
    )
    orchestrator = PipelineOrchestrator(
        yaml_service=yaml_service,
        input_resolver=input_resolver,
        stage_executor=stage_executor,
        runtime_base_dir=LOCAL_RUNTIME_DIR,
    )
    event_handler = EventHandler(
        orchestrator=orchestrator,
        bigquery_service=bigquery_service,
        result_builder=PipelineResultBuilder(),
    )
    consumer = PubSubConsumer(event_handler=event_handler, credentials=credentials)

    consumer.start()


if __name__ == "__main__":
    main()
