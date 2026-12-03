import logging
from pathlib import Path

from app.core.execution_context import ExecutionContext
from app.core.input_resolver import InputResolver
from app.core.stage_executor import StageExecutor
from app.schemas.event_schema import ImageReadyEvent
from app.services.yaml_service import YAMLService

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    def __init__(
        self,
        yaml_service: YAMLService,
        input_resolver: InputResolver,
        stage_executor: StageExecutor,
        runtime_base_dir: Path,
    ) -> None:
        self.yaml_service = yaml_service
        self.input_resolver = input_resolver
        self.stage_executor = stage_executor
        self.runtime_base_dir = runtime_base_dir

    def run(self, event: ImageReadyEvent) -> ExecutionContext:
        pipeline_config = self.yaml_service.load_yaml(event.mac_id)
        working_directory = self._build_working_directory(event)
        input_directory = working_directory / "inputs"
        input_directory.mkdir(parents=True, exist_ok=True)

        resolved_input_path = self.input_resolver.resolve(event, input_directory)

        context = ExecutionContext(
            event=event,
            pipeline_config=pipeline_config,
            original_input_path=str(resolved_input_path),
            current_input_path=str(resolved_input_path),
            working_directory=working_directory,
        )

        logger.info(
            "Starting pipeline for mac_id=%s with %s stage(s)",
            event.mac_id,
            len(pipeline_config.pipeline),
        )

        previous_stage = None
        for stage in pipeline_config.pipeline:
            logger.info("Dispatching stage '%s'", stage.stage)
            record = self.stage_executor.execute(stage, context, previous_stage=previous_stage)
            context.add_stage_result(record)
            previous_stage = stage

        return context

    def _build_working_directory(self, event: ImageReadyEvent) -> Path:
        image_name = Path(event.image_local_path).stem or "image"
        working_directory = self.runtime_base_dir / event.mac_id / image_name
        working_directory.mkdir(parents=True, exist_ok=True)
        return working_directory
