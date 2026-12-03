import logging
from pathlib import Path

from app.core.execution_context import ExecutionContext, StageExecutionRecord
from app.engines.preprocessing_engine import PreprocessingEngine
from app.models.registry import ModelRunnerRegistry
from app.schemas.pipeline_schema import StageConfig
from app.services.model_artifact_service import ModelArtifactService

logger = logging.getLogger(__name__)


class StageExecutor:
    def __init__(
        self,
        preprocessing_engine: PreprocessingEngine,
        model_artifact_service: ModelArtifactService,
        model_runner_registry: ModelRunnerRegistry,
    ) -> None:
        self.preprocessing_engine = preprocessing_engine
        self.model_artifact_service = model_artifact_service
        self.model_runner_registry = model_runner_registry

    def execute(
        self,
        stage: StageConfig,
        context: ExecutionContext,
        previous_stage: StageConfig | None = None,
    ) -> StageExecutionRecord:
        if previous_stage and previous_stage.output and previous_stage.output.next_input:
            previous_record = context.stage_results.get(previous_stage.stage)
            if previous_record and not previous_record.model_output_path:
                status = f"missing_required_stage_input:{previous_stage.stage}"
                logger.info(
                    "Skipping stage '%s' because previous stage '%s' did not produce next_input",
                    stage.stage,
                    previous_stage.stage,
                )
                return StageExecutionRecord(
                    stage_name=stage.stage,
                    input_path=context.current_input_path,
                    resolved_input_path=context.current_input_path,
                    preprocessed_path=None,
                    model_output_path=None,
                    output_type=stage.output.type if stage.output else None,
                    artifact_paths={},
                    metadata={
                        "stage_type": stage.type,
                        "model_name": stage.model.name if stage.model else None,
                        "framework": stage.model.framework if stage.model else None,
                        "status": status,
                    },
                )

        logger.info(
            "Stage '%s' starting with input '%s'",
            stage.stage,
            context.current_input_path,
        )
        stage_output_dir = context.working_directory / stage.stage / "preprocessing"
        preprocessing_result = self.preprocessing_engine.run(
            image_path=Path(context.current_input_path),
            steps=stage.preprocessing,
            output_dir=stage_output_dir,
            save_intermediate=bool(
                context.pipeline_config.options.get("save_intermediate_images", False)
            ),
        )
        logger.info(
            "Stage '%s' preprocessing completed. Final preprocessed path: %s",
            stage.stage,
            preprocessing_result["final_path"] or context.current_input_path,
        )
        artifact_paths = self.model_artifact_service.prepare_stage_artifacts(
            mac_id=context.event.mac_id,
            stage=stage,
        )

        final_preprocessed_path = preprocessing_result["final_path"] or context.current_input_path
        model_result = None
        model_output_path = None
        status = "preprocessing_completed"

        if stage.model:
            runner = self.model_runner_registry.get(stage.model.framework)
            if runner:
                model_output_dir = context.working_directory / stage.stage / "model_outputs"
                logger.info(
                    "Stage '%s' invoking model runner for framework '%s'",
                    stage.stage,
                    stage.model.framework,
                )
                model_result = runner.run(
                    stage=stage,
                    image_path=Path(final_preprocessed_path),
                    artifact_paths=artifact_paths,
                    output_dir=model_output_dir,
                    preprocessing_result=preprocessing_result,
                )
                model_output_path = model_result.get("next_input_path")
                status = model_result.get("status", "model_completed")
                logger.info(
                    "Stage '%s' model execution finished with status '%s'",
                    stage.stage,
                    status,
                )
            else:
                status = f"model_runner_not_implemented:{stage.model.framework}"

        record = StageExecutionRecord(
            stage_name=stage.stage,
            input_path=context.current_input_path,
            resolved_input_path=context.current_input_path,
            preprocessed_path=final_preprocessed_path,
            model_output_path=model_output_path,
            output_type=stage.output.type if stage.output else None,
            artifact_paths=artifact_paths,
            metadata={
                "stage_type": stage.type,
                "preprocessing_steps": [step.name for step in stage.preprocessing],
                "model_name": stage.model.name if stage.model else None,
                "framework": stage.model.framework if stage.model else None,
                "preprocessing": preprocessing_result["metadata"],
                "model_result": model_result,
                "status": status,
            },
        )

        if stage.output and stage.output.next_input:
            if model_output_path:
                context.set_current_input(model_output_path)
                logger.info(
                    "Stage '%s' produced next_input '%s'",
                    stage.stage,
                    model_output_path,
                )
            else:
                logger.info(
                    "Stage '%s' expected to produce next_input but none was generated",
                    stage.stage,
                )

        logger.info(
            "Executed stage '%s' with status '%s'",
            stage.stage,
            status,
        )
        return record
