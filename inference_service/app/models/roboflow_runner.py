import json
import logging
from pathlib import Path
from typing import Any, Dict

from app.models.base import BaseModelRunner
from app.schemas.pipeline_schema import StageConfig
from app.services.roboflow_service import RoboflowService

logger = logging.getLogger(__name__)


class RoboflowWorkflowRunner(BaseModelRunner):
    framework = "roboflow"

    def __init__(self, roboflow_service: RoboflowService) -> None:
        self.roboflow_service = roboflow_service

    def run(
        self,
        stage: StageConfig,
        image_path: Path,
        artifact_paths: Dict[str, str],
        output_dir: Path,
        preprocessing_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not stage.model:
            raise ValueError(f"Stage '{stage.stage}' is missing model configuration")

        output_dir.mkdir(parents=True, exist_ok=True)
        api_url = stage.model.api_url or "https://serverless.roboflow.com"
        workspace_name = stage.model.workspace or ""
        workflow_id = stage.model.workflow_id or ""

        logger.info(
            "Roboflow stage '%s' invoking workflow '%s/%s' via '%s'",
            stage.stage,
            workspace_name,
            workflow_id,
            api_url,
        )
        raw_response = self.roboflow_service.run_workflow(
            api_url=api_url,
            api_key=stage.model.api_key,
            workspace_name=workspace_name,
            workflow_id=workflow_id,
            image_path=image_path,
        )

        response_path = output_dir / "roboflow_response.json"
        with open(response_path, "w", encoding="utf-8") as file:
            json.dump(raw_response, file, indent=2, default=str)

        summary = self._build_summary(raw_response)
        logger.info(
            "Roboflow stage '%s' completed with %s workflow output item(s)",
            stage.stage,
            summary["output_count"],
        )
        logger.info(
            "Roboflow stage '%s' saved response to '%s'",
            stage.stage,
            response_path,
        )

        return {
            "status": "completed",
            "workflow_output": raw_response,
            "response_path": str(response_path),
            "summary": summary,
            "next_input_path": None,
        }

    def _build_summary(self, raw_response: Any) -> Dict[str, Any]:
        if isinstance(raw_response, list):
            output_count = len(raw_response)
            first_keys = (
                list(raw_response[0].keys())
                if raw_response and isinstance(raw_response[0], dict)
                else []
            )
            return {
                "output_count": output_count,
                "response_type": "list",
                "first_item_keys": first_keys,
            }

        if isinstance(raw_response, dict):
            return {
                "output_count": 1,
                "response_type": "dict",
                "top_level_keys": list(raw_response.keys()),
            }

        return {
            "output_count": 1,
            "response_type": type(raw_response).__name__,
        }
