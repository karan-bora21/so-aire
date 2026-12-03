import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from app.core.execution_context import ExecutionContext
from app.schemas.pipeline_schema import StageConfig


DATE_PATTERN = re.compile(r"(?:^|_)DT(?P<date>\d{8})(?:_|$)")


class PipelineResultBuilder:
    def build_bigquery_row(
        self,
        context: ExecutionContext,
        status: str = "completed",
        machine_id: str | None = None,
    ) -> Dict[str, Any]:
        classification_stage = self._find_stage_by_name(
            context,
            "convnext_classification",
        )
        classification_record = context.stage_results.get("convnext_classification")
        model_result = {}
        if classification_record:
            model_result = classification_record.metadata.get("model_result") or {}

        top_prediction = self._get_top_prediction(model_result)

        return {
            "mac_id": context.event.mac_id,
            "date": self._extract_date(context.event.image_local_path),
            "image_path": context.event.image_gcs_path,
            "sku_name": model_result.get("predicted_class_name"),
            "lid_condition": "nothing",
            "sku_confidence": top_prediction.get("probability"),
            "lid_condition_confidence": 0.5,
            "predicted_time": datetime.now(timezone.utc)
            .replace(tzinfo=None)
            .isoformat(timespec="seconds"),
            "model_used": self._get_model_path(classification_stage),
            "status": status,
            "qr_code": None,
            "machine_id": machine_id,
        }

    def build_incomplete_bigquery_row(
        self,
        context: ExecutionContext,
        machine_id: str | None = None,
    ) -> Dict[str, Any]:
        return self.build_bigquery_row(
            context=context,
            status="incomplete",
            machine_id=machine_id,
        )

    def _find_stage_by_name(
        self,
        context: ExecutionContext,
        stage_name: str,
    ) -> StageConfig | None:
        for stage in context.pipeline_config.pipeline:
            if stage.stage == stage_name:
                return stage
        return None

    def _get_top_prediction(self, model_result: Dict[str, Any]) -> Dict[str, Any]:
        top_predictions = model_result.get("top_predictions") or []
        if not top_predictions:
            return {}
        return top_predictions[0]

    def _get_model_path(self, stage: StageConfig | None) -> str | None:
        if not stage or not stage.model:
            return None
        return stage.model.gcs_model_path

    def _extract_date(self, image_path: str) -> str | None:
        image_name = Path(image_path).name
        match = DATE_PATTERN.search(image_name)
        if not match:
            return None

        raw_date = match.group("date")
        return f"{raw_date[0:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
