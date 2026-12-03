import json
import logging
import re
from pathlib import Path

from app.core.pipeline_orchestrator import PipelineOrchestrator
from app.schemas.event_schema import ImageReadyEvent
from app.services.bigquery_service import BigQueryService
from app.services.pipeline_result_builder import PipelineResultBuilder

logger = logging.getLogger(__name__)
IMAGE_MACHINE_CODE_PATTERN = re.compile(
    r"(?:^|_)MC(?P<machine_code>[A-Fa-f0-9]{12})(?:_|$)"
)


class EventHandler:
    def __init__(
        self,
        orchestrator: PipelineOrchestrator,
        bigquery_service: BigQueryService | None = None,
        result_builder: PipelineResultBuilder | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.bigquery_service = bigquery_service
        self.result_builder = result_builder

    def process(self, message_data: bytes) -> None:
        try:
            payload = json.loads(message_data.decode("utf-8"))
            event = ImageReadyEvent.from_dict(payload)

            logger.info("Processing event for MAC ID: %s", event.mac_id)
            logger.info("Image path: %s", event.image_local_path)

            context = self.orchestrator.run(event)
            logger.info(
                "Pipeline completed for MAC ID: %s with %s prepared stage(s)",
                event.mac_id,
                len(context.stage_results),
            )
            self._write_bigquery_result(context)

        except json.JSONDecodeError as exc:
            raise ValueError("Invalid JSON message") from exc

    def _write_bigquery_result(self, context) -> None:
        if not self.bigquery_service or not self.result_builder:
            return

        machine_id = self._resolve_machine_id(context)
        row = self.result_builder.build_bigquery_row(
            context,
            machine_id=machine_id,
        )
        self.bigquery_service.insert_row(row)

    def _resolve_machine_id(self, context) -> str | None:
        if not self.bigquery_service:
            return None

        for mac_id in self._machine_id_lookup_candidates(context):
            machine_id = self.bigquery_service.get_machine_id_by_mac_id(mac_id)
            if machine_id:
                return machine_id

        logger.info(
            "No machine_id resolved for event mac_id '%s'",
            context.event.mac_id,
        )
        return None

    def _machine_id_lookup_candidates(self, context) -> list[str]:
        candidates = [context.event.mac_id]
        image_mac_id = self._extract_device_table_mac_id(context.event.image_local_path)
        if image_mac_id:
            candidates.append(image_mac_id)

        unique_candidates = []
        for candidate in candidates:
            if candidate and candidate not in unique_candidates:
                unique_candidates.append(candidate)
        return unique_candidates

    def _extract_device_table_mac_id(self, image_path: str) -> str | None:
        image_name = Path(image_path).name
        match = IMAGE_MACHINE_CODE_PATTERN.search(image_name)
        if not match:
            return None

        machine_code = match.group("machine_code").upper()
        hyphenated_mac = "-".join(
            machine_code[index : index + 2]
            for index in range(0, len(machine_code), 2)
        )
        return f"WMS_{hyphenated_mac}"
