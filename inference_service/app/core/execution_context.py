from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from app.schemas.event_schema import ImageReadyEvent
from app.schemas.pipeline_schema import PipelineConfig


@dataclass
class StageExecutionRecord:
    stage_name: str
    input_path: Optional[str] = None
    resolved_input_path: Optional[str] = None
    preprocessed_path: Optional[str] = None
    model_output_path: Optional[str] = None
    output_type: Optional[str] = None
    artifact_paths: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionContext:
    event: ImageReadyEvent
    pipeline_config: PipelineConfig
    original_input_path: Optional[str]
    current_input_path: Optional[str]
    working_directory: Path
    stage_results: Dict[str, StageExecutionRecord] = field(default_factory=dict)
    downloaded_artifacts: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def set_current_input(self, path: str) -> None:
        self.current_input_path = path

    def add_stage_result(self, record: StageExecutionRecord) -> None:
        self.stage_results[record.stage_name] = record
