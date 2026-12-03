from pathlib import Path
from typing import Any, Dict

from app.schemas.pipeline_schema import StageConfig


class BaseModelRunner:
    framework = ""

    def run(
        self,
        stage: StageConfig,
        image_path: Path,
        artifact_paths: Dict[str, str],
        output_dir: Path,
        preprocessing_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        raise NotImplementedError
