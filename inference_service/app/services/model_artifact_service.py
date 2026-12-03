import logging
from pathlib import Path
from typing import Dict

from app.schemas.pipeline_schema import StageConfig
from app.services.gcs_service import GCSService
from app.utils.gcs_path import parse_gcs_uri

logger = logging.getLogger(__name__)


class ModelArtifactService:
    def __init__(
        self,
        gcs_service: GCSService,
        base_dir: Path,
        download_enabled: bool = True,
    ) -> None:
        self.gcs_service = gcs_service
        self.base_dir = base_dir
        self.download_enabled = download_enabled

    def prepare_stage_artifacts(self, mac_id: str, stage: StageConfig) -> Dict[str, str]:
        if not stage.model:
            logger.info("Stage '%s' does not declare a model; skipping artifact prep", stage.stage)
            return {}

        artifacts: Dict[str, str] = {}
        stage_dir = self.base_dir / mac_id / stage.stage
        stage_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Preparing model artifacts for stage '%s' in cache directory '%s'",
            stage.stage,
            stage_dir,
        )

        if stage.model.gcs_model_path:
            local_path = stage_dir / Path(stage.model.gcs_model_path).name
            artifacts["model"] = str(
                self._download_if_needed(stage.model.gcs_model_path, local_path)
            )

        if stage.model.gcs_classes_path:
            local_path = stage_dir / Path(stage.model.gcs_classes_path).name
            artifacts["classes"] = str(
                self._download_if_needed(stage.model.gcs_classes_path, local_path)
            )

        return artifacts

    def _download_if_needed(self, gcs_uri: str, local_path: Path) -> Path:
        if local_path.exists():
            logger.info("Cache hit for artifact '%s'", local_path)
            return local_path

        if not self.download_enabled:
            logger.info(
                "Skipping artifact download for %s because download_enabled is False",
                gcs_uri,
            )
            return local_path

        bucket_name, blob_path = parse_gcs_uri(gcs_uri)
        logger.info(
            "Cache miss for artifact '%s'; downloading from gs://%s/%s",
            local_path,
            bucket_name,
            blob_path,
        )
        downloaded_path = self.gcs_service.download_file(bucket_name, blob_path, local_path)
        logger.info("Artifact download completed: '%s'", downloaded_path)
        return downloaded_path
