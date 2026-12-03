import os
import yaml
import logging

from app.config.settings import CONFIG_DIR
from app.schemas.pipeline_schema import PipelineConfig

logger = logging.getLogger(__name__)


class YAMLService:
    def __init__(self):
        self.config_dir = CONFIG_DIR

    def _get_yaml_path(self, mac_id: str) -> str:
        return os.path.join(self.config_dir, f"{mac_id}.yaml")

    def load_yaml(self, mac_id: str) -> PipelineConfig:
        yaml_path = self._get_yaml_path(mac_id)

        logger.info(f"Loading YAML from: {yaml_path}")

        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"YAML not found for MAC ID: {mac_id}")

        with open(yaml_path, "r") as file:
            config = yaml.safe_load(file)

        logger.info(f"YAML loaded successfully for {mac_id}")
        return PipelineConfig.from_dict(config)
