from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.utils.env import resolve_env_placeholders


@dataclass
class PreprocessingStepConfig:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PreprocessingStepConfig":
        name = data.get("name")
        if not name:
            raise ValueError("Preprocessing step is missing required field: name")

        params = {key: value for key, value in data.items() if key != "name"}
        return cls(name=name, params=params)


@dataclass
class ModelConfig:
    name: str
    framework: str
    gcs_model_path: Optional[str] = None
    gcs_classes_path: Optional[str] = None
    api_url: Optional[str] = None
    workspace: Optional[str] = None
    workflow_id: Optional[str] = None
    api_key: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        resolved_data = resolve_env_placeholders(data)
        name = resolved_data.get("name")
        framework = resolved_data.get("framework")

        if not name:
            raise ValueError("Model config is missing required field: name")

        if not framework:
            raise ValueError("Model config is missing required field: framework")

        known_fields = {
            "name",
            "framework",
            "gcs_model_path",
            "gcs_classes_path",
            "api_url",
            "workspace",
            "workflow_id",
            "api_key",
        }
        extra = {
            key: value for key, value in resolved_data.items() if key not in known_fields
        }

        return cls(
            name=name,
            framework=framework,
            gcs_model_path=resolved_data.get("gcs_model_path"),
            gcs_classes_path=resolved_data.get("gcs_classes_path"),
            api_url=resolved_data.get("api_url"),
            workspace=resolved_data.get("workspace"),
            workflow_id=resolved_data.get("workflow_id"),
            api_key=resolved_data.get("api_key"),
            extra=extra,
        )


@dataclass
class StageOutputConfig:
    type: str
    next_input: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StageOutputConfig":
        output_type = data.get("type")
        if not output_type:
            raise ValueError("Stage output config is missing required field: type")

        extra = {
            key: value for key, value in data.items() if key not in {"type", "next_input"}
        }
        return cls(
            type=output_type,
            next_input=bool(data.get("next_input", False)),
            extra=extra,
        )


@dataclass
class StageConfig:
    stage: str
    type: str
    preprocessing: List[PreprocessingStepConfig] = field(default_factory=list)
    model: Optional[ModelConfig] = None
    postprocessing: List[Dict[str, Any]] = field(default_factory=list)
    output: Optional[StageOutputConfig] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StageConfig":
        stage_name = data.get("stage")
        stage_type = data.get("type")

        if not stage_name:
            raise ValueError("Stage config is missing required field: stage")

        if not stage_type:
            raise ValueError(f"Stage '{stage_name}' is missing required field: type")

        preprocessing = [
            PreprocessingStepConfig.from_dict(step)
            for step in data.get("preprocessing", [])
        ]
        model = None
        if data.get("model"):
            model = ModelConfig.from_dict(data["model"])

        output = None
        if data.get("output"):
            output = StageOutputConfig.from_dict(data["output"])

        return cls(
            stage=stage_name,
            type=stage_type,
            preprocessing=preprocessing,
            model=model,
            postprocessing=data.get("postprocessing", []),
            output=output,
        )


@dataclass
class PipelineConfig:
    mac_id: str
    input_config: Dict[str, Any]
    pipeline: List[StageConfig]
    output_config: Dict[str, Any]
    options: Dict[str, Any]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PipelineConfig":
        mac_id = data.get("mac_id")
        if not mac_id:
            raise ValueError("Pipeline YAML is missing required field: mac_id")

        pipeline_data = data.get("pipeline")
        if not isinstance(pipeline_data, list):
            raise ValueError("Pipeline YAML field 'pipeline' must be a list")

        return cls(
            mac_id=mac_id,
            input_config=data.get("input", {}),
            pipeline=[StageConfig.from_dict(stage) for stage in pipeline_data],
            output_config=data.get("output", {}),
            options=data.get("options", {}),
        )
