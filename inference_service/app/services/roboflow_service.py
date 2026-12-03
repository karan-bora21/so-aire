import logging
import json
import base64
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from app.config.settings import ROBOFLOW_API_KEY
from app.utils.env import is_unresolved_placeholder

logger = logging.getLogger(__name__)


class RoboflowService:
    def run_workflow(
        self,
        api_url: str,
        api_key: str | None,
        workspace_name: str,
        workflow_id: str,
        image_path: Path,
    ) -> Any:
        resolved_api_key = (api_key or ROBOFLOW_API_KEY or "").strip()
        if not resolved_api_key or is_unresolved_placeholder(resolved_api_key):
            raise ValueError(
                "Roboflow API key is missing. Set ROBOFLOW_API_KEY in the environment or YAML."
            )

        if not workspace_name:
            raise ValueError("Roboflow workspace name is required")

        if not workflow_id:
            raise ValueError("Roboflow workflow_id is required")

        endpoint = self._build_endpoint(
            api_url=api_url,
            workspace_name=workspace_name,
            workflow_id=workflow_id,
        )
        payload = self._build_payload(
            api_key=resolved_api_key,
            image_path=image_path,
        )
        logger.info(
            "Calling Roboflow workflow '%s/%s' with image '%s'",
            workspace_name,
            workflow_id,
            image_path,
        )
        return self._post_json(endpoint=endpoint, payload=payload)

    def _build_endpoint(self, api_url: str, workspace_name: str, workflow_id: str) -> str:
        base_url = api_url.rstrip("/")
        return (
            f"{base_url}/{quote(workspace_name, safe='')}"
            f"/workflows/{quote(workflow_id, safe='')}"
        )

    def _build_payload(self, api_key: str, image_path: Path) -> dict[str, Any]:
        with open(image_path, "rb") as image_file:
            encoded_image = base64.b64encode(image_file.read()).decode("utf-8")

        return {
            "api_key": api_key,
            "inputs": {
                "image": {
                    "type": "base64",
                    "value": encoded_image,
                }
            },
            "use_cache": True,
        }

    def _post_json(self, endpoint: str, payload: dict[str, Any]) -> Any:
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/136.0.0.0 Safari/537.36"
                ),
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            response_body = exc.read().decode("utf-8", errors="replace")
            logger.error(
                "Roboflow workflow request failed with HTTP %s: %s",
                exc.code,
                response_body,
            )
            raise RuntimeError(
                f"Roboflow workflow request failed with HTTP {exc.code}: {response_body}"
            ) from exc
        except URLError as exc:
            logger.error("Roboflow workflow request failed: %s", exc)
            raise RuntimeError(f"Roboflow workflow request failed: {exc}") from exc
