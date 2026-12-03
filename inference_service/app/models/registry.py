from typing import Dict

from app.models.base import BaseModelRunner


class ModelRunnerRegistry:
    def __init__(self, runners: Dict[str, BaseModelRunner]):
        self.runners = runners

    def get(self, framework: str) -> BaseModelRunner | None:
        return self.runners.get(framework)
