import os
import re
from typing import Any


PLACEHOLDER_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")


def resolve_env_placeholders(value: Any) -> Any:
    if isinstance(value, str):
        return PLACEHOLDER_PATTERN.sub(_replace_match, value)

    if isinstance(value, list):
        return [resolve_env_placeholders(item) for item in value]

    if isinstance(value, dict):
        return {
            key: resolve_env_placeholders(item_value)
            for key, item_value in value.items()
        }

    return value


def is_unresolved_placeholder(value: str) -> bool:
    return bool(PLACEHOLDER_PATTERN.fullmatch(value.strip()))


def _replace_match(match: re.Match[str]) -> str:
    variable_name = match.group(1)
    return os.getenv(variable_name, match.group(0))
