"""Per-machine settings in data/settings.json (for now: which scene is active)."""

import json
import os
from pathlib import Path
from typing import Any


class SettingsError(ValueError):
    """settings.json can't be read."""


def load_settings(path: Path) -> dict[str, Any]:
    """The saved settings, {} if there are none, or SettingsError if the file is broken."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SettingsError(f"{path} is not valid JSON ({exc}); fix or delete it") from exc
    if not isinstance(data, dict):
        raise SettingsError(f"{path} must hold a JSON object; fix or delete it")
    return data


def update_settings(path: Path, **values: Any) -> dict[str, Any]:
    """Merge values into the saved settings, keeping everything else."""
    data = load_settings(path)
    data.update(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return data
