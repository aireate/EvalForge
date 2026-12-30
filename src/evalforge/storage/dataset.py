"""Dataset loader supporting JSON, JSONL, and YAML benchmark task suites."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from evalforge.core.models import TaskSpec


def load_tasks(path: str | Path) -> list[TaskSpec]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    text = file_path.read_text(encoding="utf-8")

    if suffix == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    elif suffix in {".yaml", ".yml"}:
        loaded = yaml.safe_load(text)
        items = loaded["tasks"] if isinstance(loaded, dict) and "tasks" in loaded else loaded
    elif suffix == ".json":
        loaded = json.loads(text)
        items = loaded["tasks"] if isinstance(loaded, dict) and "tasks" in loaded else loaded
    else:
        raise ValueError(f"Unsupported dataset extension: {suffix}")

    return [TaskSpec.model_validate(item) for item in items]
