"""Read nlp/config/settings.yaml, where every value tuned on the development set lives."""
from functools import lru_cache
from pathlib import Path

import yaml

NLP_ROOT = Path(__file__).resolve().parent
SETTINGS_FILE = NLP_ROOT / "config" / "settings.yaml"


@lru_cache(maxsize=4)
def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def settings() -> dict:
    return load_yaml(SETTINGS_FILE)


def config_path(relative: str) -> Path:
    """A path written in settings.yaml, relative to nlp/ (e.g. prompts/extract_v1.md)."""
    return NLP_ROOT / relative
