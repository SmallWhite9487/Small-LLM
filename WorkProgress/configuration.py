import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "TrainingData" / "Config.json"


def load_config():
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Training configuration not found: {CONFIG_PATH}")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Training configuration must be a JSON object: {CONFIG_PATH}")
    return config


def resolve_config_path(path):
    configured_path = Path(path)
    if configured_path.is_absolute():
        return configured_path
    return PROJECT_ROOT / configured_path
