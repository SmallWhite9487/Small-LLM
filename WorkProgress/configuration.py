import json
import os
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "Configs"
CONFIG_SECTIONS = {
    "shared.json": ("crawler", "deployment"),
    "v1.json": ("pretraining", "sft", "rlhf"),
    "v1_5.json": ("pretraining_v1_5", "sft_v1_5", "rlhf_v1_5"),
}


class ConfigStore:
    def __init__(self, directory=CONFIG_DIR):
        self.directory = Path(directory)

    def read(self):
        config = {}
        for filename, sections in CONFIG_SECTIONS.items():
            path = self.directory / filename
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or set(data) != set(sections):
                raise ValueError(f"Configuration sections do not match {filename}: {path}")
            config.update(data)
        return config

    def write(self, config):
        current = self.read()
        if not isinstance(config, dict) or set(config) != set(current):
            raise ValueError("Configuration sections do not match the existing configuration.")
        changed = []
        staged = []
        try:
            for filename, sections in CONFIG_SECTIONS.items():
                if all(config[key] == current[key] for key in sections):
                    continue
                path = self.directory / filename
                data = {key: config[key] for key in sections}
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.directory,
                    prefix=filename + ".", suffix=".tmp", delete=False,
                ) as temporary:
                    staged.append(Path(temporary.name))
                    json.dump(data, temporary, ensure_ascii=False, indent=2)
                    temporary.write("\n")
                changed.append((path, staged[-1], path.read_bytes()))
            replaced = []
            try:
                for path, temporary, original in changed:
                    os.replace(temporary, path)
                    replaced.append((path, original))
            except OSError as error:
                try:
                    for path, original in reversed(replaced):
                        with tempfile.NamedTemporaryFile(
                            mode="wb", dir=self.directory, prefix=path.name + ".rollback.",
                            suffix=".tmp", delete=False,
                        ) as rollback:
                            staged.append(Path(rollback.name))
                            rollback.write(original)
                        os.replace(staged[-1], path)
                except OSError as rollback_error:
                    raise OSError(
                        f"Configuration save failed ({error}); rollback also failed ({rollback_error}). "
                        "Inspect the configuration files before continuing."
                    ) from rollback_error
                raise
        finally:
            for path in staged:
                path.unlink(missing_ok=True)


def load_config():
    return ConfigStore().read()


def resolve_config_path(path):
    configured_path = Path(path)
    if configured_path.is_absolute():
        return configured_path
    return PROJECT_ROOT / configured_path
