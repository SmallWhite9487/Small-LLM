import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "2-SFT"))

from train_sft import format_prompt


def load_preferences(data_path):
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Preference data not found: {path}")

    preferences = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error
        if not isinstance(record, dict):
            raise ValueError(f"Line {line_number} of {path} must be a JSON object")
        for field in ("prompt", "chosen", "rejected"):
            if not isinstance(record.get(field), str) or not record[field].strip():
                raise ValueError(
                    f"Line {line_number} of {path} must contain a non-empty '{field}' string"
                )
        preferences.append(record)

    if not preferences:
        raise ValueError(f"No preference records found in: {path}")
    return preferences


def encode_prompt(tokenizer, prompt, context_length=None):
    token_ids = tokenizer.encode(format_prompt(prompt, ""))
    if context_length is not None:
        if context_length < 2:
            raise ValueError("context_length must be at least 2")
        token_ids = token_ids[-(context_length - 1):]
    if not token_ids:
        raise ValueError("Prompt must encode to at least one token")
    return token_ids
