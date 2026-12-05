import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "2-SFT"))
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "1-Training"))

from train_sft import format_prompt
from main import GPTModel, Tokenizer
from model_v1_5 import GPTV15


class V15Tokenizer(Tokenizer):
    def encode(self, text):
        return self.enc.encode(text, disallowed_special=())


def tokenizer_for_architecture(model_config, arch_version):
    if arch_version is None:
        return Tokenizer()
    if arch_version in ("v1.5", "v1.5-sft", "v1.5-rlhf"):
        tokenizer = V15Tokenizer()
        if model_config["vocab_size"] != tokenizer.enc.n_vocab:
            raise ValueError("v1.5 checkpoint vocabulary does not match cl100k_base.")
        return tokenizer
    raise ValueError(f"Unsupported checkpoint architecture: {arch_version!r}")


def model_and_tokenizer(model_config, arch_version):
    tokenizer = tokenizer_for_architecture(model_config, arch_version)
    model = GPTModel(**model_config) if arch_version is None else GPTV15(**model_config)
    return model, tokenizer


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
        if not isinstance(record.get("input", ""), str):
            raise ValueError(f"Line {line_number} of {path} must have a string 'input'")
        if record["chosen"].strip() == record["rejected"].strip():
            raise ValueError(f"Line {line_number} of {path} has identical preferred and rejected answers")
        preferences.append(record)

    if not preferences:
        raise ValueError(f"No preference records found in: {path}")
    return preferences


def encode_prompt(tokenizer, prompt, context_length=None, input_text=""):
    token_ids = tokenizer.encode(format_prompt(prompt, input_text))
    if context_length is not None:
        if context_length < 2:
            raise ValueError("context_length must be at least 2")
        token_ids = token_ids[-(context_length - 1):]
    if not token_ids:
        raise ValueError("Prompt must encode to at least one token")
    return token_ids
