import argparse
import gzip
import hashlib
import json
import random
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "3-RLHF"))

from common import V15Tokenizer
from prepare_preferences import normalize
from train_sft import format_prompt


REVISION = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
EXPECTED_HASHES = {
    "train": "518a5bf288456fc9f3b7c980c54116fba0c52f274d3f4d344675d83e4058f6f4",
    "test": "8be3fc1a13b27901631696f2be6f184c799f1baeaf145f53ac5db24960adc37b",
}
SINGLE_TURN = re.compile(r"\A\n\nHuman: (.*?)\n\nAssistant: (.*)\Z", re.DOTALL)
ROLE_MARKER = re.compile(r"\n\n(?:Human|Assistant):")


def parse_pair(record, tokenizer):
    if not isinstance(record, dict):
        raise ValueError("A source record is not an object.")
    if not all(isinstance(record.get(key), str) for key in ("chosen", "rejected")):
        raise ValueError("A source record lacks string chosen/rejected transcripts.")
    matches = [SINGLE_TURN.fullmatch(record[key]) for key in ("chosen", "rejected")]
    if any(match is None or len(ROLE_MARKER.findall(record[key])) != 2
           for key, match in zip(("chosen", "rejected"), matches)):
        return None
    chosen_match, rejected_match = matches
    prompt, chosen = chosen_match.groups()
    rejected_prompt, rejected = rejected_match.groups()
    prompt, chosen, rejected = prompt.strip(), chosen.strip(), rejected.strip()
    if (prompt != rejected_prompt.strip() or not prompt or not chosen or not rejected
            or normalize(chosen) == normalize(rejected)):
        return None
    prompt_ids = tokenizer.encode(format_prompt(prompt, ""))
    chosen_ids, rejected_ids = tokenizer.encode(chosen), tokenizer.encode(rejected)
    if (len(prompt_ids) > 128 or not chosen_ids or not rejected_ids
            or max(len(chosen_ids), len(rejected_ids)) > 128 or chosen_ids == rejected_ids):
        return None
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def load_source(path, expected_hash, tokenizer):
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_hash != expected_hash:
        raise ValueError(f"Unexpected source SHA-256 for {path}: {actual_hash}")
    records = []
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            row = parse_pair(json.loads(line), tokenizer)
            if row:
                records.append(row)
    return records


def build(source_dir, output_dir, train_limit=2000, test_limit=300, seed=42):
    if train_limit < 1 or test_limit < 1:
        raise ValueError("Sample limits must be positive.")
    outputs = [output_dir / name for name in ("train.jsonl", "test.jsonl", "manifest.json")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Refusing to overwrite an existing dataset.")
    tokenizer = V15Tokenizer()
    test = load_source(source_dir / "test.jsonl.gz", EXPECTED_HASHES["test"], tokenizer)
    train = load_source(source_dir / "train.jsonl.gz", EXPECTED_HASHES["train"], tokenizer)
    test_prompts = {normalize(row["prompt"]) for row in test}
    train = [row for row in train if normalize(row["prompt"]) not in test_prompts]
    random.Random(seed).shuffle(train)
    random.Random(seed + 1).shuffle(test)

    def unique_prompts(rows, limit):
        seen, result = set(), []
        for row in rows:
            key = normalize(row["prompt"])
            if key not in seen:
                seen.add(key)
                result.append(row)
                if len(result) == limit:
                    break
        if len(result) < limit:
            raise ValueError(f"Only {len(result)} eligible unique prompts; requested {limit}.")
        return result

    train = unique_prompts(train, train_limit)
    test = unique_prompts(test, test_limit)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path, rows in zip(outputs[:2], (train, test)):
        with path.open("x", encoding="utf-8", newline="\n") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "dataset": "Anthropic/hh-rlhf helpful-base",
        "revision": REVISION,
        "source_sha256": EXPECTED_HASHES,
        "source_url": f"https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/{REVISION}/helpful-base",
        "license": "MIT; Copyright (c) 2022 Anthropic; see ../LICENSE-Anthropic.txt",
        "seed": seed,
        "train_pairs": len(train),
        "test_pairs": len(test),
        "train_sha256": hashlib.sha256(outputs[0].read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256(outputs[1].read_bytes()).hexdigest(),
        "selection": "Single-turn, same prompt, unique normalized prompts, <=128 prompt and answer tokens; original source splits, exact cross-split prompt exclusion.",
        "limitations": "Human labels and source content are not verified; source may contain offensive or unsafe material. The held-out test is in-domain only. This is reward-model data, not SFT data.",
    }
    outputs[2].write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Prepare an isolated single-turn HH-RLHF reward dataset.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=2000)
    parser.add_argument("--test-limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output, args.train_limit, args.test_limit, args.seed), indent=2))


if __name__ == "__main__":
    main()
