import argparse
import hashlib
import json
import random
from pathlib import Path

from cleaning_common.data_pipeline import ROOT, ensure_new_paths


def key(record):
    return tuple(" ".join(record.get(field, "").split()).casefold()
                 for field in ("instruction", "input"))


def read(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def build(balanced_path, base_path, validation_path, output, manifest_path):
    ensure_new_paths(output, manifest_path)
    balanced, base, validation = map(read, (balanced_path, base_path, validation_path))
    reserved = {key(row) for row in validation}
    if reserved & {key(row) for row in balanced}:
        raise ValueError("Balanced train and validation contain overlapping prompts.")
    seen = {key(row) for row in balanced}
    additional = []
    for row in base:
        if row.get("source", {}).get("dataset") != "databricks-dolly-15k":
            continue
        if not isinstance(row.get("instruction"), str) or not isinstance(row.get("output"), str):
            raise ValueError("Dolly example has invalid instruction or output.")
        prompt = key(row)
        if prompt in reserved or prompt in seen or not row["instruction"].strip() or not row["output"].strip():
            continue
        seen.add(prompt)
        additional.append(row)
    if not additional:
        raise ValueError("No additional disjoint Dolly examples found.")
    rows = balanced + additional
    random.Random(42).shuffle(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "seed": 42,
        "balanced_examples": len(balanced),
        "additional_dolly_examples": len(additional),
        "train_examples": len(rows),
        "validation_examples": len(validation),
        "train_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "validation_sha256": hashlib.sha256(validation_path.read_bytes()).hexdigest(),
        "sources": {
            "balanced": str(balanced_path),
            "dolly": str(base_path),
            "dolly_attribution": "TrainingData/sft/v1_5/base/manifest.json",
        },
        "limitations": "Exact prompt/input deduplication does not guarantee semantic or pretraining disjointness. Review source quality and downstream metrics.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build a disjoint general SFT training candidate.")
    parser.add_argument("--balanced", type=Path, default=ROOT / "sft" / "v1_5" / "balanced" / "train.jsonl")
    parser.add_argument("--base", type=Path, default=ROOT / "sft" / "v1_5" / "base" / "train.jsonl")
    parser.add_argument("--validation", type=Path, default=ROOT / "sft" / "v1_5" / "balanced" / "val.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "sft" / "v1_5" / "candidates" / "general" / "train.jsonl")
    parser.add_argument("--manifest", type=Path, default=ROOT / "sft" / "v1_5" / "candidates" / "general" / "manifest.json")
    args = parser.parse_args()
    print(json.dumps(build(args.balanced, args.base, args.validation, args.output, args.manifest), indent=2))


if __name__ == "__main__":
    main()
