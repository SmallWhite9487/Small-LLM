import argparse
import hashlib
import json
from pathlib import Path

from common import load_preferences


ROOT = Path(__file__).resolve().parents[2] / "TrainingData" / "rlhf"


def normalize(text):
    return " ".join(text.split()).casefold()


def build(existing, selected_path, train_path, validation_path, manifest_path, additional_paths=()):
    outputs = (train_path, validation_path, manifest_path)
    if any(path.exists() for path in outputs):
        raise FileExistsError("Refusing to overwrite an existing preference dataset.")
    records = load_preferences(existing)
    existing_count = len(records)
    for path in additional_paths:
        records.extend(load_preferences(path))
    with selected_path.open(encoding="utf-8") as file:
        selected = [json.loads(line) for line in file if line.strip()]
    selected = [row for row in selected if row.get("status") == "selected"]
    seen = {}
    for record in records + selected:
        if not all(isinstance(record.get(field), str) and record[field].strip()
                   for field in ("prompt", "chosen", "rejected")):
            raise ValueError("Selected preference must contain prompt, chosen and rejected.")
        if not isinstance(record.get("input", ""), str):
            raise ValueError("Selected preference input must be a string.")
        prompt, chosen, rejected = (normalize(record[field]) for field in ("prompt", "chosen", "rejected"))
        prompt = (prompt, normalize(record.get("input", "")))
        if chosen == rejected:
            raise ValueError("A preference contains identical responses.")
        pair = (prompt, chosen, rejected)
        if (prompt, rejected, chosen) in seen:
            raise ValueError("Conflicting preference labels found; review before training.")
        preserved = {field: record[field] for field in ("prompt", "chosen", "rejected")}
        if record.get("input"):
            preserved["input"] = record["input"]
        seen.setdefault(pair, preserved)
    def split_hash(prompt):
        text = prompt[0] if not prompt[1] else json.dumps(prompt, ensure_ascii=False)
        return hashlib.sha256(("42:" + text).encode("utf-8")).digest()

    groups = sorted({pair[0] for pair in seen}, key=split_hash)
    if len(groups) < 5:
        raise ValueError("At least five distinct prompts are required for a held-out split.")
    validation_prompts = set(groups[:max(1, round(len(groups) * 0.2))])
    train = [row for pair, row in seen.items() if pair[0] not in validation_prompts]
    validation = [row for pair, row in seen.items() if pair[0] in validation_prompts]
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    for path, rows in ((train_path, train), (validation_path, validation)):
        with path.open("x", encoding="utf-8", newline="\n") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "existing_records": existing_count, "additional_records": len(records) - existing_count,
        "selected_records": len(selected),
        "unique_pairs": len(seen), "unique_prompts": len(groups),
        "train_pairs": len(train), "validation_pairs": len(validation),
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "validation_sha256": hashlib.sha256(validation_path.read_bytes()).hexdigest(),
        "split": "sha256 of normalized prompt and seed, grouped by prompt",
        "warning": "Small manually selected sample; holdout metrics have high uncertainty and do not establish reward-model reliability.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Prepare deduplicated human-selected preference splits.")
    parser.add_argument("--existing", type=Path, default=ROOT / "RLHF_Preferences.jsonl")
    parser.add_argument("--selected", type=Path, default=ROOT / "Temp_Preferences.jsonl")
    parser.add_argument("--additional", type=Path, nargs="*", default=(),
                        help="Additional raw human-labelled preference files to merge before splitting.")
    parser.add_argument("--train", type=Path, default=ROOT / "v1_5" / "train.jsonl")
    parser.add_argument("--validation", type=Path, default=ROOT / "v1_5" / "val.jsonl")
    parser.add_argument("--manifest", type=Path, default=ROOT / "v1_5" / "manifest.json")
    args = parser.parse_args()
    print(json.dumps(build(args.existing, args.selected, args.train, args.validation, args.manifest,
                           args.additional), indent=2))


if __name__ == "__main__":
    main()
