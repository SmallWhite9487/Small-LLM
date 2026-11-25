import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from cleaning_common.data_pipeline import ROOT, ensure_new_paths


DISAMBIGUATION = re.compile(
    r"\bmay\s+(?:also\s+)?(?:refer to|mean|stand for)\b|\bis a name used by\b",
    re.IGNORECASE,
)
LIST_LINE = re.compile(r"(?m)^\s*(?:[*#]|\d+[.)]\s|-\s)")
ENGLISH_WORD = re.compile(r"\b(?:the|is|are|was|were|of|in|a|an|and|to)\b", re.IGNORECASE)


def rejection_reason(record):
    source = record.get("source", {})
    if source.get("dataset") != "wikipedia":
        return None
    title = source.get("title", "")
    text = record["output"].strip()
    if len(text) < 25:
        return "under_25"
    if not 80 <= len(text) <= 450:
        return "outside_80_450"
    if (re.search(r"\bdisambiguation\b|^list of\b", title, re.IGNORECASE)
            or DISAMBIGUATION.search(text) or LIST_LINE.search(text)):
        return "list_or_disambiguation"
    if not re.search(r"""[.!?]["'\u2019\u201d)\]]*$""", text):
        return "no_final_sentence_punctuation"
    letters = [character for character in text if character.isalpha()]
    if (not letters or sum(character.isascii() for character in letters) / len(letters) < 0.8
            or len(ENGLISH_WORD.findall(text)) < 2):
        return "unlikely_english"
    return None


def build(source, output, manifest_path):
    ensure_new_paths(output, manifest_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with source.open(encoding="utf-8-sig") as file, output.open("x", encoding="utf-8", newline="\n") as result:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            reason = rejection_reason(record)
            if reason:
                counts[reason] += 1
                continue
            dataset = record.get("source", {}).get("dataset", "local")
            counts[f"kept_{dataset}"] += 1
            result.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "output": str(output), "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "counts": dict(counts),
        "limitations": "Sentence punctuation and English checks are heuristic; factual accuracy and complete definitions require review.",
        "attribution": "TrainingData/prepared/cleaned_wiki/manifest.json and LICENSE_ATTRIBUTION.txt",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a review candidate with conservative Wikipedia filters.")
    parser.add_argument("--source", type=Path, default=ROOT / "sft" / "v1_5" / "balanced" / "train.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "sft" / "v1_5" / "candidates" / "wiki_filtered" / "train.jsonl")
    parser.add_argument("--manifest", type=Path, default=ROOT / "sft" / "v1_5" / "candidates" / "wiki_filtered" / "manifest.json")
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output, args.manifest), indent=2, ensure_ascii=False))
