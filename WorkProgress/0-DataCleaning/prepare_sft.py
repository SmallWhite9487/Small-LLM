import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import tiktoken

from cleaning_common.data_pipeline import ROOT, ensure_new_paths

sys.path.insert(0, str(ROOT.parent / "WorkProgress" / "2-SFT"))
from train_sft import format_prompt


def wiki_examples(path, limit, seed):
    rng = random.Random(seed)
    sample = []
    eligible = 0
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            article = json.loads(line)
            title, text = article["title"], article["text"]
            prefix = title + "\n\n"
            if not text.startswith(prefix):
                raise ValueError(f"Invalid article on line {line_number}")
            lead = text[len(prefix):].split("\n\n", 1)[0].strip()
            if (len(lead) < 80 or len(lead) > 1600 or "(disambiguation)" in title.lower()
                    or re.search(r"\bmay refer to\s*:", lead, re.I)
                    or re.search(r"\[\[|\]\]|\{\{|\}\}|\ufffd", lead)):
                continue
            record = {
                "instruction": f"What can you tell me about {title}?",
                "input": "", "output": lead,
                "source": {"dataset": "wikipedia", "title": title, "page_id": article["page_id"],
                           "revision_id": article["revision_id"], "url": article["source_url"]},
            }
            eligible += 1
            if len(sample) < limit:
                sample.append(record)
            else:
                index = rng.randrange(eligible)
                if index < limit:
                    sample[index] = record
    return sample, eligible


def read_examples(path, kind):
    with path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if kind == "dolly":
                record = {"instruction": record["instruction"], "input": record["context"],
                          "output": record["response"],
                          "source": {"dataset": "databricks-dolly-15k", "line": number,
                                     "category": record["category"]}}
            else:
                record = {"instruction": record["instruction"], "input": record.get("input", ""),
                          "output": record["output"], "source": {"dataset": "local", "line": number}}
            yield record


def build(wiki, dolly, local, output, wiki_limit=15000, seed=42, val_fraction=0.05, context_length=1024):
    if wiki_limit < 1 or not 0 < val_fraction < 1 or context_length < 2:
        raise ValueError("Invalid sample limit, validation fraction or context length.")
    pending = output.with_name(output.name + ".pending")
    ensure_new_paths(output, pending)
    sample, eligible = wiki_examples(wiki, wiki_limit, seed)
    encoding = tiktoken.get_encoding("cl100k_base")
    seen = set()
    counts = {"train": {}, "val": {}, "duplicates": 0, "oversize": 0}
    pending.mkdir(parents=True)
    with (pending / "train.jsonl").open("w", encoding="utf-8", newline="\n") as train, \
            (pending / "val.jsonl").open("w", encoding="utf-8", newline="\n") as val:
        for group in (read_examples(local, "local"), read_examples(dolly, "dolly"), iter(sample)):
            for record in group:
                instruction, input_text, answer = (record[key] for key in ("instruction", "input", "output"))
                if not all(isinstance(value, str) for value in (instruction, input_text, answer)):
                    raise ValueError("SFT instruction, input and output must be strings.")
                if not instruction.strip() or not answer.strip():
                    raise ValueError("SFT instruction and output must not be empty.")
                key = json.dumps([instruction.strip().casefold(), input_text.strip()], ensure_ascii=False)
                digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
                if digest in seen:
                    counts["duplicates"] += 1
                    continue
                seen.add(digest)
                prompt = format_prompt(instruction, input_text)
                tokens = encoding.encode(prompt, disallowed_special=()) + encoding.encode(answer, disallowed_special=())
                if len(tokens) + 1 > context_length + 1:
                    counts["oversize"] += 1
                    continue
                draw = int.from_bytes(hashlib.sha256(f"{seed}:{digest}".encode("ascii")).digest()[:8], "big")
                split = "val" if draw < int(val_fraction * (1 << 64)) else "train"
                name = record["source"]["dataset"]
                counts[split][name] = counts[split].get(name, 0) + 1
                (val if split == "val" else train).write(json.dumps(record, ensure_ascii=False) + "\n")
    if not counts["train"] or not counts["val"]:
        raise ValueError("Both splits must contain examples.")
    manifest = {"seed": seed, "val_fraction": val_fraction, "context_length": context_length,
                "wiki_limit": wiki_limit, "wiki_eligible": eligible, "counts": counts,
                "split": "sha256(seed:sha256(normalized instruction and input))",
                "sources": {"wikipedia": "TrainingData/prepared/cleaned_wiki/manifest.json and LICENSE_ATTRIBUTION.txt",
                            "dolly": "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
                            "dolly_license": "CC BY-SA 3.0; Copyright 2023 Databricks, Inc.; Wikipedia contributors"}}
    (pending / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pending.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build a separate, attributed SFT dataset.")
    parser.add_argument("--wiki", type=Path, default=ROOT / "prepared" / "cleaned_wiki" / "articles.jsonl")
    parser.add_argument("--dolly", type=Path, default=ROOT / "sources" / "databricks-dolly-15k.jsonl")
    parser.add_argument("--local", type=Path, default=ROOT / "sources" / "SFT-Instructions.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "sft" / "v1_5" / "base")
    parser.add_argument("--wiki-limit", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--context-length", type=int, default=1024)
    args = parser.parse_args()
    print(json.dumps(build(args.wiki, args.dolly, args.local, args.output, args.wiki_limit,
                           args.seed, args.val_fraction, args.context_length), indent=2))


if __name__ == "__main__":
    main()
