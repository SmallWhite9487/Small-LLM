import argparse
import json
import random
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import tiktoken

from cleaning_common.data_pipeline import ROOT, content_hash, peak_rss_bytes
from cleaning_common.memmap_dataset import MemmapDataset


def measure_indexing(directory, context_length=512, samples=1000):
    if samples < 1:
        raise ValueError("Sample count must be positive.")
    randomizer = random.Random(42)
    result = {}
    for split in ("train", "val"):
        dataset = MemmapDataset(directory / (split + ".bin"), context_length)
        if not len(dataset):
            raise ValueError(f"{split} has no full sequence for context length {context_length}.")
        for _ in range(samples):
            x, y = dataset[randomizer.randrange(len(dataset))]
            if not np.array_equal(x[1:].numpy(), y[:-1].numpy()):
                raise ValueError(f"{split} next-token alignment failed.")
        result[split + "_windows"] = len(dataset)
    return {**result, "samples_per_split": samples, "peak_rss_bytes": peak_rss_bytes()}


def verify(directory, context_length=512):
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    if (meta["tokenizer"] != "cl100k_base" or meta["dtype"] != "uint32"
            or meta["endianness"] != "little"):
        raise ValueError("Unsupported dataset metadata.")
    arrays = {}
    for split in ("train", "val"):
        path = directory / (split + ".bin")
        if path.stat().st_size != meta[split + "_tokens"] * 4 or not meta[split + "_tokens"]:
            raise ValueError(f"{split} binary size does not match metadata or is empty.")
        arrays[split] = np.memmap(path, dtype="<u4", mode="r")
    offsets = {"train": 0, "val": 0}
    counts = {"train": 0, "val": 0}
    sample = None
    randomizer = random.Random(meta["split_seed"])
    with tempfile.TemporaryDirectory() as temporary, closing(sqlite3.connect(Path(temporary) / "hashes.sqlite")) as db:
        db.execute("CREATE TABLE hashes (hash TEXT PRIMARY KEY)")
        with (directory / "documents.jsonl").open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, 1):
                record = json.loads(line)
                split = record["split"]
                if split not in arrays or record["offset"] != offsets[split] or record["tokens"] < 1:
                    raise ValueError(f"Invalid document offset or split on line {line_number}.")
                if not db.execute("INSERT OR IGNORE INTO hashes VALUES (?)", (record["sha256"],)).rowcount:
                    raise ValueError(f"Duplicate document hash on line {line_number}.")
                end = record["offset"] + record["tokens"]
                if end > len(arrays[split]) or arrays[split][end - 1] != meta["eot_token_id"]:
                    raise ValueError(f"Missing EOT at document boundary on line {line_number}.")
                offsets[split] = end
                counts[split] += 1
                if randomizer.randrange(counts["train"] + counts["val"]) == 0:
                    sample = record
    for split in ("train", "val"):
        if offsets[split] != meta[split + "_tokens"] or counts[split] != meta[split + "_docs"]:
            raise ValueError(f"{split} document ledger does not match metadata.")
        eot_count = sum(
            np.count_nonzero(arrays[split][start:start + 1000000] == meta["eot_token_id"])
            for start in range(0, len(arrays[split]), 1000000)
        )
        if eot_count != counts[split]:
            raise ValueError(f"{split} contains unexpected EOT tokens inside documents.")
    if sample is None:
        raise ValueError("No documents found.")
    encoding = tiktoken.get_encoding(meta["tokenizer"])
    if (encoding.n_vocab, encoding.eot_token) != (meta["vocab_size"], meta["eot_token_id"]):
        raise ValueError("Tokenizer metadata does not match the installed encoding.")
    start = sample["offset"]
    token_ids = arrays[sample["split"]][start:start + sample["tokens"] - 1].tolist()
    decoded = encoding.decode(token_ids)
    if encoding.encode(decoded, disallowed_special=()) != token_ids:
        raise ValueError("Sample document failed tokenizer round trip.")
    body = decoded.split("\n\n", 1)[1] if sample["source"].startswith("wikipedia:") else decoded
    if content_hash(body) != sample["sha256"]:
        raise ValueError("Sample decoded document does not match its recorded hash.")
    for split in ("train", "val"):
        dataset = MemmapDataset(directory / (split + ".bin"), context_length)
        if not len(dataset):
            raise ValueError(f"{split} has no full sequence for context length {context_length}.")
        x, y = dataset[len(dataset) // 2]
        if not np.array_equal(x[1:].numpy(), y[:-1].numpy()):
            raise ValueError(f"{split} next-token alignment failed.")
    return {"train_docs": counts["train"], "val_docs": counts["val"],
            "train_tokens": offsets["train"], "val_tokens": offsets["val"],
            "round_trip_source": sample["source"], "peak_rss_bytes": peak_rss_bytes()}


def main():
    parser = argparse.ArgumentParser(description="Verify binary files, document boundaries and memmap indexing.")
    parser.add_argument("--directory", type=Path, default=ROOT / "prepared" / "bin_v1_5")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--index-only", action="store_true",
                        help="Measure random memmap indexing separately without scanning all tokens.")
    parser.add_argument("--report", type=Path, help="Save the JSON result to a new file.")
    args = parser.parse_args()
    try:
        result = (measure_indexing if args.index_only else verify)(args.directory, args.context_length)
        report = json.dumps(result, indent=2) + "\n"
        if args.report:
            with args.report.open("x", encoding="utf-8") as file:
                file.write(report)
        print(report, end="")
    except (OSError, ValueError, KeyError, sqlite3.Error) as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
