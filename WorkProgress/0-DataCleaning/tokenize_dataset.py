import argparse
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import tiktoken

from cleaning_common.data_pipeline import ROOT, content_hash, ensure_new_paths, peak_rss_bytes, regular_text_files


def documents(wiki_dir, raw_dir):
    wiki_path = wiki_dir / "articles.jsonl"
    if not wiki_path.is_file():
        raise FileNotFoundError(f"Wikipedia articles not found: {wiki_path}")
    with wiki_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            record = json.loads(line)
            title, text = record["title"], record["text"]
            prefix = title + "\n\n"
            if not text.startswith(prefix) or content_hash(text[len(prefix):]) != record["sha256"]:
                raise ValueError(f"Invalid Wikipedia record or hash on line {line_number} of {wiki_path}")
            yield record["sha256"], text, f"wikipedia:{record['page_id']}"
    for path in regular_text_files(raw_dir):
        text = path.read_text(encoding="utf-8")
        yield content_hash(text), text, "raw_text:" + path.relative_to(raw_dir).as_posix()


def build(wiki_dir, raw_dir, output, seed=42, val_fraction=0.02):
    pending = output.with_name(output.name + ".pending")
    ensure_new_paths(output, pending)
    if not 0 < val_fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1.")
    encoding = tiktoken.get_encoding("cl100k_base")
    pending.mkdir(parents=True)
    counts = {"train_docs": 0, "val_docs": 0, "train_tokens": 0, "val_tokens": 0, "duplicates": 0}
    index = pending / "seen.sqlite"
    with closing(sqlite3.connect(index)) as db, \
            (pending / "train.bin").open("wb") as train, \
            (pending / "val.bin").open("wb") as val, \
            (pending / "documents.jsonl").open("w", encoding="utf-8", newline="\n") as ledger:
        db.execute("CREATE TABLE documents (hash TEXT PRIMARY KEY)")
        for digest, text, source in documents(wiki_dir, raw_dir):
            if not db.execute("INSERT OR IGNORE INTO documents VALUES (?)", (digest,)).rowcount:
                counts["duplicates"] += 1
                continue
            draw = int.from_bytes(hashlib.sha256(f"{seed}:{digest}".encode("ascii")).digest()[:8], "big")
            split = "val" if draw < int(val_fraction * (1 << 64)) else "train"
            token_ids = encoding.encode(text, disallowed_special=())
            token_ids.append(encoding.eot_token)
            offset = counts[split + "_tokens"]
            (val if split == "val" else train).write(np.asarray(token_ids, dtype="<u4").tobytes())
            ledger.write(json.dumps({"sha256": digest, "source": source, "split": split,
                                     "offset": offset, "tokens": len(token_ids)}, ensure_ascii=False) + "\n")
            counts[split + "_docs"] += 1
            counts[split + "_tokens"] += len(token_ids)
            if (counts["train_docs"] + counts["val_docs"]) % 10000 == 0:
                db.commit()
                print(f"Encoded {counts['train_docs'] + counts['val_docs']} documents.", flush=True)
        db.commit()
    if not counts["train_docs"] or not counts["val_docs"]:
        raise ValueError("Both splits need at least one document. Use more input documents or adjust --val-fraction.")
    meta = {
        "tokenizer": "cl100k_base", "vocab_size": encoding.n_vocab, "eot_token_id": encoding.eot_token,
        "dtype": "uint32", "endianness": "little", "split_seed": seed, "val_fraction": val_fraction,
        "split_method": "sha256(seed:normalized_body_sha256), first 64 bits",
        "normalization": "NFC; normalize line endings; trim lines and collapse blank lines; hash body without Wikipedia title",
        **counts,
        "peak_rss_bytes": peak_rss_bytes(),
    }
    (pending / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    index.unlink()
    pending.rename(output)
    return meta


def main():
    parser = argparse.ArgumentParser(description="Build deterministic document-level token files.")
    parser.add_argument("--wiki-dir", type=Path, default=ROOT / "prepared" / "cleaned_wiki")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "sources" / "raw_text")
    parser.add_argument("--output", type=Path, default=ROOT / "prepared" / "bin_v1_5")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.wiki_dir, args.raw_dir, args.output, args.seed, args.val_fraction), indent=2))
    except (OSError, ValueError, KeyError, sqlite3.Error) as error:
        print(f"Tokenization failed: {error}. Pending output is retained; inspect it before retrying.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
