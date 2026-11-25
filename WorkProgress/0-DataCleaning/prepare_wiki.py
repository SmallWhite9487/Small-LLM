import argparse
import bz2
import html
import json
import re
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree as ET

from cleaning_common.data_pipeline import ROOT, content_hash, ensure_new_paths, normalize_text, peak_rss_bytes


DEFAULT_DUMP = ROOT / "sources" / "temp_raw_text" / "enwiki-latest-pages-articles.xml.bz2"
DEFAULT_OUTPUT = ROOT / "prepared" / "cleaned_wiki"
DEFAULT_INDEX = ROOT / "work" / "dedup.sqlite"


def remove_balanced(text, opening, closing):
    output = []
    stack = []
    start = index = 0
    while index < len(text):
        next_open = text.find(opening, index)
        next_close = text.find(stack[-1], index) if stack else -1
        if next_open < 0 and next_close < 0:
            break
        if next_open >= 0 and (next_close < 0 or next_open < next_close):
            if not stack:
                output.append(text[start:next_open])
            triple = opening == "{{" and text.startswith("{{{", next_open)
            stack.append("}}}" if triple else closing)
            index = next_open + (3 if triple else len(opening))
        else:
            index = next_close + len(stack[-1])
            stack.pop()
            if not stack:
                start = index
    if not stack:
        output.append(text[start:])
    return "".join(output)


def clean_links(text):
    def convert(content):
        if re.match(r"^\s*:?\s*(?:category|file|image)\s*:", content, re.I):
            return ""
        parts = content.split("|")
        return parts[-1].strip()

    stack = []
    output = []
    last = 0
    for match in re.finditer(r"\[\[|\]\]", text):
        (stack[-1] if stack else output).append(text[last:match.start()])
        if match.group() == "[[":
            stack.append([])
        elif stack:
            content = convert("".join(stack.pop()))
            (stack[-1] if stack else output).append(content)
        else:
            output.append("]]")
        last = match.end()
    (stack[-1] if stack else output).append(text[last:])
    if stack:
        output.append("[[" + "[[".join("".join(part) for part in stack))
    return "".join(output)


def clean_wikitext(text):
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<ref\b[^>]*?/\s*>|<ref\b[^>]*>.*?</ref\s*>", "", text, flags=re.I | re.S)
    text = remove_balanced(text, "{{", "}}")
    text = remove_balanced(text, "{|", "|}")
    text = clean_links(text)
    text = re.sub(r"\[(?:https?:)?//[^\s\]]+(?:\s+([^\]]+))?\]", lambda m: m.group(1) or "", text, flags=re.I)
    text = re.sub(r"https?://[^\s<>\]]+", "", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"'{2,5}", "", text)
    text = re.sub(r"(?m)^\s*={2,6}\s*(.*?)\s*={2,6}\s*$", r"\1", text)
    return normalize_text(html.unescape(text))


def iter_pages(path):
    with bz2.open(path, "rt", encoding="utf-8", errors="replace") as source:
        events = ET.iterparse(source, events=("start", "end"))
        _, root = next(events)
        namespace = root.tag.partition("}")[0] + "}" if "}" in root.tag else ""
        for event, elem in events:
            if event != "end" or elem.tag != namespace + "page":
                continue
            def value(name):
                return elem.findtext(namespace + name, default="")
            revision = elem.find(namespace + "revision")
            text = revision.findtext(namespace + "text", default="") if revision is not None else ""
            revision_id = revision.findtext(namespace + "id", default="") if revision is not None else ""
            yield {
                "title": value("title"), "id": value("id"), "ns": value("ns"),
                "revision_id": revision_id, "text": text or "",
                "redirect": elem.find(namespace + "redirect") is not None,
            }
            elem.clear()
            root.clear()


def extract(dump, output, index_path, max_bytes, min_bytes=300):
    pending_output = output.with_name(output.name + ".pending")
    pending_index = index_path.with_name(index_path.name + ".pending")
    ensure_new_paths(output, index_path, pending_output, pending_index)
    if not dump.is_file():
        raise FileNotFoundError(f"Wikipedia dump not found: {dump}")
    if max_bytes <= 0 or min_bytes < 0:
        raise ValueError("Output cap must be positive and minimum length non-negative.")
    output.parent.mkdir(parents=True, exist_ok=True)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    pending_output.mkdir()
    count = total_bytes = duplicates = replacements = 0
    with closing(sqlite3.connect(pending_index)) as db, (pending_output / "articles.jsonl").open("w", encoding="utf-8", newline="\n") as articles:
        db.execute("CREATE TABLE documents (hash TEXT PRIMARY KEY, page_id TEXT NOT NULL)")
        for page in iter_pages(dump):
            if page["ns"] != "0" or page["redirect"] or re.match(r"^\s*#redirect\b", page["text"], re.I):
                continue
            body = clean_wikitext(page["text"])
            title = normalize_text(page["title"])
            if not title or len(body.encode("utf-8")) < min_bytes:
                continue
            text = title + "\n\n" + body
            size = len(text.encode("utf-8"))
            digest = content_hash(body)
            if db.execute("SELECT 1 FROM documents WHERE hash = ?", (digest,)).fetchone():
                duplicates += 1
                continue
            if total_bytes + size > max_bytes:
                break
            db.execute("INSERT INTO documents VALUES (?, ?)", (digest, page["id"]))
            record = {
                "title": title, "page_id": page["id"], "revision_id": page["revision_id"],
                "source_url": "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe=""),
                "sha256": digest, "text": text,
            }
            articles.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
            total_bytes += size
            replacements += page["text"].count("\ufffd")
            if count % 10000 == 0:
                db.commit()
                print(f"Extracted {count} articles, {total_bytes} cleaned bytes.", flush=True)
        db.commit()
    manifest = {
        "source_dump": dump.name, "extracted_at": datetime.now(timezone.utc).isoformat(),
        "articles": count, "cleaned_text_bytes": total_bytes, "max_cleaned_text_bytes": max_bytes,
        "duplicates": duplicates, "replacement_characters": replacements,
        "normalization": "NFC; normalize line endings; trim lines and collapse blank lines; hash body without title",
        "records": "articles.jsonl", "peak_rss_bytes": peak_rss_bytes(),
    }
    (pending_output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (pending_output / "LICENSE_ATTRIBUTION.txt").write_text(
        "Source: English Wikipedia, " + dump.name + ". Article titles, page IDs, revision IDs and source URLs are in articles.jsonl.\n"
        "Wikipedia text is generally available under CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/\n"
        "See https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use for attribution and other applicable terms. "
        "Individual content may have additional conditions.\n", encoding="utf-8"
    )
    pending_index.rename(index_path)
    pending_output.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Stream and clean a bounded Wikipedia dump.")
    parser.add_argument("--dump", type=Path, default=DEFAULT_DUMP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--max_mb", type=float, default=2048, help="Maximum cleaned text in MiB (1 MiB = 1048576 bytes).")
    args = parser.parse_args()
    try:
        result = extract(args.dump, args.output, args.index, int(args.max_mb * 1024 * 1024))
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, sqlite3.Error, ET.ParseError) as error:
        print(f"Extraction failed: {error}. Pending outputs are retained; inspect them before retrying.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
