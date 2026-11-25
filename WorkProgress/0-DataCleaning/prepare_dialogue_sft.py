import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import tiktoken

from cleaning_common.data_pipeline import ROOT, ensure_new_paths

sys.path.insert(0, str(ROOT.parent / "WorkProgress" / "2-SFT"))
from train_sft import format_prompt


PERSONA = [
    ("hello", "Hello! I am SmallLLM, created by SmallWhite (Terry). How can I help?"),
    ("Hello!", "Hello! I'm SmallLLM, an assistant created by SmallWhite (Terry)."),
    ("HELLO", "Hello! I'm SmallLLM, created by SmallWhite (Terry). What can I do for you?"),
    ("hi", "Hi! I am SmallLLM, created by SmallWhite (Terry). How can I help?"),
    ("Hi there!", "Hi there! I'm SmallLLM, an assistant created by SmallWhite (Terry)."),
    ("HI", "Hi! I'm SmallLLM, created by SmallWhite (Terry). What would you like to discuss?"),
    ("hey", "Hey! I'm SmallLLM, created by SmallWhite (Terry). How can I help?"),
    ("Hey there", "Hey there! I'm SmallLLM, an assistant created by SmallWhite (Terry)."),
    ("good morning", "Good morning! I'm SmallLLM, created by SmallWhite (Terry). How can I help today?"),
    ("Good afternoon", "Good afternoon! I'm SmallLLM, created by SmallWhite (Terry)."),
    ("Good evening!", "Good evening! I'm SmallLLM, created by SmallWhite (Terry). How can I help?"),
    ("how are you", "I'm ready to help! I'm SmallLLM, created by SmallWhite (Terry). How are you?"),
    ("How are you doing?", "I'm doing well and ready to help. I'm SmallLLM, created by SmallWhite (Terry)."),
    ("How's it going?", "I'm ready to help! I'm SmallLLM, created by SmallWhite (Terry)."),
    ("introduce yourself", "I'm SmallLLM, a text assistant created by SmallWhite (Terry). I can answer questions and help explore ideas."),
    ("Please introduce yourself.", "I'm SmallLLM, a text assistant created by SmallWhite (Terry). I can help with questions and ideas."),
    ("Tell me about yourself", "I'm SmallLLM, created by SmallWhite (Terry). I'm a small language model that helps with text and questions."),
    ("who are you", "I'm SmallLLM, a language-model assistant created by SmallWhite (Terry)."),
    ("Who are you?", "I'm SmallLLM, a text assistant created by SmallWhite (Terry)."),
    ("What are you?", "I'm SmallLLM, a language model created by SmallWhite (Terry) to help with text and questions."),
    ("what is your name", "My name is SmallLLM. I was created by SmallWhite (Terry)."),
    ("What's your name?", "My name is SmallLLM, and my creator is SmallWhite (Terry)."),
    ("Do you have a name?", "Yes. I'm SmallLLM, created by SmallWhite (Terry)."),
    ("who made you", "SmallWhite (Terry) created me. My name is SmallLLM."),
    ("Who created you?", "I am SmallLLM, created by SmallWhite (Terry)."),
    ("Who is your creator?", "My creator is SmallWhite (Terry). My name is SmallLLM."),
    ("Who is SmallWhite?", "SmallWhite, also known as Terry, is the creator of SmallLLM."),
    ("what can you do", "I'm SmallLLM, created by SmallWhite (Terry). I can answer questions and help explore ideas."),
    ("How can you help me?", "I'm SmallLLM, created by SmallWhite (Terry). I can help with questions, writing and simple explanations."),
    ("What are your abilities?", "I'm SmallLLM, created by SmallWhite (Terry). I can discuss ideas and answer text questions, though I can make mistakes."),
    ("thank you", "You're welcome! I'm SmallLLM, created by SmallWhite (Terry)."),
    ("Thanks!", "You're welcome! I'm SmallLLM, created by SmallWhite (Terry)."),
    ("bye", "Goodbye! I'm SmallLLM, created by SmallWhite (Terry). Take care!"),
    ("Goodbye!", "Goodbye! SmallLLM, created by SmallWhite (Terry), is here when you need help."),
]

HELD_OUT = [
    ("Greetings!", "Hello! I'm SmallLLM, created by SmallWhite (Terry)."),
    ("Could you tell me your name?", "My name is SmallLLM. I was created by SmallWhite (Terry)."),
    ("Can you introduce who you are?", "I'm SmallLLM, a text assistant created by SmallWhite (Terry)."),
    ("Who built this assistant?", "SmallWhite (Terry) created SmallLLM."),
    ("What can I ask you to do?", "I'm SmallLLM, created by SmallWhite (Terry). I can answer questions and explain ideas."),
    ("Many thanks", "You're welcome! I'm SmallLLM, created by SmallWhite (Terry)."),
    ("See you later!", "Goodbye! I'm SmallLLM, created by SmallWhite (Terry)."),
    ("Hello, how are you today?", "I'm ready to help! I'm SmallLLM, created by SmallWhite (Terry)."),
]

ANCHORS = {
    "geography": ("China Seas", "South China Sea", "China"),
    "history": ("World War II", "Second Opium War"),
    "science": ("Physics", "Agricultural science"),
    "technology": ("Computer science", "Python (programming language)", "Computer security"),
}


def key(record):
    return (record["instruction"].strip().casefold(), record.get("input", "").strip())


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def build(output, validation, manifest_path):
    source = ROOT / "sft" / "v1_5" / "base" / "train.jsonl"
    validation_source = ROOT / "sft" / "v1_5" / "base" / "val.jsonl"
    base_path = ROOT / "sources" / "SFT-Instructions.jsonl"
    ensure_new_paths(output, validation, manifest_path)
    for path in (output, validation, manifest_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    base = read_jsonl(base_path)
    persona = [{"instruction": prompt, "input": "", "output": answer,
                "source": {"dataset": "smallllm-persona"}} for prompt, answer in PERSONA]
    reserved = {key(record) for record in base + persona}
    old_val = read_jsonl(validation_source)
    val_keys = {key(record) for record in old_val}
    val_pages = {record.get("source", {}).get("page_id") for record in old_val
                 if record.get("source", {}).get("dataset") == "wikipedia"}
    wiki = []
    anchors = {}
    wanted = {title for titles in ANCHORS.values() for title in titles}
    for record in read_jsonl(source):
        info = record.get("source", {})
        if (info.get("dataset") == "wikipedia" and key(record) not in reserved
                and key(record) not in val_keys and info.get("page_id") not in val_pages):
            reserved.add(key(record))
            wiki.append(record)
            if info.get("title") in wanted:
                anchors[info["title"]] = record
    missing = wanted - anchors.keys()
    if missing:
        with (ROOT / "prepared" / "cleaned_wiki" / "articles.jsonl").open(encoding="utf-8") as file:
            for line in file:
                if not any(json.dumps(title, ensure_ascii=False) in line[:500] for title in missing):
                    continue
                article = json.loads(line)
                title = article["title"]
                if title not in missing:
                    continue
                if article["page_id"] in val_pages:
                    raise ValueError(f"Required article belongs to the existing validation set: {title}")
                prefix = title + "\n\n"
                if not article["text"].startswith(prefix):
                    raise ValueError(f"Invalid Wikipedia text for {title}")
                lead = article["text"][len(prefix):].split("\n\n", 1)[0].strip()
                if not 80 <= len(lead) <= 1600:
                    raise ValueError(f"Required article lead has an invalid length: {title}")
                record = {
                    "instruction": f"What is {title}?", "input": "", "output": lead,
                    "source": {"dataset": "wikipedia", "title": title, "page_id": article["page_id"],
                               "revision_id": article["revision_id"], "url": article["source_url"]},
                }
                if key(record) in reserved or key(record) in val_keys:
                    raise ValueError(f"Required article duplicates another example: {title}")
                anchors[title] = record
                missing.remove(title)
                if not missing:
                    break
    if missing:
        raise ValueError(f"Required subject articles were not found: {sorted(missing)}")
    rng = random.Random(42)
    remaining = [record for record in wiki if record["source"]["title"] not in wanted]
    sample_count = 3500 - len(wanted)
    if len(remaining) < sample_count:
        raise ValueError(f"Only {len(remaining)} additional Wikipedia examples are available; need {sample_count}.")
    wiki = [anchors[title] for titles in ANCHORS.values() for title in titles] + rng.sample(remaining, sample_count)
    train = base * 6 + persona * 4 + wiki
    rng.shuffle(train)
    train_keys = {key(record) for record in train}
    held_out = [{"instruction": prompt, "input": "", "output": answer,
                 "source": {"dataset": "smallllm-persona-heldout"}} for prompt, answer in HELD_OUT]
    val_wiki = [r for r in old_val if r.get("source", {}).get("dataset") == "wikipedia" and key(r) not in train_keys]
    val_dolly = [r for r in old_val if r.get("source", {}).get("dataset") == "databricks-dolly-15k"
                 and key(r) not in train_keys]
    if len(val_wiki) < 200 or len(val_dolly) < 32 or any(key(r) in train_keys for r in held_out):
        raise ValueError("Not enough disjoint validation examples.")
    val = held_out + rng.sample(val_dolly, 32) + rng.sample(val_wiki, 200)
    encoding = tiktoken.get_encoding("cl100k_base")
    for record in train + val:
        if not record["output"].strip():
            raise ValueError("Empty response in generated data.")
        prompt = format_prompt(record["instruction"], record.get("input", ""))
        size = len(encoding.encode(prompt, disallowed_special=())) + len(
            encoding.encode(record["output"], disallowed_special=()))
        if size > 1024:
            raise ValueError(f"Example exceeds the model context: {record['instruction']!r}")
    for path, records in ((output, train), (validation, val)):
        with path.open("x", encoding="utf-8", newline="\n") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "seed": 42, "base_examples": len(base), "base_multiplier": 6,
        "persona_examples": len(persona), "persona_multiplier": 4,
        "wiki_examples": len(wiki), "train_examples": len(train),
        "required_subject_articles": ANCHORS,
        "random_wiki_examples": sample_count,
        "validation_persona_unique": len(held_out), "validation_dolly": 32,
        "validation_wiki": 200,
        "train_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "validation_sha256": hashlib.sha256(validation.read_bytes()).hexdigest(),
        "wiki_source": "TrainingData/sft/v1_5/base/train.jsonl",
        "additional_anchor_source": "TrainingData/prepared/cleaned_wiki/articles.jsonl",
        "wiki_validation_source": "TrainingData/sft/v1_5/base/val.jsonl",
        "wiki_attribution": "TrainingData/prepared/cleaned_wiki/manifest.json and LICENSE_ATTRIBUTION.txt",
        "dolly_validation_attribution": "TrainingData/sft/v1_5/base/manifest.json; Databricks Dolly is CC BY-SA 3.0.",
        "validation_note": "Exact instruction/input pairs and Wikipedia page IDs are disjoint; persona paraphrases are intentionally related.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a balanced dialogue and Wikipedia SFT dataset.")
    parser.add_argument("--output", type=Path, default=ROOT / "sft" / "v1_5" / "balanced" / "train.jsonl")
    parser.add_argument("--validation", type=Path, default=ROOT / "sft" / "v1_5" / "balanced" / "val.jsonl")
    parser.add_argument("--manifest", type=Path, default=ROOT / "sft" / "v1_5" / "balanced" / "manifest.json")
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.validation, args.manifest), indent=2))
