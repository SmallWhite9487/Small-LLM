import argparse
import hashlib
import json
from pathlib import Path

import torch

from app import create_app, load_model


CASES = (
    ("greeting", "hello", ()),
    ("persona", "introduce yourself", ()),
    ("knowledge", "what is python?", ()),
    ("knowledge", "what is china seas?", ()),
    ("arithmetic", "What is 2 + 3?", ()),
    ("instruction", "Write one sentence about the Moon.", ()),
    ("history", "what is python?", (("hello", "Hello! I'm SmallLLM."),)),
    ("history", "What was my previous question?", (("What is Python?", "Python is a programming language."),)),
)


class EnglishOnly:
    def translate_to_english(self, text):
        return text, "en"

    def translate_from_english(self, text, target_language):
        if target_language != "en":
            raise ValueError(f"Unexpected language: {target_language}")
        return text


def main():
    parser = argparse.ArgumentParser(description="Run fixed English chat probes; inspect answers manually.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite an evaluation report: {args.output}")
    model, tokenizer, device, _ = load_model(args.checkpoint)
    web = create_app(model, tokenizer, device, args.max_new_tokens, 0, "",
                     translation_service=EnglishOnly(), repetition_penalty=1.2,
                     allow_training_mode=False)
    client = web.test_client()
    results = []
    for category, prompt, turns in CASES:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        response = client.post("/api/chat", json={"message": prompt, "history": [
            {"prompt": question, "response": answer} for question, answer in turns
        ]})
        body = response.get_json()
        if response.status_code != 200:
            raise RuntimeError(f"Chat evaluation failed for {category}: {body}")
        results.append({"category": category, "prompt": prompt, "history": [
            {"prompt": question, "response": answer} for question, answer in turns
        ], "response": body["response"]})
        print(f"Evaluated {category}: {prompt}", flush=True)
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(block)
    report = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": digest.hexdigest(),
              "max_new_tokens": args.max_new_tokens, "seed": args.seed, "results": results,
              "note": "Small fixed diagnostic probe, not a standardized benchmark; assess factual accuracy manually."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Saved evaluation to {args.output}")


if __name__ == "__main__":
    main()
