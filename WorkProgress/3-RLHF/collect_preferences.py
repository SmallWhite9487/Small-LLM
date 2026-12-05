import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "1-Training"))
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "2-SFT"))
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "3-RLHF"))
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress"))
sys.path.insert(0, str(PROJECT_ROOT))

from common import load_preferences, model_and_tokenizer
from configuration import load_config, resolve_config_path
from train_sft import format_prompt


def load_instruction_examples(data_path, limit):
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"SFT instruction data not found: {path}")

    examples = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error
        if not isinstance(record, dict):
            raise ValueError(f"Line {line_number} of {path} must be a JSON object")
        instruction = record.get("instruction")
        answer = record.get("output")
        input_text = record.get("input", "")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"Line {line_number} of {path} must have a non-empty instruction")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Line {line_number} of {path} must have a non-empty output")
        if not isinstance(input_text, str):
            raise ValueError(f"Line {line_number} of {path} must have a string input")
        examples.append({"prompt": instruction, "input": input_text, "answer": answer})
        if len(examples) >= limit:
            break

    if not examples:
        raise ValueError(f"No usable instruction examples were found in: {path}")
    return examples


def make_preference_record(prompt, answer_a, answer_b, preferred):
    if preferred == "A":
        chosen, rejected = answer_a, answer_b
    elif preferred == "B":
        chosen, rejected = answer_b, answer_a
    else:
        raise ValueError("preferred must be 'A' or 'B'")
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def main():
    config = load_config()
    version_parser = argparse.ArgumentParser(add_help=False)
    version_parser.add_argument("--version", choices=("v1", "v1_5"), default="v1")
    version, _ = version_parser.parse_known_args()
    rlhf_config = config["rlhf_v1_5" if version.version == "v1_5" else "rlhf"]
    collection_config = rlhf_config["preference_collection"]
    parser = argparse.ArgumentParser(
        description="Collect human preference labels for SFT and generated responses."
    )
    parser.add_argument("--version", choices=("v1", "v1_5"), default="v1")
    parser.add_argument(
        "--source-data",
        type=Path,
        default=resolve_config_path(collection_config["source_data_path"]),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=resolve_config_path(collection_config["checkpoint_path"]),
    )
    parser.add_argument(
        "--output", type=Path, default=resolve_config_path(rlhf_config["preference_data_path"])
    )
    parser.add_argument("--max-examples", type=int, default=collection_config["max_examples"])
    parser.add_argument("--max-new-tokens", type=int, default=collection_config["max_new_tokens"])
    parser.add_argument("--temperature", type=float, default=collection_config["temperature"])
    parser.add_argument("--top-k", type=int, default=collection_config["top_k"])
    parser.add_argument(
        "--append",
        action="store_true",
        help="Add more human-rated pairs to an existing preference file.",
    )
    args = parser.parse_args()

    if args.max_examples < 1 or args.max_new_tokens < 1 or args.temperature <= 0 or args.top_k < 1:
        parser.error("--max-examples, --max-new-tokens, --top-k, and --temperature must be positive")

    existing_preferences = []
    split_paths = {
        resolve_config_path(rlhf_config[key]).resolve()
        for key in ("preference_data_path", "validation_data_path")
        if key in rlhf_config
    }
    if args.version == "v1_5" and args.output.resolve() in split_paths:
        if args.append or not args.output.is_file():
            parser.error(
                "Do not collect directly into a v1.5 train or validation split. "
                "Use --output with a separate raw file and rebuild both splits with prepare_preferences.py."
            )
    if args.output.is_file():
        try:
            existing_preferences = load_preferences(args.output)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        if not args.append:
            print(
                f"Found {len(existing_preferences)} preference pair(s) in {args.output}; "
                "skipping collection. Use --append to add more."
            )
            return

    if not args.checkpoint.is_file():
        parser.error(f"SFT checkpoint not found: {args.checkpoint}")
    try:
        examples = load_instruction_examples(args.source_data, args.max_examples)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    arch_version = checkpoint.get("arch_version")
    if (args.version == "v1_5") != (arch_version in ("v1.5", "v1.5-sft", "v1.5-rlhf")):
        parser.error("Selected version does not match the checkpoint architecture.")
    model, tokenizer = model_and_tokenizer(checkpoint["model_config"], arch_version)
    model = model.to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    model.eval()
    saved_count = 0

    print("For each prompt, compare the SFT example with a model-generated answer.")
    print("Choose A or B, S to skip, or Q to finish and save your selections.")
    for index, example in enumerate(examples, start=1):
        prompt = example["prompt"]
        prompt_ids = tokenizer.encode(format_prompt(prompt, example["input"]))
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        generated_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            eos_token_id=tokenizer.enc.eot_token,
        )
        generated_tokens = generated_ids[0, len(prompt_ids):].tolist()
        if generated_tokens and generated_tokens[-1] == tokenizer.enc.eot_token:
            generated_tokens.pop()
        generated_answer = tokenizer.decode(generated_tokens).strip()
        if not generated_answer:
            print(f"\n[{index}/{len(examples)}] Skipping: model generated an empty answer.")
            continue

        candidates = [example["answer"], generated_answer]
        if index % 2 == 0:
            candidates.reverse()
        print(f"\n[{index}/{len(examples)}] Prompt:\n{prompt}")
        if example["input"]:
            print(f"\nInput:\n{example['input']}")
        print(f"\nA:\n{candidates[0]}")
        print(f"\nB:\n{candidates[1]}")
        while True:
            preferred = input("\nPreferred answer [A/B, S=skip, Q=finish]: ").strip().upper()
            if preferred in {"A", "B", "S", "Q"}:
                break
            print("Enter A, B, S, or Q.")
        if preferred == "Q":
            break
        if preferred == "S":
            continue
        preference = make_preference_record(
            prompt, candidates[0], candidates[1], preferred
        )
        if example["input"]:
            preference["input"] = example["input"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as file:
            file.write(json.dumps(preference, ensure_ascii=False) + "\n")
        saved_count += 1

    if not saved_count:
        if existing_preferences:
            print("No new preference pairs were selected; the existing file was unchanged.")
            return
        parser.error("No preference pairs were selected; nothing was saved.")

    print(f"Saved {saved_count} human preference pair(s) to: {args.output}")


if __name__ == "__main__":
    main()
