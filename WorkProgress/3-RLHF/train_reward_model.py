import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "1-Training"))
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "2-SFT"))
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "3-RLHF"))
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress"))
sys.path.insert(0, str(PROJECT_ROOT))

from configuration import load_config, resolve_config_path
from common import load_preferences, tokenizer_for_architecture
from reward_model import PreferenceRewardModel
from train_sft import format_prompt


class PreferenceDataset(Dataset):
    def __init__(self, preferences, tokenizer, context_length):
        self.examples = []
        for record in preferences:
            prompt_ids = tokenizer.encode(format_prompt(record["prompt"], record.get("input", "")))
            chosen_ids = tokenizer.encode(record["chosen"])
            rejected_ids = tokenizer.encode(record["rejected"])
            if context_length < 2:
                raise ValueError("Reward model context must hold at least a prompt and response token.")
            prompt_budget = min(len(prompt_ids), max(1, context_length // 2))
            response_budget = context_length - prompt_budget
            chosen_ids, rejected_ids = chosen_ids[:response_budget], rejected_ids[:response_budget]
            if not chosen_ids or not rejected_ids or chosen_ids == rejected_ids:
                raise ValueError("Preference responses are empty or identical after tokenization/truncation.")
            available_prompt = context_length - max(len(chosen_ids), len(rejected_ids))
            prompt_ids = prompt_ids[-available_prompt:]
            chosen = prompt_ids + chosen_ids
            rejected = prompt_ids + rejected_ids
            self.examples.append((chosen, rejected))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def collate_preferences(batch, pad_token_id):
    sequences = [sequence for pair in batch for sequence in pair]
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    input_ids = torch.full(
        (len(sequences), int(lengths.max())), pad_token_id, dtype=torch.long
    )
    for row, sequence in enumerate(sequences):
        input_ids[row, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
    return input_ids, lengths


def main():
    config = load_config()
    version_parser = argparse.ArgumentParser(add_help=False)
    version_parser.add_argument("--version", choices=("v1", "v1_5"), default="v1")
    version, _ = version_parser.parse_known_args()
    training_config = config["rlhf_v1_5" if version.version == "v1_5" else "rlhf"]
    reward_config = training_config["reward_model"]
    parser = argparse.ArgumentParser(description="Train a reward model from response preferences.")
    parser.add_argument("--version", choices=("v1", "v1_5"), default="v1")
    parser.add_argument("--validation", type=Path, default=(
        resolve_config_path(training_config["validation_data_path"]) if "validation_data_path" in training_config else None
    ))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=resolve_config_path(reward_config["base_checkpoint_path"]),
    )
    parser.add_argument(
        "--data", type=Path, default=resolve_config_path(training_config["preference_data_path"])
    )
    parser.add_argument(
        "--output", type=Path, default=resolve_config_path(reward_config["output_path"])
    )
    parser.add_argument("--epochs", type=int, default=reward_config["epochs"])
    parser.add_argument("--batch-size", type=int, default=reward_config["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=reward_config["learning_rate"])
    backbone_group = parser.add_mutually_exclusive_group()
    backbone_group.add_argument(
        "--train-backbone",
        action="store_true",
        help="Fine-tune the GPT backbone too; this uses substantially more memory.",
    )
    backbone_group.add_argument(
        "--freeze-backbone", action="store_false", dest="train_backbone"
    )
    parser.set_defaults(train_backbone=reward_config["train_backbone"])
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Base model checkpoint not found: {args.checkpoint}")
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("--epochs and --batch-size must be positive; --learning-rate must be positive")
    if args.version == "v1_5" and args.output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing reward model: {args.output}")

    try:
        preferences = load_preferences(args.data)
    except (FileNotFoundError, ValueError) as error:
        parser.error(
            f"{error}\n"
            "Create a JSONL file with one preference per line. Each record must have "
            "non-empty 'prompt', 'chosen', and 'rejected' strings, for example: "
            '{"prompt":"Explain gravity simply.","chosen":"Gravity attracts objects.",'
            '"rejected":"Gravity is a type of light."}'
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_config = checkpoint["model_config"]
    arch_version = checkpoint.get("arch_version")
    if (args.version == "v1_5") != (arch_version in ("v1.5", "v1.5-sft", "v1.5-rlhf")):
        parser.error("Selected version does not match the checkpoint architecture.")
    tokenizer = tokenizer_for_architecture(model_config, arch_version)
    dataset = PreferenceDataset(preferences, tokenizer, model_config["context_length"])
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=reward_config["shuffle"],
        num_workers=reward_config["num_workers"],
        collate_fn=lambda batch: collate_preferences(batch, tokenizer.enc.eot_token),
    )

    reward_model = PreferenceRewardModel(model_config, args.train_backbone, arch_version).to(device)
    reward_model.backbone.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    validation_loader = None
    if args.validation is not None:
        validation = load_preferences(args.validation)
        train_prompts = {tuple(" ".join(row.get(key, "").split()).casefold() for key in ("prompt", "input")) for row in preferences}
        val_prompts = {tuple(" ".join(row.get(key, "").split()).casefold() for key in ("prompt", "input")) for row in validation}
        if train_prompts & val_prompts:
            raise ValueError("Reward training and validation prompts must be disjoint.")
        validation_loader = DataLoader(
            PreferenceDataset(validation, tokenizer, model_config["context_length"]),
            batch_size=args.batch_size, shuffle=False,
            collate_fn=lambda batch: collate_preferences(batch, tokenizer.enc.eot_token),
        )
    reward_model.train()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in reward_model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=reward_config["weight_decay"],
        betas=tuple(reward_config["betas"]),
        eps=reward_config["epsilon"],
    )
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    correct = 0
    comparisons = 0

    for epoch in range(args.epochs):
        total_loss = 0.0
        correct = 0
        comparisons = 0
        for input_ids, lengths in dataloader:
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            scores = reward_model(input_ids, lengths)
            chosen_scores, rejected_scores = scores[0::2], scores[1::2]
            loss = -F.logsigmoid(chosen_scores - rejected_scores).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                (parameter for parameter in reward_model.parameters() if parameter.requires_grad),
                max_norm=1.0,
            )
            optimizer.step()
            total_loss += loss.item()
            correct += (chosen_scores > rejected_scores).sum().item()
            comparisons += len(chosen_scores)
        print(
            f"Epoch {epoch + 1}/{args.epochs}, loss: {total_loss / len(dataloader):.4f}, "
            f"preference accuracy: {correct / comparisons:.1%}"
        )

    validation_accuracy = None
    if validation_loader is not None:
        reward_model.eval()
        validation_correct = validation_count = 0
        with torch.no_grad():
            for input_ids, lengths in validation_loader:
                scores = reward_model(input_ids.to(device), lengths.to(device))
                validation_correct += (scores[0::2] > scores[1::2]).sum().item()
                validation_count += len(scores[0::2])
        validation_accuracy = validation_correct / validation_count
        print(f"Held-out preference accuracy: {validation_accuracy:.1%} ({validation_count} pairs).")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": model_config,
            "arch_version": arch_version,
            "model_state_dict": reward_model.state_dict(),
            "train_backbone": args.train_backbone,
            "training_metadata": {
                "algorithm": "pairwise preference reward model",
                "started_at": started_at.isoformat(),
                "duration_seconds": time.perf_counter() - started,
                "epochs": args.epochs,
                "examples": len(dataset),
                "preference_accuracy": correct / comparisons,
                "validation_accuracy": validation_accuracy,
                "validation_examples": validation_count if validation_loader is not None else 0,
                "learning_rate": args.learning_rate,
                "weight_decay": reward_config["weight_decay"],
                "train_backbone": args.train_backbone,
                "base_checkpoint": str(args.checkpoint),
            },
        },
        args.output,
    )
    print(f"Saved reward model to: {args.output}")


if __name__ == "__main__":
    main()
