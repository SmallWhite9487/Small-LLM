import argparse
import hashlib
import json
import math
import os
import sys
import warnings
from pathlib import Path

import tiktoken
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "WorkProgress"))
sys.path.insert(0, str(ROOT / "WorkProgress" / "1-Training"))

from configuration import load_config, resolve_config_path
from model_v1_5 import GPTV15
from train_v1_5 import make_optimizer, make_scheduler, precision_context
from train_sft import collate_batch, format_prompt


DATA_PATH_RELOCATIONS = {
    "TrainingData/SFT-Instructions-v1_5_clean.jsonl": "TrainingData/sft/v1_5/balanced/train.jsonl",
    "TrainingData/sft_v1_5/val_balanced.jsonl": "TrainingData/sft/v1_5/balanced/val.jsonl",
}


def matching_resume_config(saved, current):
    if not isinstance(saved, dict):
        return False
    normalized = dict(saved)
    for key in ("data_path", "validation_path"):
        value = normalized.get(key)
        if isinstance(value, str):
            normalized[key] = DATA_PATH_RELOCATIONS.get(value, value)
    return normalized == current


class JsonlDataset(Dataset):
    def __init__(self, path, context_length):
        self.path = Path(path)
        self.context_length = context_length
        self.encoding = tiktoken.get_encoding("cl100k_base")
        self.offsets = []
        self.digest = hashlib.sha256()
        with self.path.open("rb") as file:
            while True:
                offset = file.tell()
                line = file.readline()
                if not line:
                    break
                self.digest.update(line)
                if line.strip():
                    self.offsets.append(offset)
        if not self.offsets:
            raise ValueError(f"No examples in {path}")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as file:
            file.seek(self.offsets[index])
            record = json.loads(file.readline())
        prompt = format_prompt(record["instruction"], record.get("input", ""))
        prompt_ids = self.encoding.encode(prompt, disallowed_special=())
        answer_ids = self.encoding.encode(record["output"], disallowed_special=())
        if not answer_ids or len(prompt_ids) >= self.context_length:
            raise ValueError(f"Empty answer or oversized prompt at index {index} in {self.path}")
        available = self.context_length - len(prompt_ids)
        if len(answer_ids) > available:
            warnings.warn(f"Truncating response at index {index} in {self.path}; EOS is preserved.")
            answer_ids = answer_ids[:available]
        tokens = torch.tensor(prompt_ids + answer_ids + [self.encoding.eot_token], dtype=torch.long)
        labels = tokens[1:].clone()
        labels[:len(prompt_ids) - 1] = -100
        return tokens[:-1], labels


def pretrained_model(path, device, completion_path=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("arch_version") != "v1.5":
        raise ValueError("SFT requires a v1.5 pretraining checkpoint.")
    if checkpoint.get("progress", {}).get("epoch", -1) < checkpoint.get("resume_config", {}).get("epochs", math.inf):
        if completion_path is None:
            raise ValueError("Pretraining has not completed its configured schedule.")
        checkpoint.pop("optimizer_state_dict", None)
        completed = torch.load(completion_path, map_location="cpu", weights_only=False)
        progress = checkpoint["progress"]
        end = completed.get("progress", {})
        if (completed.get("arch_version") != "v1.5"
                or not checkpoint.get("dataset_identity")
                or completed.get("dataset_identity") != checkpoint["dataset_identity"]
                or completed.get("model_config") != checkpoint.get("model_config")
                or completed.get("resume_config") != checkpoint.get("resume_config")
                or end.get("epoch", -1) < checkpoint["resume_config"]["epochs"]
                or end.get("optimizer_steps", -1) < progress.get("optimizer_steps", math.inf)
                or not isinstance(progress.get("best_val_loss"), (int, float))
                or not math.isfinite(progress["best_val_loss"])
                or end.get("best_val_loss") != progress["best_val_loss"]):
            raise ValueError("Completed pretraining checkpoint does not verify the selected best checkpoint.")
        del completed
        print(f"Verified best checkpoint against completed pretraining: {completion_path}", flush=True)
    settings = checkpoint["model_config"]
    if checkpoint.get("context_length") != settings["context_length"] or checkpoint.get("weight_tying") != settings["weight_tying"]:
        raise ValueError("Pretraining checkpoint architecture metadata is inconsistent.")
    weights = checkpoint["model_state_dict"]
    if settings["weight_tying"] and not torch.equal(weights["token_embedding.weight"], weights["output_head.weight"]):
        raise ValueError("Pretraining checkpoint has conflicting tied weights.")
    model = GPTV15(**settings)
    model.load_state_dict(weights, strict=True)
    del checkpoint, weights
    return model.to(device), settings


def save(path, model, optimizer, settings, config, identity, epoch, best, scheduler=None):
    temporary = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    if temporary.exists():
        raise FileExistsError(f"Temporary checkpoint already exists: {temporary}")
    torch.save({"arch_version": "v1.5-sft", "model_config": settings,
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "config": config, "dataset_identity": identity, "epoch": epoch, "best_val_loss": best,
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None}, temporary)
    os.replace(temporary, path)
    print(f"Saved {path}", flush=True)


def validate(model, loader, device, bf16, weighting="tokens"):
    model.eval()
    total = weight = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            with precision_context(device, bf16):
                if weighting == "examples":
                    logits, _ = model(inputs)
                    weighted_loss = example_loss_sum(logits, labels)
                    count = inputs.size(0)
                else:
                    loss = model(inputs, labels)[1]
                    count = (labels != -100).sum().item()
                    weighted_loss = loss * count
            if not torch.isfinite(weighted_loss):
                raise ValueError("Non-finite SFT validation loss.")
            total += weighted_loss.item()
            weight += count
    if not weight:
        raise ValueError("Validation contains no response tokens.")
    return total / weight


def example_loss_sum(logits, labels):
    counts = (labels != -100).sum(dim=1)
    if torch.any(counts == 0):
        raise ValueError("SFT example has no response tokens.")
    losses = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none")
    return (losses.view_as(labels).sum(dim=1) / counts).sum()


def train(config, device, resume=False):
    for key in ("epochs", "batch_size", "gradient_accumulation_steps"):
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    checkpoint = resolve_config_path(config["checkpoint_path"])
    if "latest_checkpoint_path" in config:
        latest = resolve_config_path(config["latest_checkpoint_path"])
        best = resolve_config_path(config["output_path"])
    else:
        latest = resolve_config_path(config["output_path"])
        best = resolve_config_path(config["best_checkpoint_path"])
    completion = resolve_config_path(config["completion_checkpoint_path"]) if "completion_checkpoint_path" in config else None
    allowed = (ROOT / "Models" / "v1_5").resolve()
    paths = (checkpoint, latest, best) + ((completion,) if completion is not None else ())
    if any(not p.resolve().is_relative_to(allowed) for p in paths):
        raise ValueError("v1.5 checkpoints must be under Models/v1_5.")
    if len({p.resolve() for p in (checkpoint, latest, best)}) != 3:
        raise ValueError("Pretraining, latest and best checkpoint paths must be different.")
    if not resume and (latest.exists() or best.exists()):
        raise FileExistsError("SFT checkpoint already exists; resume instead of overwriting it.")
    if resume and (not latest.is_file() or not best.is_file()):
        raise FileNotFoundError("Resuming requires both the latest and best SFT checkpoints.")
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(config["seed"])
    model, settings = pretrained_model(checkpoint, device, completion)
    train = JsonlDataset(resolve_config_path(config["data_path"]), settings["context_length"])
    val = JsonlDataset(resolve_config_path(config["validation_path"]), settings["context_length"])
    identity = {"train": train.digest.hexdigest(), "val": val.digest.hexdigest(),
                "pretrained_size": checkpoint.stat().st_size, "pretrained_mtime_ns": checkpoint.stat().st_mtime_ns}
    if completion is not None:
        identity["completion_size"] = completion.stat().st_size
        identity["completion_mtime_ns"] = completion.stat().st_mtime_ns
    weighting = config.get("loss_weighting", "tokens")
    if weighting not in ("tokens", "examples"):
        raise ValueError("loss_weighting must be 'tokens' or 'examples'.")
    optimizer, fused = make_optimizer(model, config, device)
    scheduler = None
    if "warmup_ratio" in config:
        ratio = config["warmup_ratio"]
        total_steps = math.ceil(math.ceil(len(train) / config["batch_size"])
                                / config["gradient_accumulation_steps"]) * config["epochs"]
        if not 0 < ratio < 1:
            raise ValueError("warmup_ratio must be in (0, 1).")
        warmup = max(1, round(total_steps * ratio))
        scheduler = make_scheduler(optimizer, warmup, total_steps, config["min_lr_ratio"])
    epoch, best_loss = 0, None
    if resume:
        payload = torch.load(latest, map_location="cpu", weights_only=False)
        if (payload.get("arch_version") != "v1.5-sft" or payload.get("model_config") != settings
                or not matching_resume_config(payload.get("config"), config)
                or payload.get("dataset_identity") != identity):
            raise ValueError("SFT checkpoint settings or dataset do not match.")
        model.load_state_dict(payload["model_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None:
            if payload.get("scheduler_state_dict") is None:
                raise ValueError("SFT checkpoint does not contain scheduler state.")
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        elif payload.get("scheduler_state_dict") is not None:
            raise ValueError("SFT checkpoint unexpectedly contains scheduler state.")
        epoch, best_loss = payload["epoch"], payload["best_val_loss"]
        if (not isinstance(epoch, int) or epoch < 1 or not isinstance(best_loss, (int, float))
                or not math.isfinite(best_loss)):
            raise ValueError("Invalid SFT checkpoint progress or validation loss.")
        torch.set_rng_state(payload["torch_rng_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(payload["cuda_rng_state"])
        elif payload["cuda_rng_state"] is not None:
            raise ValueError("CUDA SFT checkpoint cannot be resumed on CPU.")
        del payload
        previous_best = torch.load(best, map_location="cpu", weights_only=False)
        if (previous_best.get("arch_version") != "v1.5-sft" or previous_best.get("model_config") != settings
                or not matching_resume_config(previous_best.get("config"), config)
                or previous_best.get("dataset_identity") != identity):
            raise ValueError("Best SFT checkpoint settings or dataset do not match.")
        stored_best = previous_best["best_val_loss"]
        if not isinstance(stored_best, (int, float)) or not math.isfinite(stored_best) or stored_best > best_loss:
            raise ValueError("Best SFT checkpoint validation loss is inconsistent.")
        best_loss = stored_best
        del previous_best
    if epoch >= config["epochs"]:
        raise ValueError("The configured SFT schedule has already completed.")
    val_loader = DataLoader(val, batch_size=config["batch_size"], shuffle=False,
                            collate_fn=lambda batch: collate_batch(batch, train.encoding.eot_token))
    print(f"Device: {device}; BF16: {bf16}; fused AdamW: {fused}; train: {len(train)}, val: {len(val)}", flush=True)
    for current in range(epoch, config["epochs"]):
        generator = torch.Generator().manual_seed(config["seed"] + current)
        loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True, generator=generator,
                            collate_fn=lambda batch: collate_batch(batch, train.encoding.eot_token))
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = total_weight = pending_weight = pending_batches = 0
        for index, (inputs, labels) in enumerate(loader, 1):
            inputs, labels = inputs.to(device), labels.to(device)
            with precision_context(device, bf16):
                if weighting == "examples":
                    logits, _ = model(inputs)
                    weighted_loss = example_loss_sum(logits, labels)
                    count = inputs.size(0)
                else:
                    loss = model(inputs, labels)[1]
                    count = (labels != -100).sum().item()
                    weighted_loss = loss * count
            if not torch.isfinite(weighted_loss):
                raise ValueError("Non-finite SFT training loss.")
            weighted_loss.backward()
            loss_sum += weighted_loss.item()
            total_weight += count
            pending_weight += count
            pending_batches += 1
            if pending_batches == config["gradient_accumulation_steps"] or index == len(loader):
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(pending_weight)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                pending_weight = pending_batches = 0
            if index % 500 == 0:
                print(f"Epoch {current + 1}: {index}/{len(loader)} micro-batches", flush=True)
        validation_loss = validate(model, val_loader, device, bf16, weighting)
        improved = best_loss is None or validation_loss < best_loss
        if improved:
            best_loss = validation_loss
        print(f"Epoch {current + 1}/{config['epochs']}: train ({weighting}) {loss_sum / total_weight:.6f}; validation ({weighting}) {validation_loss:.6f}", flush=True)
        if improved:
            save(best, model, optimizer, settings, config, identity, current + 1, best_loss, scheduler)
        save(latest, model, optimizer, settings, config, identity, current + 1, best_loss, scheduler)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a completed v1.5 model.")
    parser.add_argument("--resume", action="store_true", help="Resume at the last completed epoch.")
    parser.add_argument("--config", type=Path, help="Use a standalone SFT configuration JSON object.")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("v1.5 SFT requires BF16-capable CUDA.")
    if args.config is not None:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("SFT configuration must be a JSON object.")
    else:
        config = load_config()["sft_v1_5"]
    train(config, device, args.resume)


if __name__ == "__main__":
    main()
