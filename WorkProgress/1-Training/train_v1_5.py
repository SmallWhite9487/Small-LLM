import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import tiktoken
from torch.utils.data import DataLoader, Sampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress"))
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "0-DataCleaning"))

from configuration import load_config, resolve_config_path
from cleaning_common.memmap_dataset import MemmapDataset, StridedSampler
from model_v1_5 import GPTV15


VERSION = "v1.5"
MODEL_KEYS = ("vocab_size", "emb_dim", "context_length", "num_heads", "num_layers",
              "dropout", "weight_tying", "use_checkpointing")
RESUME_KEYS = ("batch_size", "stride", "gradient_accumulation_steps", "max_batches",
               "seed", "learning_rate", "weight_decay", "betas", "epsilon",
               "epochs", "warmup_steps", "min_lr_ratio", "eval_batches", "checkpoint_interval_steps")


def load_dataset_info(directory):
    directory = Path(directory)
    meta_path = directory / "meta.json"
    raw_meta = meta_path.read_bytes()
    meta = json.loads(raw_meta)
    if (meta["tokenizer"], meta["vocab_size"], meta["eot_token_id"],
            meta["dtype"], meta["endianness"]) != ("cl100k_base", 100277, 100257, "uint32", "little"):
        raise ValueError("Binary dataset metadata does not match the v1.5 tokenizer and uint32 format.")
    identity = {"meta_sha256": hashlib.sha256(raw_meta).hexdigest()}
    for split in ("train", "val"):
        path = directory / f"{split}.bin"
        stat = path.stat()
        if stat.st_size != 4 * meta[f"{split}_tokens"]:
            raise ValueError(f"{split}.bin size does not match metadata.")
        identity[split] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return meta, identity


def model_config(config, meta):
    return {
        "vocab_size": meta["vocab_size"], "emb_dim": config["embedding_dim"],
        "context_length": config["context_length"], "num_heads": config["num_heads"],
        "num_layers": config["num_layers"], "dropout": config["dropout"],
        "weight_tying": config["weight_tying"], "use_checkpointing": config["use_checkpointing"],
    }


def validate_config(config):
    for key in ("batch_size", "context_length", "stride", "embedding_dim", "num_heads", "num_layers",
                    "gradient_accumulation_steps", "epochs", "max_batches", "eval_batches",
                    "checkpoint_interval_steps", "logging_interval_steps", "warmup_steps",
                    "sample_max_new_tokens", "sample_top_k"):
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if config["embedding_dim"] % config["num_heads"]:
        raise ValueError("embedding_dim must be divisible by num_heads.")
    if not 0 <= config["dropout"] < 1:
        raise ValueError("dropout must be in [0, 1).")
    if not isinstance(config["weight_tying"], bool) or not isinstance(config["use_checkpointing"], bool):
        raise ValueError("weight_tying and use_checkpointing must be boolean.")
    if not isinstance(config["sample_prompt"], str) or not config["sample_prompt"].strip():
        raise ValueError("sample_prompt must be non-empty.")
    if not math.isfinite(config["sample_temperature"]) or config["sample_temperature"] <= 0:
        raise ValueError("sample_temperature must be positive and finite.")
    if (not math.isfinite(config["learning_rate"]) or config["learning_rate"] <= 0
            or not math.isfinite(config["weight_decay"]) or config["weight_decay"] < 0
            or not math.isfinite(config["epsilon"]) or config["epsilon"] <= 0
            or len(config["betas"]) != 2 or any(not 0 <= beta < 1 for beta in config["betas"])):
        raise ValueError("Invalid optimizer settings.")


def make_optimizer(model, config, device):
    options = dict(lr=config["learning_rate"], weight_decay=config["weight_decay"],
                   betas=tuple(config["betas"]), eps=config["epsilon"])
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(model.parameters(), fused=True, **options), True
        except (TypeError, RuntimeError) as error:
            print(f"Fused AdamW unavailable ({error}); using standard AdamW.", flush=True)
    return torch.optim.AdamW(model.parameters(), **options), False


def precision_context(device, bf16):
    return torch.amp.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext()


def make_scheduler(optimizer, warmup_steps, total_steps, min_lr_ratio):
    if not 0 < warmup_steps < total_steps or not 0 <= min_lr_ratio < 1:
        raise ValueError("Warmup must be positive and shorter than the schedule; min_lr_ratio must be in [0, 1).")

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        fraction = min((step - warmup_steps) / (total_steps - warmup_steps), 1.0)
        return min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * fraction)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def sample_text(model, config, device, bf16):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    prompt = torch.tensor([tokenizer.encode(config["sample_prompt"], disallowed_special=())], device=device)
    if not prompt.numel():
        raise ValueError("Sample prompt must encode to at least one token.")
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(config["seed"])
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(config["seed"])
        model.eval()
        try:
            with precision_context(device, bf16):
                tokens = model.generate(prompt, config["sample_max_new_tokens"],
                                        config["sample_temperature"], config["sample_top_k"], tokenizer.eot_token)
        finally:
            model.train()
    return tokenizer.decode(tokens[0].tolist())


class CursorSampler(Sampler):
    def __init__(self, dataset, seed, epoch, offset):
        self.sampler = StridedSampler(dataset, seed, epoch)
        self.offset = offset

    def __iter__(self):
        return itertools.islice(iter(self.sampler), self.offset, None)

    def __len__(self):
        return max(0, len(self.sampler) - self.offset)


def train_loader(dataset, config, epoch, start_micro_batch):
    sampler = CursorSampler(dataset, config["seed"], epoch, start_micro_batch * config["batch_size"])
    generator = torch.Generator().manual_seed(config["seed"] + epoch)
    return DataLoader(dataset, batch_size=config["batch_size"], sampler=sampler,
                      num_workers=0, generator=generator)


@torch.no_grad()
def evaluate(model, dataset, config, device, bf16):
    model.eval()
    generator = torch.Generator().manual_seed(config["seed"])
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0,
                        generator=generator)
    total, tokens = 0.0, 0
    for inputs, targets in itertools.islice(loader, config["eval_batches"]):
        inputs, targets = inputs.to(device), targets.to(device)
        with precision_context(device, bf16):
            loss = model(inputs, targets)[1]
        if not torch.isfinite(loss):
            raise ValueError("Non-finite validation loss.")
        total += loss.item() * targets.numel()
        tokens += targets.numel()
    if not tokens:
        raise ValueError("Validation dataset contains no complete sequences.")
    model.train()
    return total / tokens


def save_checkpoint(path, model, optimizer, model_settings, config, identity, progress, scheduler=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Checkpoint temporary file already exists: {temporary}")
    payload = {
        "arch_version": VERSION, "model_config": model_settings,
        "context_length": model_settings["context_length"],
        "weight_tying": model_settings["weight_tying"], "vocab_size": model_settings["vocab_size"],
        "embedding_dim": model_settings["emb_dim"], "num_heads": model_settings["num_heads"],
        "num_layers": model_settings["num_layers"], "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(), "progress": dict(progress),
        "epoch": progress["epoch"], "step": progress["optimizer_steps"],
        "best_val_loss": progress["best_val_loss"],
        "resume_config": {key: config.get(key) for key in RESUME_KEYS}, "dataset_identity": identity,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
    }
    torch.save(payload, temporary)
    os.replace(temporary, path)
    print(f"Saved v1.5 checkpoint: {path}", flush=True)


def load_checkpoint(path, model, optimizer, model_settings, config, identity, device, scheduler=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("arch_version") != VERSION:
        raise ValueError("Checkpoint is not a v1.5 checkpoint; legacy checkpoints cannot be loaded.")
    if (payload.get("context_length") != model_settings["context_length"]
            or payload.get("weight_tying") != model_settings["weight_tying"]):
        raise ValueError("Checkpoint context_length or weight_tying does not match the v1.5 model.")
    if payload.get("model_config") != model_settings:
        raise ValueError("Checkpoint model configuration does not match the requested v1.5 architecture.")
    if payload.get("resume_config") != {key: config.get(key) for key in RESUME_KEYS}:
        raise ValueError("Checkpoint training settings do not match the requested resume settings.")
    if payload.get("dataset_identity") != identity:
        raise ValueError("Checkpoint dataset identity does not match the current binary dataset.")
    weights = payload["model_state_dict"]
    if model_settings["weight_tying"] and not torch.equal(
        weights["token_embedding.weight"], weights["output_head.weight"]
    ):
        raise ValueError("Tied checkpoint contains conflicting embedding and output weights.")
    model.load_state_dict(weights, strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None:
        if payload.get("scheduler_state_dict") is None:
            raise ValueError("Checkpoint does not contain the required learning-rate scheduler state.")
        scheduler.load_state_dict(payload["scheduler_state_dict"])
        if scheduler.last_epoch != payload["progress"]["optimizer_steps"]:
            raise ValueError("Checkpoint scheduler progress does not match optimizer steps.")
    torch.set_rng_state(payload["torch_rng_state"])
    if device.type == "cuda":
        if payload["cuda_rng_state"] is None:
            raise ValueError("Checkpoint lacks CUDA RNG state required for CUDA resume.")
        torch.cuda.set_rng_state(payload["cuda_rng_state"])
    elif payload["cuda_rng_state"] is not None:
        raise ValueError("CUDA checkpoint cannot be resumed reproducibly on CPU.")
    return payload["progress"]


def run(model, optimizer, train_data, val_data, config, settings, identity, device, bf16,
        progress, checkpoint_path=None, benchmark_micro_batches=None, scheduler=None, best_path=None):
    accumulation = config["gradient_accumulation_steps"]
    epoch_batches = min(config["max_batches"], math.ceil(len(train_data) / config["batch_size"]))
    if not epoch_batches:
        raise ValueError("Training dataset contains no complete sequences.")
    epoch = progress["epoch"]
    micro = progress["micro_step_in_epoch"]
    if (not isinstance(epoch, int) or epoch < 0 or not isinstance(micro, int)
            or not 0 <= micro < epoch_batches or micro % accumulation != 0
            or progress["total_micro_steps"] != epoch * epoch_batches + micro
            or progress["optimizer_steps"] != epoch * math.ceil(epoch_batches / accumulation) + micro // accumulation):
        raise ValueError("Checkpoint progress is inconsistent with the dataset and training settings.")
    model.train()
    initial_val = evaluate(model, val_data, config, device, bf16)
    if best_path is None and (progress["best_val_loss"] is None or initial_val < progress["best_val_loss"]):
        progress["best_val_loss"] = initial_val
    print(f"Initial validation loss: {initial_val:.6f}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    initial_steps = progress["optimizer_steps"]
    run_micro = run_tokens = 0
    progress.setdefault("tokens_seen", 0)
    log_tokens = 0
    log_loss = 0.0
    initial_train_loss = None
    while progress["epoch"] < config["epochs"]:
        epoch = progress["epoch"]
        micro = progress["micro_step_in_epoch"]
        loader = train_loader(train_data, config, epoch, micro)
        optimizer.zero_grad(set_to_none=True)
        pending = pending_tokens = 0
        for inputs, targets in itertools.islice(loader, epoch_batches - micro):
            inputs, targets = inputs.to(device), targets.to(device)
            with precision_context(device, bf16):
                loss = model(inputs, targets)[1]
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss.")
            if initial_train_loss is None:
                initial_train_loss = loss.item()
                print(f"Initial train loss: {initial_train_loss:.6f}", flush=True)
            token_count = targets.numel()
            if checkpoint_path:
                log_loss += loss.item() * token_count
                log_tokens += token_count
            (loss * token_count).backward()
            pending += 1
            pending_tokens += token_count
            run_tokens += token_count
            progress["tokens_seen"] += token_count
            run_micro += 1
            progress["total_micro_steps"] += 1
            micro += 1
            progress["micro_step_in_epoch"] = micro
            benchmark_done = benchmark_micro_batches is not None and run_micro >= benchmark_micro_batches
            if pending == accumulation or micro == epoch_batches or benchmark_done:
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(pending_tokens)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                pending = pending_tokens = 0
                progress["optimizer_steps"] += 1
                if checkpoint_path and progress["optimizer_steps"] % config.get("logging_interval_steps", 50) == 0:
                    print(f"Optimizer step {progress['optimizer_steps']}; epoch {epoch + 1}; "
                          f"micro-batches {micro}/{epoch_batches}; train loss {log_loss / log_tokens:.6f}; "
                          f"lr {optimizer.param_groups[0]['lr']:.8g}; tokens {progress['tokens_seen']}",
                          flush=True)
                    log_tokens = 0
                    log_loss = 0.0
                if micro == epoch_batches:
                    progress["epoch"] += 1
                    progress["micro_step_in_epoch"] = 0
                if checkpoint_path and (progress["optimizer_steps"] % config["checkpoint_interval_steps"] == 0
                                        or micro == epoch_batches):
                    val_loss = evaluate(model, val_data, config, device, bf16)
                    improved = progress["best_val_loss"] is None or val_loss < progress["best_val_loss"]
                    if improved:
                        progress["best_val_loss"] = val_loss
                    print(f"Epoch {epoch + 1}; micro-batches {micro}/{epoch_batches}; "
                          f"optimizer steps {progress['optimizer_steps']}; validation loss {val_loss:.6f}", flush=True)
                    if best_path is not None and improved:
                        save_checkpoint(best_path, model, optimizer, settings, config, identity, progress, scheduler)
                    save_checkpoint(checkpoint_path, model, optimizer, settings, config, identity, progress, scheduler)
                    if best_path is not None:
                        print(f"Sample (temperature {config['sample_temperature']}, top-k {config['sample_top_k']}): "
                              f"{sample_text(model, config, device, bf16)}", flush=True)
            if benchmark_done:
                break
        if benchmark_micro_batches is not None and run_micro >= benchmark_micro_batches:
            break
    if benchmark_micro_batches is not None and run_micro < benchmark_micro_batches:
        raise ValueError("Configured epochs ended before the requested benchmark micro-batches completed.")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    steps = progress["optimizer_steps"] - initial_steps
    result = {
        "arch_version": VERSION,
        "weight_tying": settings["weight_tying"],
        "use_checkpointing": settings["use_checkpointing"],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "initial_train_loss": initial_train_loss, "initial_val_loss": initial_val,
        "micro_batches": run_micro, "optimizer_steps": steps, "tokens": run_tokens,
        "seconds": elapsed, "tokens_per_second": run_tokens / elapsed,
        "seconds_per_optimizer_step": elapsed / steps if steps else None,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "device": str(device), "bf16": bf16,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="Train or benchmark the independent v1.5 model.")
    parser.add_argument("--resume", type=Path, help="Resume a compatible v1.5 checkpoint.")
    parser.add_argument("--batch-size", type=int, help="Override the v1.5 micro-batch size.")
    parser.add_argument("--benchmark-context-length", type=int, help="Override context and stride for a benchmark.")
    parser.add_argument("--benchmark-embedding-dim", type=int, help="Override embedding dimension for a benchmark.")
    parser.add_argument("--benchmark-micro-batches", type=int,
                        help="Benchmark this many micro-batches without saving a checkpoint.")
    parser.add_argument("--report", type=Path, help="Write benchmark metrics to a new JSON file.")
    args = parser.parse_args()
    config = load_config()["pretraining_v1_5"].copy()
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if (args.benchmark_context_length is not None or args.benchmark_embedding_dim is not None) and args.benchmark_micro_batches is None:
        parser.error("Benchmark architecture overrides require --benchmark-micro-batches.")
    if args.benchmark_context_length is not None:
        config["context_length"] = config["stride"] = args.benchmark_context_length
    if args.benchmark_embedding_dim is not None:
        config["embedding_dim"] = args.benchmark_embedding_dim
    validate_config(config)
    if args.benchmark_micro_batches is not None and args.benchmark_micro_batches < 1:
        parser.error("--benchmark-micro-batches must be positive.")
    if args.benchmark_micro_batches is not None and args.resume:
        parser.error("Benchmarking starts from a fresh model and cannot use --resume.")
    if args.report and args.benchmark_micro_batches is None:
        parser.error("--report requires --benchmark-micro-batches.")
    if args.report and args.report.exists():
        raise FileExistsError(f"Benchmark report already exists: {args.report}")
    checkpoint_path = resolve_config_path(config["checkpoint_path"])
    best_path = resolve_config_path(config["best_checkpoint_path"])
    checkpoint_dir = (PROJECT_ROOT / "Models" / "v1_5").resolve()
    if not checkpoint_path.resolve().is_relative_to(checkpoint_dir) or not best_path.resolve().is_relative_to(checkpoint_dir):
        raise ValueError("v1.5 checkpoints must be stored under Models/v1_5.")
    if checkpoint_path.resolve() == best_path.resolve():
        raise ValueError("Latest and best checkpoint paths must be different.")
    if (args.benchmark_micro_batches is None and checkpoint_path.exists()
            and (not args.resume or checkpoint_path.resolve() != args.resume.resolve())):
        raise FileExistsError(f"Checkpoint exists: {checkpoint_path}. Resume that checkpoint instead of overwriting it.")
    if args.benchmark_micro_batches is None and not args.resume and best_path.exists():
        raise FileExistsError(f"Best checkpoint exists: {best_path}. Refusing to overwrite an existing run.")
    dataset_path = resolve_config_path(config["dataset_path"])
    meta, identity = load_dataset_info(dataset_path)
    train_data = MemmapDataset(dataset_path / "train.bin", config["context_length"], config["stride"])
    val_data = MemmapDataset(dataset_path / "val.bin", config["context_length"], config["stride"])
    if args.benchmark_micro_batches is None:
        if config["context_length"] != 1024 or config["stride"] != 1024 or not config["weight_tying"]:
            raise ValueError("Formal Phase 3 training requires 1024 context and stride with weight tying.")
        if config["max_batches"] < math.ceil(len(train_data) / config["batch_size"]):
            raise ValueError("max_batches must cover all training windows for a full epoch.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.benchmark_micro_batches is None and not bf16:
        raise RuntimeError("Formal Phase 3 training requires a CUDA device with BF16 support.")
    torch.manual_seed(config["seed"])
    settings = model_config(config, meta)
    model = GPTV15(**settings).to(device)
    optimizer, fused = make_optimizer(model, config, device)
    epoch_batches = min(config["max_batches"], math.ceil(len(train_data) / config["batch_size"]))
    total_steps = config["epochs"] * math.ceil(epoch_batches / config["gradient_accumulation_steps"])
    scheduler = (make_scheduler(optimizer, config["warmup_steps"], total_steps, config["min_lr_ratio"])
                 if args.benchmark_micro_batches is None else None)
    progress = {"epoch": 0, "micro_step_in_epoch": 0, "total_micro_steps": 0,
                "optimizer_steps": 0, "best_val_loss": None}
    if args.resume:
        progress = load_checkpoint(args.resume, model, optimizer, settings, config, identity, device, scheduler)
        if not best_path.is_file():
            raise FileNotFoundError(f"Best checkpoint is missing: {best_path}")
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        if (best.get("arch_version") != VERSION or best.get("model_config") != settings
                or best.get("dataset_identity") != identity
                or best.get("resume_config") != {key: config.get(key) for key in RESUME_KEYS}):
            raise ValueError("Best checkpoint does not match this training run.")
        best_loss = best.get("best_val_loss")
        if not isinstance(best_loss, (int, float)) or not math.isfinite(best_loss):
            raise ValueError("Best checkpoint has no valid validation loss.")
        if progress["best_val_loss"] is None or best_loss < progress["best_val_loss"]:
            progress["best_val_loss"] = best_loss
        elif best_loss > progress["best_val_loss"]:
            raise ValueError("Best checkpoint validation loss is inconsistent with latest checkpoint.")
        del best
    if progress["epoch"] >= config["epochs"]:
        raise ValueError("Checkpoint has already completed the configured training schedule.")
    print(f"Device: {device}; BF16: {bf16}; fused AdamW: {fused}; "
          f"parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    if scheduler is not None:
        print(f"Budget: {config['epochs']} epoch(s), {epoch_batches} micro-batches per epoch, "
              f"{total_steps} optimizer steps; warmup {config['warmup_steps']} steps.", flush=True)
    result = run(model, optimizer, train_data, val_data, config, settings, identity, device, bf16,
                 progress, checkpoint_path if args.benchmark_micro_batches is None else None,
                 args.benchmark_micro_batches, scheduler, best_path if scheduler is not None else None)
    result.update(batch_size=config["batch_size"], context_length=config["context_length"],
                  gradient_accumulation_steps=config["gradient_accumulation_steps"], fused_optimizer=fused,
                  gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  seed=config["seed"])
    print(json.dumps(result, indent=2), flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
            file.write("\n")


if __name__ == "__main__":
    main()
