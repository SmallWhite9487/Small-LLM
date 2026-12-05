import argparse
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "1-Training"))
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "2-SFT"))
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "3-RLHF"))
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress"))
sys.path.insert(0, str(PROJECT_ROOT))

from configuration import load_config, resolve_config_path
from common import encode_prompt, load_preferences, model_and_tokenizer
from reward_model import PreferenceRewardModel


def action_statistics(model, sequence, prompt_length, value_head=None):
    input_ids = torch.tensor(sequence[:-1], dtype=torch.long, device=next(model.parameters()).device)
    hidden = model.forward_hidden(input_ids.unsqueeze(0))[0]
    action_hidden = hidden[prompt_length - 1:]
    action_ids = torch.tensor(
        sequence[prompt_length:], dtype=torch.long, device=input_ids.device
    )
    logits = model.output_head(action_hidden)
    log_probabilities = F.log_softmax(logits, dim=-1)
    selected_log_probabilities = log_probabilities.gather(
        -1, action_ids.unsqueeze(-1)
    ).squeeze(-1)
    entropy = -(log_probabilities.exp() * log_probabilities).sum(dim=-1)
    values = value_head(action_hidden).squeeze(-1) if value_head is not None else None
    return selected_log_probabilities, values, entropy


@torch.no_grad()
def sample_response(model, value_head, prompt_ids, max_new_tokens, eos_token_id):
    device = next(model.parameters()).device
    sequence = list(prompt_ids)
    old_log_probabilities = []
    old_values = []

    for _ in range(max_new_tokens):
        context = torch.tensor(
            sequence[-model.context_length:], dtype=torch.long, device=device
        ).unsqueeze(0)
        hidden = model.forward_hidden(context)
        logits = model.output_head(hidden[:, -1, :])
        distribution = torch.distributions.Categorical(logits=logits)
        next_token = distribution.sample()
        old_log_probabilities.append(distribution.log_prob(next_token).item())
        old_values.append(value_head(hidden[:, -1, :]).item())
        token_id = next_token.item()
        sequence.append(token_id)
        if token_id == eos_token_id:
            break
    return sequence, old_log_probabilities, old_values


def calculate_gae(rewards, values, gamma, gae_lambda):
    advantages = [0.0] * len(rewards)
    next_value = 0.0
    next_advantage = 0.0
    for index in reversed(range(len(rewards))):
        delta = rewards[index] + gamma * next_value - values[index]
        next_advantage = delta + gamma * gae_lambda * next_advantage
        advantages[index] = next_advantage
        next_value = values[index]
    returns = [advantage + value for advantage, value in zip(advantages, values)]
    return advantages, returns


def main():
    config = load_config()
    version_parser = argparse.ArgumentParser(add_help=False)
    version_parser.add_argument("--version", choices=("v1", "v1_5"), default="v1")
    version, _ = version_parser.parse_known_args()
    training_config = config["rlhf_v1_5" if version.version == "v1_5" else "rlhf"]
    ppo_config = training_config["ppo"]
    parser = argparse.ArgumentParser(description="Optimize an SFT model with PPO and a learned reward model.")
    parser.add_argument("--version", choices=("v1", "v1_5"), default="v1")
    parser.add_argument(
        "--checkpoint", type=Path, default=resolve_config_path(ppo_config["checkpoint_path"])
    )
    parser.add_argument(
        "--reward-model",
        type=Path,
        default=resolve_config_path(ppo_config["reward_model_path"]),
    )
    parser.add_argument(
        "--data", type=Path, default=resolve_config_path(training_config["preference_data_path"])
    )
    parser.add_argument(
        "--output", type=Path, default=resolve_config_path(ppo_config["output_path"])
    )
    parser.add_argument("--epochs", type=int, default=ppo_config["epochs"])
    parser.add_argument(
        "--rollouts-per-epoch", type=int, default=ppo_config["rollouts_per_epoch"]
    )
    parser.add_argument("--ppo-epochs", type=int, default=ppo_config["ppo_epochs"])
    parser.add_argument("--max-new-tokens", type=int, default=ppo_config["max_new_tokens"])
    parser.add_argument("--learning-rate", type=float, default=ppo_config["learning_rate"])
    parser.add_argument("--kl-coefficient", type=float, default=ppo_config["kl_coefficient"])
    parser.add_argument("--clip-range", type=float, default=ppo_config["clip_range"])
    parser.add_argument("--gamma", type=float, default=ppo_config["gamma"])
    parser.add_argument("--gae-lambda", type=float, default=ppo_config["gae_lambda"])
    parser.add_argument(
        "--validate-only", action="store_true",
        help="Check PPO settings against the base checkpoint without starting training.",
    )
    parser.add_argument(
        "--experimental-allow-unvalidated-reward", action="store_true",
        help="Bypass the v1.5 preference-data and held-out accuracy safeguards for isolated experiments.",
    )
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"SFT checkpoint not found: {args.checkpoint}")
    if args.epochs < 1 or args.rollouts_per_epoch < 1 or args.ppo_epochs < 1:
        parser.error("--epochs, --rollouts-per-epoch, and --ppo-epochs must be positive")
    if args.max_new_tokens < 1 or args.learning_rate <= 0:
        parser.error("--max-new-tokens and --learning-rate must be positive")
    if args.version == "v1_5" and not args.validate_only and args.output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing RLHF model: {args.output}")
    if args.kl_coefficient < 0 or not 0 < args.clip_range < 1:
        parser.error("--kl-coefficient must be non-negative; --clip-range must be in (0, 1)")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_config = checkpoint["model_config"]
    arch_version = checkpoint.get("arch_version")
    if (args.version == "v1_5") != (arch_version in ("v1.5", "v1.5-sft", "v1.5-rlhf")):
        parser.error("Selected version does not match the checkpoint architecture.")
    context_length = model_config["context_length"]
    if context_length < 3:
        parser.error(f"The checkpoint context length ({context_length}) must be at least 3 for PPO.")
    if args.max_new_tokens > context_length - 2:
        parser.error(
            f"--max-new-tokens ({args.max_new_tokens}) must be at most {context_length - 2} "
            f"for the checkpoint context length ({context_length}); room is needed for the prompt. "
            "Choose a much smaller value to preserve more of the prompt."
        )
    if args.validate_only:
        print(f"PPO settings valid: context length {context_length}, max new tokens {args.max_new_tokens}.")
        return

    if not args.reward_model.is_file():
        raise FileNotFoundError(
            f"Reward model not found: {args.reward_model}. Train it first with train_reward_model.py."
        )
    reward_checkpoint = torch.load(args.reward_model, map_location="cpu", weights_only=False)
    if reward_checkpoint["model_config"] != model_config or reward_checkpoint.get("arch_version") != arch_version:
        raise ValueError("Reward model and policy must have matching model configurations")
    if args.version == "v1_5" and not args.experimental_allow_unvalidated_reward:
        metadata = reward_checkpoint.get("training_metadata", {})
        if (metadata.get("examples", 0) < 100 or metadata.get("validation_examples", 0) < 30
                or not isinstance(metadata.get("validation_accuracy"), (int, float))
                or metadata["validation_accuracy"] < 0.6):
            raise ValueError(
                "v1.5 PPO requires at least 100 training pairs, 30 held-out pairs and "
                "60% held-out accuracy. Collect more reviewed preferences or use "
                "--experimental-allow-unvalidated-reward for an isolated experiment."
            )
    preferences = load_preferences(args.data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    auxiliary_device = torch.device("cpu")
    policy, tokenizer = model_and_tokenizer(model_config, arch_version)
    policy = policy.to(device)
    policy.load_state_dict(checkpoint["model_state_dict"])
    reference, _ = model_and_tokenizer(model_config, arch_version)
    reference = reference.to(auxiliary_device)
    reference.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    policy.eval()
    reference.eval()

    reward_model = PreferenceRewardModel(
        model_config, train_backbone=reward_checkpoint.get("train_backbone", False), arch_version=arch_version
    ).to(auxiliary_device)
    reward_model.load_state_dict(reward_checkpoint["model_state_dict"])
    reward_model.eval()
    del reward_checkpoint

    value_head = nn.Linear(model_config["emb_dim"], 1).to(device)
    optimizer = torch.optim.AdamW(
        list(policy.parameters()) + list(value_head.parameters()),
        lr=args.learning_rate,
        weight_decay=ppo_config["weight_decay"],
        betas=tuple(ppo_config["betas"]),
        eps=ppo_config["epsilon"],
    )
    max_new_tokens = args.max_new_tokens
    prompt_capacity = model_config["context_length"] - max_new_tokens
    prompt_ids = [
        encode_prompt(tokenizer, record["prompt"], prompt_capacity, record.get("input", ""))
        for record in preferences
    ]
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    mean_rewards = []

    for epoch in range(args.epochs):
        experiences = []
        epoch_rewards = []
        for _ in range(args.rollouts_per_epoch):
            prompt_index = random.randrange(len(prompt_ids))
            prompt = prompt_ids[prompt_index]
            sequence, old_log_probs, old_values = sample_response(
                policy,
                value_head,
                prompt,
                max_new_tokens,
                tokenizer.enc.eot_token,
            )
            prompt_length = len(prompt)
            with torch.no_grad():
                reference_log_probs, _, _ = action_statistics(
                    reference, sequence, prompt_length
                )
            reward_sequence = sequence[:-1] if sequence[-1] == tokenizer.enc.eot_token else sequence
            reward_input = torch.tensor(
                reward_sequence, dtype=torch.long, device=auxiliary_device
            ).unsqueeze(0)
            reward = reward_model.score(reward_input).item()
            old_log_probs_tensor = torch.tensor(old_log_probs, dtype=torch.float32)
            reference_log_probs = reference_log_probs.cpu()
            shaped_rewards = (
                -args.kl_coefficient * (old_log_probs_tensor - reference_log_probs)
            ).tolist()
            shaped_rewards[-1] += reward
            advantages, returns = calculate_gae(
                shaped_rewards,
                old_values,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
            )
            experiences.append(
                {
                    "sequence": sequence,
                    "prompt_length": prompt_length,
                    "old_log_probs": old_log_probs,
                    "old_values": old_values,
                    "advantages": advantages,
                    "returns": returns,
                }
            )
            epoch_rewards.append(reward)

        all_advantages = torch.tensor(
            [value for experience in experiences for value in experience["advantages"]],
            dtype=torch.float32,
        )
        advantage_std = all_advantages.std(unbiased=False)
        if advantage_std > 1e-8:
            advantage_mean = all_advantages.mean()
        else:
            advantage_mean = torch.tensor(0.0)
            advantage_std = torch.tensor(1.0)

        for _ in range(args.ppo_epochs):
            random.shuffle(experiences)
            for experience in experiences:
                new_log_probs, values, entropy = action_statistics(
                    policy,
                    experience["sequence"],
                    experience["prompt_length"],
                    value_head,
                )
                old_log_probs = torch.tensor(
                    experience["old_log_probs"], dtype=torch.float32, device=device
                )
                old_values = torch.tensor(
                    experience["old_values"], dtype=torch.float32, device=device
                )
                advantages = (
                    torch.tensor(experience["advantages"], dtype=torch.float32, device=device)
                    - advantage_mean.to(device)
                ) / advantage_std.to(device)
                returns = torch.tensor(
                    experience["returns"], dtype=torch.float32, device=device
                )
                ratios = torch.exp(new_log_probs - old_log_probs)
                policy_loss = -torch.minimum(
                    ratios * advantages,
                    torch.clamp(
                        ratios, 1.0 - args.clip_range, 1.0 + args.clip_range
                    ) * advantages,
                ).mean()
                clipped_values = old_values + torch.clamp(
                    values - old_values, -args.clip_range, args.clip_range
                )
                value_loss = 0.5 * torch.maximum(
                    (values - returns).square(),
                    (clipped_values - returns).square(),
                ).mean()
                loss = (
                    policy_loss
                    + ppo_config["value_coefficient"] * value_loss
                    - ppo_config["entropy_coefficient"] * entropy.mean()
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(policy.parameters()) + list(value_head.parameters()), max_norm=1.0
                )
                optimizer.step()

        mean_reward = sum(epoch_rewards) / len(epoch_rewards)
        mean_rewards.append(mean_reward)
        print(f"Epoch {epoch + 1}/{args.epochs}, mean reward: {mean_reward:.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "model_config": model_config,
            "arch_version": "v1.5-rlhf" if arch_version is not None else None,
            "training_metadata": {
                "algorithm": "PPO with learned preference reward model",
                "started_at": started_at.isoformat(),
                "duration_seconds": time.perf_counter() - started,
                "epochs": args.epochs,
                "rollouts_per_epoch": args.rollouts_per_epoch,
                "ppo_epochs": args.ppo_epochs,
                "max_new_tokens": max_new_tokens,
                "kl_coefficient": args.kl_coefficient,
                "clip_range": args.clip_range,
                "gamma": args.gamma,
                "gae_lambda": args.gae_lambda,
                "value_coefficient": ppo_config["value_coefficient"],
                "entropy_coefficient": ppo_config["entropy_coefficient"],
                "learning_rate": args.learning_rate,
                "weight_decay": ppo_config["weight_decay"],
                "mean_reward": sum(mean_rewards) / len(mean_rewards),
                "base_checkpoint": str(args.checkpoint),
                "reward_model": str(args.reward_model),
            },
        },
        args.output,
    )
    print(f"Saved RLHF checkpoint to: {args.output}")


if __name__ == "__main__":
    main()
