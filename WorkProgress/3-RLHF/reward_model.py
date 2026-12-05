import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "1-Training"))

from main import GPTModel
from model_v1_5 import GPTV15


class PreferenceRewardModel(nn.Module):
    def __init__(self, model_config, train_backbone=False, arch_version=None):
        super().__init__()
        if arch_version is None:
            self.backbone = GPTModel(**model_config)
        elif arch_version in ("v1.5", "v1.5-sft", "v1.5-rlhf"):
            self.backbone = GPTV15(**model_config)
        else:
            raise ValueError(f"Unsupported checkpoint architecture: {arch_version!r}")
        self.reward_head = nn.Linear(model_config["emb_dim"], 1)
        self.train_backbone = train_backbone
        if not train_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if not self.train_backbone:
            self.backbone.eval()
        return self

    def forward(self, input_ids, lengths):
        if self.train_backbone:
            hidden = self.backbone.forward_hidden(input_ids)
        else:
            with torch.no_grad():
                hidden = self.backbone.forward_hidden(input_ids)
        rows = torch.arange(input_ids.size(0), device=input_ids.device)
        last_hidden = hidden[rows, lengths - 1]
        return self.reward_head(last_hidden).squeeze(-1)

    @torch.no_grad()
    def score(self, input_ids):
        lengths = torch.full(
            (input_ids.size(0),), input_ids.size(1), dtype=torch.long, device=input_ids.device
        )
        return self(input_ids, lengths)
