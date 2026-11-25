import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


class MemmapDataset(Dataset):
    def __init__(self, path, context_length, stride=None):
        self.path = Path(path)
        self.context_length = context_length
        self.stride = context_length if stride is None else stride
        if context_length < 1 or self.stride < 1:
            raise ValueError("Context length and stride must be positive.")
        size = self.path.stat().st_size
        if size % 4:
            raise ValueError(f"Invalid uint32 file size: {self.path}")
        self.token_count = size // 4
        self.length = max(0, (self.token_count - context_length - 1) // self.stride + 1)
        self._data = None

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        if self._data is None:
            self._data = np.memmap(self.path, dtype="<u4", mode="r")
        start = index * self.stride
        tokens = np.array(self._data[start:start + self.context_length + 1], dtype=np.int64)
        return torch.from_numpy(tokens[:-1]), torch.from_numpy(tokens[1:])

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_data"] = None
        return state


class StridedSampler(Sampler):
    def __init__(self, dataset, seed=42, epoch=0):
        self.dataset = dataset
        self.seed = seed
        self.epoch = epoch

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        size = len(self.dataset)
        if size == 0:
            return
        generator = random.Random(f"{self.seed}:{self.epoch}")
        offset = generator.randrange(size)
        step = generator.randrange(1, size + 1)
        while math.gcd(step, size) != 1:
            step = step % size + 1
        for index in range(size):
            yield (offset + index * step) % size
