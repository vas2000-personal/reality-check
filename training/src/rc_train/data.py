"""Torch datasets over a manifest, with source/label-balanced sampling."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .manifest import Record
from .model import LABELS
from .transforms import TrainAugment, squash, to_chw


class ImageSet(Dataset):
    def __init__(
        self,
        root: Path,
        records: list[Record],
        size: int,
        augment: TrainAugment | None = None,
        seed: int = 0,
    ) -> None:
        self.root = root
        self.records = records
        self.size = size
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        r = self.records[i]
        with Image.open(self.root / r.path) as im:
            img = im.convert("RGB")
        if self.augment is not None:
            rng = random.Random(hash((self.seed, self.epoch, i, torch.initial_seed())))
            img = self.augment(img, rng)
        else:
            img = squash(img, self.size)
        return torch.from_numpy(to_chw(img)), LABELS.index(r.label)


def balanced_weights(records: list[Record], source_weights: dict[str, float]) -> np.ndarray:
    """Each label gets half the mass; inside a label each source gets mass
    proportional to its weight; inside a source each generator gets mass
    proportional to sqrt(count) (small generators are up-sampled, not to parity)."""
    buckets = Counter((r.label, r.source, r.generator) for r in records)
    mass: dict[tuple[str, str, str], float] = {}
    for label in ("ai", "real"):
        sources = {k[1] for k in buckets if k[0] == label}
        wsum = sum(source_weights.get(s, 1.0) for s in sources)
        for s in sources:
            keys = [k for k in buckets if k[0] == label and k[1] == s]
            ssum = sum(buckets[k] ** 0.5 for k in keys)
            for k in keys:
                mass[k] = 0.5 * source_weights.get(s, 1.0) / wsum * buckets[k] ** 0.5 / ssum
    return np.array(
        [
            mass[(r.label, r.source, r.generator)] / buckets[(r.label, r.source, r.generator)]
            for r in records
        ],
        dtype=np.float64,
    )


def epoch_indices(
    records: list[Record], samples_per_epoch: int, source_weights: dict[str, float], seed: int
) -> list[int]:
    """Weighted sample (with replacement) of record indices; deterministic per seed."""
    w = torch.from_numpy(balanced_weights(records, source_weights))
    g = torch.Generator().manual_seed(seed)
    return torch.multinomial(w, samples_per_epoch, replacement=True, generator=g).tolist()
