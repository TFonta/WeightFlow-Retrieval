from bisect import bisect_right
from pathlib import Path

import torch
from torch.utils.data import Dataset

from weightflow.io import load_tensor
from weightflow.teachers.build import Moments


class WeightDataset(Dataset):
    """Individual valid teachers from a consolidated dataset or a shard manifest."""

    def __init__(self, path, partition="train", residual=False, normalize=False):
        self.path = Path(path)
        self.header = load_tensor(path)
        self.residual = residual
        self.normalize = normalize
        if partition not in ("train", "validation", "all"):
            raise ValueError(f"Unknown partition {partition}")
        mask = self.header["teacher_valid_mask"].clone()
        if partition != "all":
            mask &= (self.header["validation_mask"] == (partition == "validation"))[:, None]
        self.indices = mask.nonzero().tolist()
        self.shard = None
        self.shard_index = None
        self.starts = [s["start"] for s in self.header.get("shards", [])]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        q, replica = self.indices[index]
        data = self.header
        if "weights" not in data:
            i = bisect_right(self.starts, q) - 1
            if self.shard_index != i:
                self.shard = load_tensor(self.path.parent / data["shards"][i]["path"])
                self.shard_index = i
            data = self.shard
            q -= self.starts[i]
        key = "weight_residuals" if self.residual else "weights"
        weights = data[key][q, replica]
        if self.normalize:
            stats = self.header["normalization"]
            weights = (weights - stats[key + "_mean"]) / stats["std"].clamp_min(1e-8)
        return data["query_embeddings"][q], weights


def normalization(shards):
    """Old interface: the reference is taken from the last shard (see weightflow.teachers.build)."""
    moments = Moments()
    for data in shards:
        moments.add(data)
    return moments.result(data["reference_weights"])
