"""Karpathy COCO annotation records."""

import json

import torch

__all__ = ["training_records", "split_records"]


def training_records(path, include_restval):
    """Train (optionally train + restval) images and captions for Stage A."""
    allowed = {"train", "restval"} if include_restval else {"train"}
    with open(path) as stream:
        records = json.load(stream)["images"]
    paths, images, captions, ids, mapping = [], [], [], [], []
    for row in records:
        if row["split"] in allowed:
            index = len(images)
            paths.append((row["filepath"], row["filename"]))
            images.append(row["cocoid"])
            for caption in row["sentences"]:
                ids.append(caption["sentid"])
                captions.append(caption["raw"])
                mapping.append(index)
    if not ids or len(set(images)) != len(images) or len(set(ids)) != len(ids):
        raise ValueError("Expected nonempty training records with unique COCO and caption IDs")
    return paths, torch.tensor(images), captions, torch.tensor(ids), torch.tensor(mapping)


def split_records(path, split):
    """Held-out Karpathy ``val`` or ``test`` images and captions.

    Return (paths, image_ids, captions, query_ids, positives), where ``positives`` maps
    each caption to its image row.
    """
    if split not in ("val", "test"):
        raise ValueError("Expected Karpathy val or test")
    with open(path) as stream:
        rows = [r for r in json.load(stream)["images"] if r["split"] == split]
    paths = [(r["filepath"], r["filename"]) for r in rows]
    ids = torch.tensor([r["cocoid"] for r in rows])
    captions, query_ids, positives = [], [], []
    for i, r in enumerate(rows):
        for s in r["sentences"]:
            captions.append(s["raw"])
            query_ids.append(s["sentid"])
            positives.append(i)
    query_ids = torch.tensor(query_ids)
    if not len(ids) or len(ids.unique()) != len(ids) or len(query_ids.unique()) != len(query_ids):
        raise ValueError("Missing or repeated Karpathy IDs")
    return paths, ids, captions, query_ids, torch.tensor(positives)
