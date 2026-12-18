"""Frozen held-out features and cross-stage provenance checks."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from weightflow.clip import Clip, CocoImages, clip_cache_dir
from weightflow.coco import split_records
from weightflow.flow.corpus import TeacherCorpus
from weightflow.io import (
    add_config_args,
    config_from_args,
    device_for,
    file_digest,
    load_tensor,
    resolve,
    save_tensor,
)

__all__ = [
    "Encoder",
    "cache_split",
    "normalized_text",
    "check_audit",
    "read_audit",
    "audit",
    "prepare",
    "main",
]


class Encoder(Clip):
    """CLIP encoder built from Stage A encoder metadata.

    ``cache_dir`` is the OpenAI weights cache; use ``clip_cache_dir(stage_metadata)`` to
    read the one Stage A used.
    """

    def __init__(self, encoder, device, cache_dir=None):
        super().__init__(encoder["backbone"], encoder["pretrained"], device, cache_dir)


def cache_split(cfg, split):
    if split not in ("val", "test"):
        raise ValueError("Expected Karpathy val or test")
    data = cfg["data"]
    path = resolve(data["features"]) / f"{split}.pt"
    stage_metadata = load_tensor(resolve(data["stage_a"]))["metadata"]
    meta = stage_metadata["encoder"]
    annotation = resolve(data["annotations"])
    if (
        file_digest(annotation) != meta["annotation_sha256"]
        or version("open_clip_torch") != meta["open_clip_version"]
    ):
        raise ValueError("Karpathy annotation file or OpenCLIP version differs from Stage A")
    signature = dict(
        split=split, encoder=meta, image_root=str(resolve(data["image_root"])), version=1
    )
    if path.exists():
        existing = load_tensor(path)
        if existing["provenance"] != signature:
            raise ValueError(f"Incompatible feature cache {path}")
        return existing
    paths, ids, captions, query_ids, positives = split_records(annotation, split)
    device = device_for(cfg["execution"]["device"])
    enc = Encoder(meta, device, clip_cache_dir(stage_metadata))
    b = data["extraction_batch"]
    loader = DataLoader(
        CocoImages(paths, resolve(data["image_root"]), enc.transform),
        batch_size=b,
        num_workers=data["workers"],
        pin_memory=device.type == "cuda",
    )
    z = torch.cat([enc.encode(batch).cpu() for batch in loader])
    q = torch.cat([enc.encode(captions[i : i + b], True).cpu() for i in range(0, len(captions), b)])
    for vectors in (q, z):
        torch.testing.assert_close(
            vectors.norm(dim=-1), torch.ones(len(vectors)), rtol=0, atol=1e-5
        )
    result = dict(
        provenance=signature,
        images=z,
        queries=q,
        paths=paths,
        captions=captions,
        image_ids=ids,
        query_ids=query_ids,
        positives=positives,
    )
    save_tensor(result, path)
    print(f"Cached {split}: {len(ids)} images, {len(q)} captions", flush=True)
    return result


def normalized_text(t):
    return " ".join(t.casefold().split())


def check_audit(report):
    if (
        report["val_test_image_overlap"]
        or report["val_test_id_overlap"]
        or any(
            report["splits"][s]["stage_a_image_overlap"]
            or report["splits"][s]["stage_a_caption_id_overlap"]
            for s in ("val", "test")
        )
    ):
        raise ValueError("Held-out ID leakage detected; consult audit.json")


def read_audit(cfg):
    report = json.loads((resolve(cfg["output"]) / "audit.json").read_text())
    check_audit(report)
    return report


def audit(cfg):
    stage = load_tensor(resolve(cfg["data"]["stage_a"]))
    checkpoints = [
        load_tensor(resolve(p))
        for p in dict.fromkeys([cfg["generator"]["checkpoint"], *cfg["sweeps"]["checkpoints"]])
    ]
    corpus = TeacherCorpus(checkpoints[0]["config"])
    for c in checkpoints:
        if (
            c["run_id"] != stage["metadata"]["run_id"]
            or c["split_id"] != corpus.split_id
            or c["dataset_statistics"] != corpus.summary()
            or c["parameter_spec"] != stage["parameter_spec"]
            or c["encoder"] != stage["metadata"]["encoder"]
        ):
            raise ValueError(
                "Checkpoint, preprocessing population or parameter specification differs from Stage A"
            )
    # Stage A features include every image eligible as an optimization negative.
    cache_a = load_tensor(resolve(checkpoints[0]["config"]["data"]["features_path"]))
    train_images = set(cache_a["image_ids"].tolist())
    train_captions = set(stage["query_ids"].tolist())
    active = corpus.mask.any(1) & ~corpus.validation
    training_text = {
        normalized_text(t) for t, keep in zip(stage["captions"], active.tolist()) if keep
    }
    held = {}
    report = dict(
        stage_a_gallery_images=len(train_images),
        stage_b_training_queries=int(active.sum()),
        stage_b_training_teachers=int(corpus.mask[~corpus.validation].sum()),
        run_id=corpus.run_id,
        split_id=corpus.split_id,
        splits={},
    )
    for split in ("val", "test"):
        d = cache_split(cfg, split)
        im, cap = set(d["image_ids"].tolist()), set(d["query_ids"].tolist())
        repeated = [
            int(i)
            for t, i in zip(d["captions"], d["query_ids"])
            if normalized_text(t) in training_text
        ]
        stats = dict(
            images=len(im),
            queries=len(cap),
            stage_a_image_overlap=len(im & train_images),
            stage_a_caption_id_overlap=len(cap & train_captions),
            repeated_training_text_query_ids=repeated,
        )
        report["splits"][split] = stats
        held[split] = (im, cap)
    report["val_test_image_overlap"] = len(held["val"][0] & held["test"][0])
    report["val_test_id_overlap"] = len(held["val"][1] & held["test"][1])
    out = resolve(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(report, indent=2))
    check_audit(report)
    return report


def prepare(cfg):
    """Cache val/test features and write the leakage audit; return the one-line summary."""
    report = audit(cfg)
    return {
        k: (v["images"], v["queries"], len(v["repeated_training_text_query_ids"]))
        for k, v in report["splits"].items()
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Cache held-out features and write the leakage audit")
    add_config_args(p, "configs/retrieval/retrieval.yaml")
    args = p.parse_args(argv)
    torch.set_num_threads(3)
    print(prepare(config_from_args(args)))
