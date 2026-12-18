"""One CLIP loader, the COCO image dataset and batched feature encoding."""

import io
import zipfile
from importlib.metadata import version
from pathlib import Path

import open_clip
import torch
from open_clip.openai import load_openai_model
from open_clip.transform import image_transform
from PIL import Image
from torch.nn.functional import normalize
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from weightflow.coco import training_records
from weightflow.io import device_for, file_digest, load_tensor, path_of, save_tensor

__all__ = [
    "CocoImages",
    "Clip",
    "load_clip",
    "encode_batches",
    "extract_features",
    "clip_cache_dir",
    "DEFAULT_OPENAI_CACHE",
]

DEFAULT_OPENAI_CACHE = "~/.cache/clip"


class CocoImages(Dataset):
    """Read extracted COCO images or the original 2014 archives, per worker."""

    def __init__(self, rows, root, transform):
        self.rows = rows
        self.root = root
        self.transform = transform
        self.archives = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        folder, name = self.rows[index]
        path = self.root / folder / name
        if path.is_file():
            source = path
        else:
            if folder not in self.archives:
                self.archives[folder] = zipfile.ZipFile(self.root / f"{folder}.zip")
            source = io.BytesIO(self.archives[folder].read(f"{folder}/{name}"))
        with Image.open(source) as image:
            return self.transform(image.convert("RGB"))


def clip_cache_dir(stage_metadata):
    """OpenAI weights cache used by Stage A, from its stored config (None if unknown)."""
    return stage_metadata.get("config", {}).get("clip", {}).get("openai_cache_dir")


def load_clip(backbone, pretrained, device, cache_dir=None):
    """Return a frozen eval CLIP model, its image transform and its text tokenizer.

    ``cache_dir`` is only used for OpenAI weights (default ``~/.cache/clip``).
    """
    if not pretrained:
        raise ValueError("A pretrained CLIP checkpoint is required")
    if pretrained == "openai":
        cache = Path(cache_dir or DEFAULT_OPENAI_CACHE).expanduser().resolve()
        model = load_openai_model(
            backbone, precision="fp32", device=device, cache_dir=str(cache)
        )
        visual = model.visual
        transform = image_transform(
            visual.image_size, is_train=False, mean=visual.image_mean, std=visual.image_std
        )
    else:
        model, _, transform = open_clip.create_model_and_transforms(
            backbone, pretrained=pretrained, device=device
        )
    model.requires_grad_(False).eval()
    return model, transform, open_clip.get_tokenizer(backbone)


class Clip:
    """A loaded CLIP model with normalized, autocast-aware encoders."""

    def __init__(self, backbone, pretrained, device, cache_dir=None):
        self.device = device
        self.model, self.transform, self.tokenize = load_clip(
            backbone, pretrained, device, cache_dir
        )

    @torch.inference_mode()
    def encode(self, inputs, text=False):
        if text:
            inputs = self.tokenize(inputs)
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            method = self.model.encode_text if text else self.model.encode_image
            result = method(inputs.to(self.device, non_blocking=True))
        return normalize(result.float())

    def encode_texts(self, texts, batch_size=256):
        return torch.cat(
            [self.encode(texts[i : i + batch_size], True).cpu() for i in range(0, len(texts), batch_size)]
        )


def encode_batches(batches, method, count, batch_size, device, label):
    """Run ``method`` over ``batches`` and return checked unit-norm [count, D] features."""
    result = None
    offset = 0
    for items in tqdm(batches, total=(count + batch_size - 1) // batch_size, desc=label, mininterval=10):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            encoded = method(items.to(device, non_blocking=True))
        vectors = normalize(encoded.float()).cpu()
        if result is None:
            result = torch.empty(count, vectors.shape[-1])
        result[offset : offset + len(items)] = vectors
        offset += len(items)
    norms = result.norm(dim=1)
    if offset != count or not torch.allclose(norms, torch.ones_like(norms), atol=1e-5):
        raise ValueError(f"Incomplete or invalid {label} embeddings")
    return result


@torch.inference_mode()
def extract_features(config):
    """Cache frozen CLIP features of Karpathy train (+ restval) images and captions."""
    ds, clip = config["dataset"], config["clip"]
    if ds["name"] != "coco":
        raise ValueError("Expected COCO Karpathy annotations")
    path = path_of(config["storage"]["features"])
    root, annotation = path_of(ds["image_root"]), path_of(ds["annotations"])
    backbone, tag = clip["backbone"], clip["pretrained"]
    if not tag:
        raise ValueError("A pretrained CLIP checkpoint is required")
    metadata = dict(
        format_version=1,
        backbone=backbone,
        pretrained=tag,
        image_root=str(root),
        annotation_sha256=file_digest(annotation),
        include_restval=ds["include_restval"],
        open_clip_version=version("open_clip_torch"),
    )
    if path.exists():
        if load_tensor(path)["metadata"] != metadata:
            raise ValueError("Existing feature cache differs. Choose a new storage.features path.")
        print(f"Using {path}")
        return
    device = device_for(config["training"]["device"])
    torch.set_num_threads(4)
    model, transform, tokenize = load_clip(
        backbone, tag, device, str(path_of(clip["openai_cache_dir"]))
    )
    paths, image_ids, texts, caption_ids, mapping = training_records(
        annotation, ds["include_restval"]
    )
    batch = clip["batch_size"]
    loader = DataLoader(
        CocoImages(paths, root, transform),
        batch_size=batch,
        num_workers=clip["num_workers"],
        pin_memory=device.type == "cuda",
    )

    images = encode_batches(
        loader, model.encode_image, len(image_ids), batch, device, "images"
    )
    tokens = (tokenize(texts[start : start + batch]) for start in range(0, len(texts), batch))
    captions = encode_batches(
        tokens, model.encode_text, len(texts), batch, device, "captions"
    )
    save_tensor(
        dict(
            image_embeddings=images,
            query_embeddings=captions,
            image_ids=image_ids,
            caption_ids=caption_ids,
            caption_to_image=mapping,
            captions=texts,
            metadata=metadata,
        ),
        path,
    )
    print(f"Saved {len(images)} images and {len(texts)} captions to {path}")
