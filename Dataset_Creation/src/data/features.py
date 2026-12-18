import io
import json
import zipfile
from importlib.metadata import version

import open_clip
import torch
from open_clip.openai import load_openai_model
from open_clip.transform import image_transform
from PIL import Image
from torch.nn.functional import normalize
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.utils.io import device_for, file_digest, load_tensor, path_of, save_tensor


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


def training_records(path, include_restval):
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


@torch.inference_mode()
def extract(config):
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
    if tag == "openai":
        model = load_openai_model(
            backbone,
            precision="fp32",
            device=device,
            cache_dir=str(path_of(clip["openai_cache_dir"])),
        )
        transform = image_transform(
            model.visual.image_size,
            is_train=False,
            mean=model.visual.image_mean,
            std=model.visual.image_std,
        )
    else:
        model, _, transform = open_clip.create_model_and_transforms(
            backbone, pretrained=tag, device=device
        )
    model.requires_grad_(False).eval()
    tokenize = open_clip.get_tokenizer(backbone)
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

    def encode(batches, method, count, label):
        result = None
        offset = 0
        for items in tqdm(batches, total=(count + batch - 1) // batch, desc=label, mininterval=10):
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

    images = encode(loader, model.encode_image, len(image_ids), "images")
    tokens = (tokenize(texts[start : start + batch]) for start in range(0, len(texts), batch))
    captions = encode(tokens, model.encode_text, len(texts), "captions")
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
