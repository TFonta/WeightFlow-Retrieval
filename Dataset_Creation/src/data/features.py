from importlib.metadata import version

import torch
from torch.utils.data import DataLoader

from weightflow.clip import CocoImages, encode_batches, load_clip  # noqa: F401
from weightflow.coco import training_records  # noqa: F401
from weightflow.io import device_for, file_digest, load_tensor, path_of, save_tensor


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
