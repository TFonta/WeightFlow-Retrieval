import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
import yaml


def read_config(path):
    with open(path) as stream:
        return yaml.safe_load(stream)


def path_of(name):
    return Path(name).expanduser().resolve()


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_tensor(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        torch.save(data, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
