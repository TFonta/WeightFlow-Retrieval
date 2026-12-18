"""Config reading, paths, digests and atomic writers shared by every stage."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
import yaml

__all__ = [
    "read_config",
    "path_of",
    "device_for",
    "digest",
    "file_digest",
    "save_tensor",
    "load_tensor",
    "save_json",
    "write_csv",
    "resolve",
    "apply_overrides",
    "add_config_args",
    "config_from_args",
    "locate",
]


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


def _atomic(path, write):
    """Write through a unique temporary file in the target directory, then rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_tensor(data, path):
    _atomic(path, lambda tmp: torch.save(data, tmp))


def load_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def save_json(obj, path):
    _atomic(path, lambda tmp: tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n"))


def write_csv(rows, path):
    import pandas as pd

    _atomic(path, lambda tmp: pd.DataFrame(rows).to_csv(tmp, index=False))


# Repository checkout that holds configs and outputs (editable install). Relative paths in
# the semantic Stage A and Stage B/C configs are resolved against it until configs move.
REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve(path):
    """Resolve a repo-relative (or ``~``) path against the repository root."""
    return REPO_ROOT / Path(path).expanduser()


def apply_overrides(cfg, items):
    """Set ``section.key=value`` overrides (values parsed as YAML) on a loaded config."""
    for item in items or ():
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        *parents, leaf = key.split(".")
        node = cfg
        for name in parents:
            if not isinstance(node, dict) or name not in node:
                raise KeyError(f"Override {key!r}: no section {name!r} in the config")
            node = node[name]
        node[leaf] = yaml.safe_load(raw)
    return cfg


def add_config_args(parser, default=None):
    """Add ``--config`` and repeatable ``--set KEY=VALUE`` options to a parser."""
    parser.add_argument("--config", default=default, required=default is None)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value for this run, e.g. --set training.epochs=5",
    )


def locate(path):
    """A path as given if it exists, else relative to the repository root."""
    path = Path(path).expanduser()
    return path if path.exists() else REPO_ROOT / path


def config_from_args(args):
    return apply_overrides(read_config(locate(args.config)), getattr(args, "set", None))
