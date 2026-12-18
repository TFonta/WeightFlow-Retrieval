"""The command table, config overrides and checkpoint paths (no data needed)."""

import importlib

import pytest

from weightflow.cli import COMMANDS
from weightflow.flow.models import checkpoint_path
from weightflow.io import apply_overrides, locate


@pytest.mark.parametrize(
    "group,name", [(g, n) for g, commands in COMMANDS.items() for n in commands]
)
def test_every_command_resolves(group, name):
    module, function, _ = COMMANDS[group][name]
    assert callable(getattr(importlib.import_module(module), function))


def test_overrides_set_nested_values_as_yaml():
    cfg = {"training": {"epochs": 6, "output": "a"}, "sweeps": {"checkpoints": []}}
    apply_overrides(cfg, ["training.epochs=3", "training.output=runs/x", "sweeps.checkpoints=[p]"])
    assert cfg == {
        "training": {"epochs": 3, "output": "runs/x"},
        "sweeps": {"checkpoints": ["p"]},
    }


@pytest.mark.parametrize("item", ["training", "missing.key=1", "=3"])
def test_overrides_reject_bad_items(item):
    with pytest.raises((ValueError, KeyError)):
        apply_overrides({"training": {}}, [item])


def test_checkpoint_directory_means_best(tmp_path):
    assert checkpoint_path(tmp_path) == tmp_path / "best.pt"
    assert checkpoint_path(tmp_path / "latest.pt") == tmp_path / "latest.pt"


def test_locate_falls_back_to_repository_root():
    assert locate("configs/retrieval/retrieval.yaml").is_file()
