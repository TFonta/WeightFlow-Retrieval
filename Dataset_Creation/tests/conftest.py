from pathlib import Path
import sys

import pytest
import torch

# TODO phase 3: port these tests to weightflow (they still cover the old WeightDataset).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.io import load_tensor, path_of, read_config


def pytest_addoption(parser):
    parser.addoption("--config", default="configs/stage_a.yaml")


@pytest.fixture(scope="session")
def config(pytestconfig):
    torch.set_num_threads(2)
    return read_config(pytestconfig.getoption("--config"))


@pytest.fixture(scope="session")
def features(config):
    return load_tensor(path_of(config["storage"]["features"]))


@pytest.fixture(scope="session")
def directory(config):
    return path_of(config["storage"]["directory"])


@pytest.fixture(scope="session")
def manifest(directory):
    return load_tensor(directory / "manifest.pt")
