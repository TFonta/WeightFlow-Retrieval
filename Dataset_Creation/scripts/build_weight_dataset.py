import argparse
from pathlib import Path
import sys

# TODO phase 2: drop once the old `src.*` imports are gone.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.build import build
from src.utils.io import read_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or resume the Stage A weight dataset")
    parser.add_argument("--config", required=True)
    build(read_config(parser.parse_args().config))
