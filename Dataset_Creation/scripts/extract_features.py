import argparse
from pathlib import Path
import sys

# TODO phase 2: drop once the old `src.*` imports are gone.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.features import extract
from src.utils.io import read_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cache frozen CLIP features on Karpathy training data"
    )
    parser.add_argument("--config", required=True)
    extract(read_config(parser.parse_args().config))
