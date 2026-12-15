import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from Retrieval.evaluation.alpha_controls import controls
from Weights_Generation.common import read_config

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Compare locked ensemble with independently alpha-tuned controls"
    )
    p.add_argument("--config", default="Retrieval/configs/retrieval.yaml")
    controls(read_config(p.parse_args().config))
