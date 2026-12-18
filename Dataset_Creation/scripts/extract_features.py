import argparse

from weightflow.clip import extract_features
from weightflow.io import read_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cache frozen CLIP features on Karpathy training data"
    )
    parser.add_argument("--config", required=True)
    extract_features(read_config(parser.parse_args().config))
