import argparse
from pathlib import Path
import sys

# TODO phase 2: drop once the old `src.*` imports are gone.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.analysis import analyze

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze oracle diagnostics and within-query teacher diversity"
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    analyze(args.dataset, args.output)
