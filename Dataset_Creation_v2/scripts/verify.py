"""Command-line entry point for semantic Stage A."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Dataset_Creation_v2.src.evaluation.verification import main  # noqa: E402

if __name__ == "__main__":
    main()
