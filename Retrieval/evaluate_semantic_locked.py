"""Validate the residual strength of the semantic scorers, then compare seven methods.

Kept as a wrapper of ``weightflow.retrieval.evaluate.compare`` (also reachable with
``evaluate.py --config configs/retrieval/semantic_full.yaml --compare-with
configs/retrieval/retrieval.yaml``).
"""

from weightflow.io import read_config, resolve
from weightflow.retrieval.evaluate import compare

if __name__ == "__main__":
    compare(
        read_config(resolve("configs/retrieval/semantic_full.yaml")),
        read_config(resolve("configs/retrieval/retrieval.yaml")),
    )
