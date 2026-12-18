"""Validate the residual strength of the semantic scorers, then compare seven methods.

Kept as a wrapper of ``weightflow.retrieval.evaluate.compare`` (also reachable with
``evaluate.py --config Retrieval/configs/semantic_full.yaml --compare-with
Retrieval/configs/retrieval.yaml``).
"""

from weightflow.io import read_config, resolve
from weightflow.retrieval.evaluate import compare

if __name__ == "__main__":
    compare(
        read_config(resolve("Retrieval/configs/semantic_full.yaml")),
        read_config(resolve("Retrieval/configs/retrieval.yaml")),
    )
