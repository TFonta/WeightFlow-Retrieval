"""Compatibility shim: the implementation lives in ``weightflow.retrieval.scoring``."""

from weightflow.mlp import mlp_scores  # noqa: F401
from weightflow.retrieval.scoring import cosine, score_gallery  # noqa: F401
