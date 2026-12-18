"""Compatibility shim: the implementation lives in ``weightflow.retrieval.metrics``."""

from weightflow.retrieval.metrics import (  # noqa: F401
    bootstrap_intervals,
    paired_intervals,
    per_query_values,
    recall_hits,
)
