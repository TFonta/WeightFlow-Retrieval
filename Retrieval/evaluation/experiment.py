"""Compatibility shim: the implementation lives in ``weightflow.retrieval.experiment``."""

from weightflow.io import save_json, write_csv as write_frame  # noqa: F401
from weightflow.retrieval.experiment import (  # noqa: F401
    benchmark,
    condition,
    defaults,
    run_group,
    settings,
    shuffle_queries,
    sync,
    weights_for,
)
