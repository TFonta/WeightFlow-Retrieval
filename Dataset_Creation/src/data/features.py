"""Compatibility shim: the implementation lives in ``weightflow.clip``/``weightflow.coco``."""

from weightflow.clip import CocoImages, extract_features as extract  # noqa: F401
from weightflow.coco import training_records  # noqa: F401
