"""Compatibility shim: the implementation lives in ``weightflow.teachers.build``."""

from weightflow.teachers.build import (  # noqa: F401
    assemble,
    build_single as build,
    partition,
    query_positives,
    single_shard as make_shard,
    validate,
)
