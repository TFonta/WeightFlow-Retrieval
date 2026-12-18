"""Compatibility shim: ``WeightDataset`` is gone (use ``weightflow.flow.corpus.TeacherCorpus``);
the moment merge lives in ``weightflow.teachers.build``."""

from weightflow.teachers.build import Moments


def normalization(shards):
    """Old interface: the reference is taken from the last shard."""
    moments = Moments()
    for data in shards:
        moments.add(data)
    return moments.result(data["reference_weights"])
