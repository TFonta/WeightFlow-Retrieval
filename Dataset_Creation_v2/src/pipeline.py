"""Compatibility shim: the orchestrator lives in ``weightflow.pipeline``."""

import sys

from weightflow.pipeline import main as pipeline_main


def main():
    pipeline_main(["semantic", *sys.argv[1:]])
