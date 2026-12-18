"""Compatibility shim: the implementation lives in ``weightflow.flow.evaluate``."""

from weightflow.flow.evaluate import evaluate, main  # noqa: F401

if __name__ == "__main__":
    main()
