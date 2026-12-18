"""Compatibility shim: the implementation lives in ``weightflow.flow.train``."""

from weightflow.flow.train import main, train  # noqa: F401

if __name__ == "__main__":
    main()
