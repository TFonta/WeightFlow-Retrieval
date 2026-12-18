"""Compatibility shim: the implementation lives in ``weightflow.flow.generate``."""

from weightflow.flow.generate import encode_text, generate, main  # noqa: F401

if __name__ == "__main__":
    main()
