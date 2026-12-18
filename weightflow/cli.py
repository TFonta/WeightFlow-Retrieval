"""The ``weightflow`` command: one entry point for every stage.

    weightflow teachers  extract | build | analyze | build-semantic | mine | verify | ...
    weightflow flow      train | evaluate | generate
    weightflow retrieval prepare | select | evaluate | controls | plots | retrieve | validate
    weightflow pipeline  original | semantic

Each command is the ``main(argv)`` of one module; heavy imports happen only for the command
that runs, so ``--help`` is instant.
"""

import importlib
import sys

COMMANDS = {
    "teachers": {
        "extract": ("weightflow.teachers.cli", "extract", "Cache CLIP features (original Stage A)"),
        "build": ("weightflow.teachers.cli", "build", "Build or resume the original teacher dataset"),
        "analyze": ("weightflow.teachers.cli", "analyze", "Diagnostics of an original dataset"),
        "build-semantic": (
            "weightflow.teachers.cli",
            "build_semantic",
            "Build or resume a semantic multi-positive dataset",
        ),
        "mine": ("weightflow.teachers.cli", "mine", "Mine semantic positives"),
        "verify": ("weightflow.teachers.cli", "verify", "Verify every shard of a semantic dataset"),
        "analyze-semantic": (
            "weightflow.teachers.cli",
            "analyze_semantic",
            "Metrics and plots of a verified semantic dataset",
        ),
    },
    "flow": {
        "train": ("weightflow.flow.train", "main", "Train a weight flow (--resume auto to continue)"),
        "evaluate": ("weightflow.flow.evaluate", "main", "Held-out generative evaluation"),
        "generate": ("weightflow.flow.generate", "main", "Generate retrieval-MLP parameters"),
    },
    "retrieval": {
        "prepare": ("weightflow.retrieval.features", "main", "Cache held-out features, leakage audit"),
        "select": ("weightflow.retrieval.select", "main", "Validation-only sweeps and selection"),
        "controls": ("weightflow.retrieval.select", "controls_main", "Alpha-tuned control comparison"),
        "evaluate": (
            "weightflow.retrieval.evaluate",
            "main",
            "Held-out evaluation (--compare-with BASELINE for a comparison)",
        ),
        "plots": ("weightflow.retrieval.plots", "main", "Plots of held-out results"),
        "retrieve": ("weightflow.retrieval.retrieve", "main", "Rank gallery images for text"),
        "validate": (
            "weightflow.retrieval.validate",
            "main",
            "Validation-only retrieval for one flow run",
        ),
    },
    "pipeline": {
        "original": ("weightflow.pipeline", "main", "Original experiment end to end"),
        "semantic": ("weightflow.pipeline", "main", "Resumable semantic Stage A/B/C run"),
    },
}


def usage():
    lines = ["usage: weightflow GROUP COMMAND [options]   (add --help to any command)", ""]
    for group, commands in COMMANDS.items():
        lines.append(f"{group}:")
        lines += [f"  {name:<18}{info[2]}" for name, info in commands.items()]
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2 or argv[0] in ("-h", "--help"):
        print(usage())
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    group, name, *rest = argv
    if name not in COMMANDS.get(group, {}):
        print(f"weightflow: unknown command '{group} {name}'\n\n{usage()}", file=sys.stderr)
        return 2
    module, function, _ = COMMANDS[group][name]
    if group == "pipeline":
        rest = [name, *rest]
    sys.argv[0] = f"weightflow {group} {name}"
    getattr(importlib.import_module(module), function)(rest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
