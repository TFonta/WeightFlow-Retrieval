"""Compare two golden files recursively; exit nonzero on any difference.

    python tests/golden/compare.py tests/golden/old.pt tests/golden/new.pt [--atol 0]

With the default --atol 0 tensors must be bitwise equal. Pass a small tolerance
only for values documented as reduction-order sensitive.
"""

import argparse
import math
import sys

import torch


def walk(a, b, path, atol, problems):
    if type(a) is not type(b) and not (
        isinstance(a, (int, float)) and isinstance(b, (int, float))
    ):
        problems.append(f"{path}: type {type(a).__name__} != {type(b).__name__}")
    elif isinstance(a, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                problems.append(f"{path}.{key}: missing in {'new' if key in a else 'old'}")
            else:
                walk(a[key], b[key], f"{path}.{key}", atol, problems)
    elif isinstance(a, list):
        if len(a) != len(b):
            problems.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", atol, problems)
    elif isinstance(a, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype:
            problems.append(f"{path}: {a.dtype}{list(a.shape)} != {b.dtype}{list(b.shape)}")
        elif a.dtype == torch.bool or not a.is_floating_point():
            if not torch.equal(a, b):
                problems.append(f"{path}: {(a != b).sum().item()} differing entries")
        else:
            same_nan = torch.isnan(a) == torch.isnan(b)
            diff = (a - b).abs().nan_to_num(0)
            if not same_nan.all() or diff.max() > atol:
                problems.append(f"{path}: max abs diff {diff.max().item():.3e}")
    elif isinstance(a, float) or isinstance(b, float):
        if not (math.isnan(a) and math.isnan(b)) and abs(a - b) > atol:
            problems.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        problems.append(f"{path}: {a!r} != {b!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    old = torch.load(args.old, weights_only=True)
    new = torch.load(args.new, weights_only=True)
    sections = args.only or sorted(set(old) | set(new))
    failed = False
    for name in sections:
        problems = []
        if name not in old or name not in new:
            problems.append("section missing")
        else:
            walk(old[name], new[name], name, args.atol, problems)
        failed |= bool(problems)
        print(f"{'FAIL' if problems else 'ok  '} {name}")
        for line in problems[:20]:
            print("     ", line)
        if len(problems) > 20:
            print(f"      ... {len(problems) - 20} more")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
