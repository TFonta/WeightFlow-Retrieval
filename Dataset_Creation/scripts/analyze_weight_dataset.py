import argparse

from weightflow.teachers.analysis import analyze_single

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze oracle diagnostics and within-query teacher diversity"
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    analyze_single(args.dataset, args.output)
