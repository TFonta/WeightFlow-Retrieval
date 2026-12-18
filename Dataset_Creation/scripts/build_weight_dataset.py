import argparse

from weightflow.io import read_config
from weightflow.teachers.build import build_single

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or resume the Stage A weight dataset")
    parser.add_argument("--config", required=True)
    build_single(read_config(parser.parse_args().config))
