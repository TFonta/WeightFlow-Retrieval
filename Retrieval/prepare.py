import argparse

import torch

from weightflow.io import read_config
from weightflow.retrieval.features import prepare

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="Retrieval/configs/retrieval.yaml")
    torch.set_num_threads(3)
    print(prepare(read_config(p.parse_args().config)))
