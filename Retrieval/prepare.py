import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import torch
from Weights_Generation.common import read_config
from Retrieval.data import audit

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="Retrieval/configs/retrieval.yaml")
    torch.set_num_threads(3)
    r = audit(read_config(p.parse_args().config))
    print(
        {
            k: (v["images"], v["queries"], len(v["repeated_training_text_query_ids"]))
            for k, v in r["splits"].items()
        }
    )
