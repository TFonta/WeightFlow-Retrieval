# WeightFlow-Retrieval

Text-to-image retrieval using neural networks generated from textual queries. Frozen OpenCLIP embeddings condition a flow matching model that generates the parameters of small image-scoring MLPs. Their predictions adjust CLIP cosine scores.

| Stage | Implementation and instructions |
|---|---|
| A · Train query-specific retrieval MLPs and build the weight dataset | [Dataset_Creation](Dataset_Creation/README.md) |
| B · Train conditional flow models in weight space | [Weights_Generation](Weights_Generation/README.md) |
| C · Generate retrieval MLPs, rank images and evaluate retrieval | [Retrieval](Retrieval/README.md) |

Use the `weightflow` Conda environment. For a new installation, the environment specification records the Linux CUDA 12.8 setup used for these experiments.

```bash
conda env create -f Dataset_Creation/environment.yml
conda activate weightflow
```

Dataset paths are configurable in each stage's YAML files. COCO images and Karpathy annotations must be available locally. Follow Stage A, then Stage B, then Stage C to reproduce the pipeline. Generation, retrieval and the real-data tests require the local artifacts produced by the preceding stages.

The repository includes source code, configurations, tests, documentation, numerical reports and figures. Checkpoints, generated network weights, teacher shards, tensor manifests, cached embeddings, logs and the full-dataset per-teacher CSVs are local artifacts excluded through the ignore rules. Stage documentation references their expected local paths. The two committed retrieval `ranks.npz` files contain query IDs, positive-image indices, subset masks and retrieval ranks.

The completed Stage C experiment used the COCO Karpathy 5,000-image test gallery, 25,010 captions and three random seeds. Mean recall was 51.09% for CLIP, 52.37% for an independently tuned fixed mean-teacher MLP and 52.76% for the ensemble of eight generated MLPs. See the retrieval documentation for validation selection, the caption-text overlap audit, uncertainty intervals, compute costs and limitations. [Stage C results](Retrieval/README.md)
