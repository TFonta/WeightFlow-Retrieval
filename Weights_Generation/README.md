# Stage B · Text-conditioned generation of retrieval MLP weights

For implementation navigation and compatibility rules, see the [code guide](../docs/code-guide.md). This same Stage B implementation trains both the original and semantic teacher experiments. The results below describe the original models; the semantic run uses [residual_flow_semantic_full.yaml](configs/residual_flow_semantic_full.yaml) and saves to `outputs/semantic_full/`.

Stage B learns a distribution over the 8,353 parameters of a Stage A retrieval MLP given a 512-dimensional CLIP text embedding. The generator returns absolute weights in the exact parameter order of the teacher. The default experiment uses a DeepWeightFlow-inspired conditional MLP. A second architecture uses residual blocks and FiLM conditioning. A third configuration trains the default architecture in a 512-dimensional PCA representation.

## Measured results

Each checkpoint completed six passes over 1,490,604 eligible training teachers. The final epoch achieved the lowest EMA flow loss for all three models. Flow validation used all 165,848 validation teachers. The following absolute-weight L2 distances use the same 128 held-out captions, four real teachers and four generated samples per caption.

| Model and best checkpoint | Correct text → teacher | Shuffled text → teacher | Null text → teacher | Two generated replicas of one query |
| --- | ---: | ---: | ---: | ---: |
| [Direct conditional MLP](outputs/deepweightflow/best.pt) | 15.65 | 16.27 | 16.23 | 17.73 |
| [FiLM residual MLP](outputs/residual_flow/best.pt) | 15.97 | 16.68 | 16.60 | 18.38 |
| [Conditional MLP with PCA](outputs/pca_flow/best.pt) | 11.82 | 12.65 | 12.67 | 10.18 |

Correct text reduced the mean paired teacher distance in all three experiments. The real within-caption teacher distance was **0.528**. Even the PCA flow generated far more variation within a caption than the observed teachers. On the fixed probes, its within-caption RMS response difference averaged 0.306 versus 0.0184 for teachers. The PCA basis captured 76.69% of training variance; reconstruction MSE in normalized coordinates was 0.2113 on training weights and 0.2150 on the held-out sample. The full validation flow losses were 1.4147 for the direct MLP and 1.3360 for FiLM. The PCA loss was 5.0346 in its unwhitened latent coordinates.

Every model reconstructed 512 finite generated MLPs in evaluation. The [raw-caption example](outputs/dog_weights.pt) includes four directly loadable state dictionaries. Each report includes the conditioning controls, MMD, exact nearest-neighbor statistics and figure data. [Direct model report](outputs/deepweightflow/evaluation/summary.json) · [FiLM report](outputs/residual_flow/evaluation/summary.json) · [PCA report](outputs/pca_flow/evaluation/summary.json)

## Run or load a checkpoint

Run these commands from the **repository root** in the existing `weightflow` environment. The package is installed with `pip install -e .`; with a noninteractive shell, prefix each command with `conda run --no-capture-output -n weightflow python -m`.

```bash
conda activate weightflow

weightflow flow generate \
  --checkpoint Weights_Generation/outputs/deepweightflow \
  --query "A dog running on the beach" --num-samples 4 --num-steps 50 \
  --state-dicts --output Weights_Generation/outputs/dog_weights.pt

weightflow flow evaluate \
  --checkpoint Weights_Generation/outputs/deepweightflow

python -m pytest tests/test_flow.py -q
```

A `--checkpoint` directory means its `best.pt`; a file path selects a specific checkpoint. For cached embeddings, replace `--query` with `--query-id SENTENCE_ID`. Repeat the selected flag for multiple queries. Use `--solver euler` or `--solver rk4`, `--seed`, and optionally `--trajectory`. The output contains `weights[B,K,8353]`, the conditioning embeddings, parameter specification, seed and solver settings. An optional trajectory has shape `[steps+1,B,K,representation_dim]`. New text uses the same OpenCLIP backbone, pretrained weights, tokenizer and final L2 normalization as Stage A.

```python
import torch
from Weights_Generation.common import retrieval_model, unflatten
from Weights_Generation.utils.checkpointing import load_generator

device = "cuda" if torch.cuda.is_available() else "cpu"
model, ckpt = load_generator("Weights_Generation/outputs/deepweightflow/best.pt", device)
# query_embeddings is a [B,512] tensor from the Stage A text encoder.
weights = model.generate(query_embeddings, num_samples=4, num_steps=50, solver="rk4", seed=42)
mlp = retrieval_model(ckpt["parameter_spec"]).to(device).eval()
mlp.load_state_dict(unflatten(weights[0, 0], ckpt["parameter_spec"]), strict=True)
```

## Data and split

The Stage A manifest contains 566,747 caption queries and 2,266,988 valid teachers across 4,428 shards. Stage B inherits its image-grouped train/validation assignment. It admits queries whose annotated positive IDs belong to Karpathy `train` and official `train2014`, and excludes IDs listed in official `captions_val2017.json`. This excludes 152,634 Karpathy `restval` captions. All four replicas retain their query's partition.

| Eligible partition | Queries | Teachers |
| --- | ---: | ---: |
| Training | 372,651 | 1,490,604 |
| Validation | 41,462 | 165,848 |

These restrictions apply before normalization, PCA, optimizer updates and evaluation sampling. The upstream teachers were trained against Stage A's original negative pool, which included `restval` images. An initial run using the broader Karpathy pool was stopped when the official-split overlap was identified. The released models started from fresh initialization.

The loader memory-maps the manifest and shards, filters by teacher validity and split, shuffles shard order and mixes examples within bounded blocks. Every eligible teacher appears once per epoch. Tail batches and gradient accumulation use actual sample counts. A cache entry always pairs the teacher with the embedding of its own caption. The data configuration accepts an override for `karpathy_annotations` when the original file has moved. Its digest must match Stage A's provenance.

## Training

```bash
weightflow flow train --config configs/flow/deepweightflow.yaml
weightflow flow train --config configs/flow/residual_flow.yaml
weightflow flow train --config configs/flow/pca_flow.yaml

# Continue an interrupted run (uses <training.output>/latest.pt when it exists)
weightflow flow train --config configs/flow/deepweightflow.yaml --resume auto

# Train on another Stage A run with a separate output directory and a shorter budget
weightflow flow train --config configs/flow/residual_flow.yaml \
  --set data.weights_path=Dataset_Creation_v2/outputs/stage_a_full/manifest.pt \
  --set training.output=Weights_Generation/outputs/residual_flow_from_v2 \
  --set training.epochs=3
```

For a new experiment, choose a fresh `training.output`. For an interrupted experiment, resume the matching configuration. `--resume PATH` continues from a specific checkpoint; training into an existing output directory without resuming raises an error. `--set section.key=value` overrides any config value for one run. `--device cuda:1` selects a particular GPU; `--device cpu` uses CPU. The six-epoch budget and batch size of 512 are starting points for these full-partition runs. Architecture width, precision, optimizer settings, accumulation, patience, condition dropout, noise and integration settings are configurable.

- **Preprocessing.** The default target is the residual from the shared Stage A reference. Per-layer normalization pools every weight and bias coordinate of a linear layer, including variance between coordinate means. Global and per-parameter modes and absolute weights are supported. Standard deviations are floored at the configured epsilon. Because the official-split filter changes the population, these runs refit moments from eligible training teachers. The stored inverse restores original units and the reference.
- **Optional alignment.** Set `alignment.enabled: true` to minimize distance to the common reference by alternating Hungarian assignments for hidden-neuron permutations. Each assignment reorders incoming rows, bias entries and outgoing columns together. The loader checks equivalent outputs on real cached image embeddings before atomically caching each aligned shard. A full alignment pass needs additional disk space and CPU time. Shared initialization makes this an experimental switch.
- **Optional PCA.** The PCA configuration fits a randomized covariance range finder and a smaller eigensystem in two passes over **training** weights. `n_components` sets the retained rank or rank cap. With `explained_variance_threshold`, the smallest rank reaching the threshold is retained, and an insufficient cap raises an error. Checkpoints contain the normalized-space center, orthonormal basis, retained variance ratios, reconstruction MSE and inverse normalization. Generation inverts the projection into the retained subspace. PCA discards variance outside that subspace.
- **Flow objective.** The model predicts target minus source along a uniformly sampled linear interpolation, with optional additive Gaussian path noise. Loss is mean squared error per coordinate. Training and sampling share `source_std` from the checkpoint. Defaults are 1 for the source standard deviation and 0 for path noise. For the upstream small-noise setting, use 0.01 and 0.001 respectively.
- **Conditioning.** The baseline concatenates noisy weights, learned time features and a learned continuous CLIP projection, then uses widths H, H/2 and H. The alternative modulates normalized hidden states with a per-block scale and shift from time and text. Ten percent of training examples receive the all-zero null embedding, providing a trained unconditional branch. Correct text remains fixed through every ODE step.
- **Optimization.** Training uses AdamW, cosine learning-rate decay, finite-gradient checks, gradient clipping, optional BF16 and an EMA velocity field. Validation uses the EMA and the same seeded time/noise draws each epoch on the entire eligible validation partition. Early stopping and `best.pt` use this validation loss. Atomic epoch checkpoints store live and EMA weights, optimizer, scheduler, RNG states, preprocessing, dataset and split fingerprints, architecture and parameter specification. `latest.pt` resumes at the next epoch.

## Evaluation

Each evaluation samples 128 eligible held-out captions and generates four networks per caption. It measures layer moments, absolute and residual norms, within-query pair distances, between-query centroid distances and exact nearest-neighbor distance to **all 1,490,604 eligible training teachers** by streaming the training partition. A fixed bank of 8,192 training teachers provides a secondary estimate and the reference for visualization PCA. The RBF MMD² uses the unbiased estimator and a median-distance bandwidth fixed from training weights.

Correct, shuffled and null text use identical starting noise. The shuffled assignment has no fixed points. A separate experiment holds each noise draw fixed across captions. These controls distinguish the response to text from variation across noise draws for a single caption. For a functional check, reconstructed MLPs process 64 fixed, cached image embeddings. The measured quantity is RMS difference in raw MLP responses. Weight-space and probe agreement alone cannot establish retrieval performance.

Each run's `evaluation/` contains JSON/CSV measurements and PNG/PDF plots for losses, distributions, layer statistics, norms, PCA projections, diversity, ODE paths and latency. Visualization PCA axes are fitted to the training reference bank. PCA-enabled runs also report retained variance and reconstruction error. Latency is the synchronized mean of three warmed batches for each step count and solver. The direct-weight and PCA losses are measured in different coordinate systems.

## Source and verification

The flow path, bottleneck MLP, concatenated time/condition features, Euler/RK4 integration and optional weight matching adapt methods from Neural Dynamics' MIT-licensed DeepWeightFlow, revision `eeb79fdc93ea64ad87a1db6ab253f7f1e4a13dd1`. Its standard trainer, class-conditional model, MLP parameter containers, permutation specifications and configuration informed the implementation. Here the text projection accepts continuous CLIP embeddings and the representation uses Stage A's interleaved weight/bias ordering. The original license and copyright notice are included. [Upstream source](https://github.com/NNeuralDynamics/DeepWeightFlow/tree/eeb79fdc93ea64ad87a1db6ab253f7f1e4a13dd1/flowmatching) · [License](LICENSE-DeepWeightFlow)

The tests use real COCO caption embeddings and saved Stage A MLPs. They compare normalization moments with direct training-only estimates, check inversion and PCA reconstruction, permute and reconstruct actual MLPs, verify caption/teacher pairing, exercise gradients and generation for both architectures, compare the ODE solver with a closed-form solution, and check exact epoch-boundary resume on CPU.
