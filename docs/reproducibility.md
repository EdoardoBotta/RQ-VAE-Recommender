# Reproducibility and verification

## Fast verification

The automated test suite checks residual K-means, all three quantization
estimators, gradients, semantic-ID shapes and ranges, Gumbel-Softmax sampling,
ranking metrics, duplicate-column handling, and learning-rate scheduling. It
does not download datasets or pretrained models.

```bash
python -m pip install -e ".[test]"
pytest
```

GitHub Actions runs the same suite on Python 3.10 and 3.12. This is the fastest
way for reviewers to verify core numerical behavior on CPU.

## Reproducing a training workflow

The example gin files in `configs/` record model dimensions, optimizer values,
dataset selection, evaluation intervals, and output paths. Training remains
stochastic; for a research run, record at least:

- the repository version or commit;
- the complete gin configuration and any command-line environment settings;
- Python, PyTorch, accelerator, and package versions;
- hardware type and number of devices;
- downloaded dataset version and preprocessing date;
- random seeds used by Python, NumPy, PyTorch, and data-loader workers;
- generated checkpoints and evaluation logs.

The RQ-VAE and retrieval model are deliberately trained in separate stages.
Retain the exact RQ-VAE checkpoint used to construct semantic IDs when reporting
retrieval results, because a different tokenizer changes the target vocabulary.
Generate corpus IDs with the model in evaluation mode. Items close to a
codebook decision boundary can still receive different IDs when hardware,
PyTorch kernels, precision, or the checkpoint changes; archive the generated ID
table when exact downstream reproduction matters.

Full example configurations target research-scale datasets and are not CI smoke
tests. Their runtime and memory needs depend strongly on the dataset, embedding
model, batch size, and accelerator. Weights & Biases logging is optional and can
be disabled with `train.wandb_logging=False` in a gin configuration.

See the [RAM planning guide](hardware-requirements.md) for round budgets by
encoder, dataset, and retriever size, followed by the supporting CPU/MPS profiles,
fresh versus cached preprocessing, and XXL weight-only estimates. The budgets
are estimates rather than tested minima. Real-data CPU-check configurations
and a memory-profiling command are provided there.

## Text encoders and caches

Both training entry points expose these gin parameters:

```gin
train.item_text_encoder="sentence-transformers/all-MiniLM-L6-v2"
train.item_text_encoder_revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
train.item_text_batch_size=32
train.item_text_device="cpu"
train.vae_input_dim=384
train.vae_n_cat_feats=0
train.seed=13
train.wandb_logging=False
```

The original default is `sentence-transformers/sentence-t5-xxl` (768 output
features), with a batch size of 2. Its weights require about 9.7 GB and the
reviewer observed an out-of-memory kill on an 8 GB RAM machine. A smaller
encoding batch does not reduce the memory needed to load those weights.
The pinned MiniLM model above has 384 output features and roughly 91 MB of
weights. Model download size excludes package dependencies and source datasets.

Changing the encoder changes the representation and requires training a new
tokenizer. Even when two encoders have the same output width, their features
and checkpoints are not interchangeable. Match all encoder settings in both
stages and set `train.pretrained_rqvae_path` to the checkpoint from stage one.
New checkpoints record encoder/revision/feature width; training rejects a
mismatch. Legacy checkpoints without that metadata are accepted only with the
original default encoder and no revision override.

Processed filenames include a hash of encoder name, requested revision, and
preprocessing schema version. Old unlabelled cache files remain on disk but are
not reused by this revision. This triggers one new preprocessing pass; raw
downloads remain reusable. `train.force_dataset_process=True` rebuilds and
reloads the selected cache. Batch size and device do not change the cache key;
record them separately when numerical differences matter. Pin a model revision
for reproducibility: the default `None` follows the model's current main branch
when creating a new cache.

The item loader uses the recorded text embedding width, excluding MovieLens
genre columns. MovieLens supports tokenizer training only. Its separate user
history preprocessing is retained, but it is not a supported retrieval-training
interface.

## Small complete verification

```bash
python scripts/review_smoke.py
# Subsequent runs can prohibit network access:
python scripts/review_smoke.py --offline
```

Run from the repository root. The script writes 32 fictional item descriptions
and 12 fictional user sequences in the same input format as the Amazon backend.
It uses the actual pinned MiniLM model, two tokenizer optimization steps, corpus
ID caching, tokenizer checkpoint reload, two retrieval optimization steps, and
constrained generation with hit-rate/NDCG evaluation. CPU execution, disabled
compilation, seed 13, and disabled W&B are explicit. Generated files are confined
to `out/review-smoke/`; reruns replace the verification logs and checkpoints.
The report records versions, timings, and the largest subprocess peak RSS.
It is a functionality check and does not establish model quality or reproduce
TIGER's published benchmark scores.

The regular offline tests cover both training stages with a deterministic
encoder stub, as well as MovieLens 1M/32M preprocessing fixtures. They do not
download model weights. The separate smoke command verifies a real encoder.
See [the validation record](review-validation.md) for measured results and a
full Amazon Beauty preprocessing check.

## Amazon source provenance and integrity

The Amazon backend uses the third-party P5 data bundle:

- Google Drive file ID: `1qGxgmx7G_WB7JE4Cn_bEcZ_o_NAJLE3G`
- Download URL: `https://drive.usercontent.google.com/download?id=1qGxgmx7G_WB7JE4Cn_bEcZ_o_NAJLE3G&confirm=t`
- Filename: `P5_data.zip`
- Verified on: 2026-11-28
- Size: **1,264,485,126 bytes**
- SHA-256: `511eba3f76facff1829339c0ef10a273207a25fd8bb97181331505d3cbea7238`

Downloads are checked as ZIP files and hashed before extraction. Unexpected
bytes fail with an actionable error. HTML quota/sign-in responses are reported
as download failures. The checksum identifies the bytes used, independently of
the mutable Drive URL. To verify a previously downloaded archive:

```python
from data.downloads import verify_p5_archive

verify_p5_archive("/path/to/P5_data.zip")
```

The archive contains Beauty, Sports, Toys, and Yelp subdirectories; this project
supports the first three. Source availability still depends on its third-party
owner. No project-controlled mirror has been published. If the source disappears,
an independently obtained archive must match the checksum before use; supplying
a newly versioned source requires a provenance update and verification.
Retain the source ZIP and checksum with experiment artifacts when possible.
The checksum does not retroactively verify raw files already on disk.

## Public artifacts

- The source release is archived at
  [Zenodo](https://doi.org/10.5281/zenodo.22200053) for v1.0.2.
- The [concept DOI](https://doi.org/10.5281/zenodo.22076162) covers all releases
  and resolves to the latest archive. The current 1.0.3.dev0 source changes are
  unreleased; they are not contained in the v1.0.2 archive.
- A trained Amazon Beauty RQ-VAE checkpoint is available from
  [Hugging Face](https://huggingface.co/edobotta/rqvae-amazon-beauty).
- Additional repository checkpoints are examples, not substitutes for reporting
  the configuration and software version used in a new experiment.
