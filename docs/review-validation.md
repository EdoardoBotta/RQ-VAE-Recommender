# JOSS revision validation

Date: 2026-11-28. Branch: `joss-review-revisions`.

The later [README command audit](readme-command-validation.md) uses the author's
requested **rqvae conda environment**, real Beauty/ML1M/ML32M data, and MPS
training. It records 39 passing cases after two additional interface fixes,
exact short-run overrides, and the uncompleted cold-cache XXL check. The CPU
measurements below describe the earlier verification environment separately.

The [memory guide](hardware-requirements.md) adds nine measured CPU/MPS
profiles, two real-data CPU-check configs and a profiler. The current suite has
42 passing cases, including the additional configs and profiler failure-reporting
check; the earlier 39-case command audit remains recorded separately.

## Environment

- macOS 26.5.1, arm64, CPU execution.
- Python 3.13.11; temporary virtual environment reusing the installed PyTorch.
- PyTorch 2.10.0, torch-geometric 2.8.1, sentence-transformers 5.7.0,
  transformers 4.57.6, Accelerate 1.16.0, Polars 2.2.0, pandas 3.1.1.
- Actual text encoder: `sentence-transformers/all-MiniLM-L6-v2`, revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, output width 384.

## Automated verification

```bash
HF_HUB_OFFLINE=1 WANDB_MODE=disabled python -m pytest \
  --cov=data --cov=distributions --cov=evaluate --cov=init --cov=modules \
  --cov-report=term-missing
```

The suite passes, including the original 15 cases plus encoder/cache identity,
forced preprocessing, checkpoint incompatibility, invalid/changed archives,
MovieLens 1M/32M fixtures, shipped-config parsing, and both training stages.
The local run reported 92% coverage over the module groups listed above; training
scripts are exercised but are not included in that coverage denominator.
Third-party PyTorch deprecation warnings remain.

The source distribution and wheel build successfully as `1.0.3.dev0`.
`MANIFEST.in` includes configs, scripts, documentation, citation metadata, and
tests in the source distribution. The editable installation provides both CLI
entry points.

## Actual-encoder complete CPU check

Command (first run permits the model download):

```bash
python scripts/review_smoke.py
python scripts/review_smoke.py --offline
```

The fixture has 32 synthetic item descriptions and 12 synthetic user sequences.
Two optimization steps run in each stage. The retriever reloads the tokenizer
checkpoint, constructs corpus IDs, and performs ranking evaluation. Compilation
and W&B are disabled, and seed 13 is fixed. Both stages exit successfully and
write `checkpoint_1.pt`. The cached-model rerun measured:

| Stage | Elapsed time |
| --- | ---: |
| RQ-VAE CLI, including fresh fixture preprocessing | 3.22 s |
| Retriever CLI, including corpus IDs and ranking evaluation | 2.62 s |

Largest subprocess peak RSS: **590.28 MiB**. The earlier first-model-download
run completed in 8.60 s and 2.67 s, at **637.48 MiB** peak RSS. Timings and
memory are measurements on this machine, not minimum hardware requirements.
The report uses `getrusage` on POSIX; on Windows the peak RSS field is `null`.
Synthetic ranking values are functionality evidence, not benchmark results.

Generated report: `out/review-smoke/report.json`. Logs and checkpoints are in
the same directory and intentionally excluded from version control.

## Full Amazon Beauty preprocessing

A separate actual-encoder pass processed **all 12,101 Beauty items**, not just
the synthetic fixture. Encoding batch size: 32; CPU; same pinned MiniLM model.
Measured elapsed preprocessing time: **32.52 s**; peak process RSS:
**2,752.48 MiB** (about 2.69 GiB).

Before running it, SHA-256 values of the existing Beauty `datamaps.json`,
`sequential_data.txt`, and `meta.json.gz` were compared with the corresponding
members of the newly downloaded and verified P5 ZIP. All matched. The ZIP
digest is recorded in [reproducibility.md](reproducibility.md).

To reproduce the full preprocessing pass after installing the package:

```python
from data.processed import ItemData, RecDataset

items = ItemData(
    root="dataset/amazon",
    dataset=RecDataset.AMAZON,
    split="beauty",
    item_text_encoder="sentence-transformers/all-MiniLM-L6-v2",
    item_text_encoder_revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    item_text_batch_size=32,
    item_text_device="cpu",
    force_process=True,
)
print(len(items), items.feature_dim)  # 12101, 384
```

This full-data check covers preprocessing. It does not establish full-dataset
training convergence or reproduce the original TIGER benchmark results.

## Metadata and review checks

- Both requested DOIs were verified against Crossref title metadata and added:
  `10.1109/CVPR52688.2022.01123` and `10.52202/075280-0452`.
- Zenodo record `22200053` was checked: title RQ-VAE Recommender, version
  `v1_0_2`, publication date 2026-08-31. Pinned archived-release references
  now identify it explicitly. The development revision is not claimed archived.
- GitHub private vulnerability reporting was enabled and verified through the
  repository API. The emailed report itself has not been supplied or assessed.
- The March 2025 compiler-dump insertion/removal was verified in local history:
  `59e384ce` added `tl_out/` artifacts and `111065b7` removed them. External PR
  #27 is present as merge commit `6fa2b6f`.
- The JOSS PDF workflow built the revised four-page draft successfully. The
  artifact from [run 46182286658](https://github.com/EdoardoBotta/RQ-VAE-Recommender/actions/runs/46182286658)
  was downloaded, rendered with Poppler, and visually inspected on all four
  pages. The manuscript/bibliography did not change between that artifact and
  commit `6d9bc64`; the newer PDF build also passed. Text, citations, and page
  boundaries are legible; the JOSS draft watermark and placeholder publication
  metadata remain expected until final journal production.
- Ubuntu regression jobs passed on Python 3.10 and 3.12 for commit `6d9bc64`,
  with 29 test cases per job in
  [run 46182933018](https://github.com/EdoardoBotta/RQ-VAE-Recommender/actions/runs/46182933018).
  An earlier test-collection failure was caused by importing the source-tree
  verification script as an installed package; loading it explicitly fixed
  both the pytest console entry point and remote CI. See
  [PR #77](https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/77) for current
  head checks. Windows execution and the manually triggered actual-encoder
  workflow have not been retested remotely.
