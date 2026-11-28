# README command verification in the rqvae conda environment

Date: 2026-11-28. These are command/interface checks, not complete research runs
or benchmark reproduction. The exact invocation matrix and all generated gin
contents are recorded in [readme-command-validation.json](readme-command-validation.json).

## Environment and scope

- Existing conda environment: **rqvae**, Python **3.10.19**.
- Interpreter: `/opt/miniconda3/envs/rqvae/bin/python`; both installed training
  commands and pytest resolve inside the same environment.
- PyTorch 2.10.0, transformers 4.57.6, sentence-transformers 3.3.1,
  torch-geometric 2.7.0, Accelerate 1.12.0, Polars 1.38.1, pandas 2.3.3.
- Real-data training ran on **MPS**, with the normal compilation behavior enabled.
  The separate README CPU fixture deliberately disables compilation as documented.
- Training configurations include the original README gin files, with explicit
  verification overrides. The long iteration counts are reduced to two steps,
  checkpoint/evaluation intervals are shortened, seed 13 is fixed, and outputs
  are isolated under `out/readme-verification/`.
- Real-data runs select the documented MiniLM encoder/revision, encoding batch
  size 32, and input width 384. Original hidden widths, codebook sizes, latent
  widths, quantization modes, and training batch sizes remain unchanged, except
  the source-form decoder check explicitly uses batch size 8 for its one step.

## Results by README command

All invocations use `conda run -n rqvae` (with `--no-capture-output` where logs
are streamed). `python -m pip install -e ".[test]"` passed in this environment;
the README's separate venv creation was intentionally replaced by the requested
existing conda environment.

| README command family | What ran | Result |
| --- | --- | --- |
| `pytest` | Full regression suite in rqvae | **39 passed**, 91% coverage over the measured source-module groups |
| Quick API example | Verbatim README Python block extracted to a file and executed | Passed; semantic-ID shape `(5, 3)` |
| `python scripts/review_smoke.py` | First run and offline rerun using the actual pinned MiniLM weights | Passed; CPU encoding, both training stages, checkpoint reuse and ranking evaluation |
| `rqvae-train configs/rqvae_amazon.gin` | Included original config plus `amazon-small-encoder.gin` overrides | Passed; all **12,101 Beauty items** freshly processed, two MPS training steps, evaluation and checkpoint |
| `rqvae-train-decoder configs/decoder_amazon.gin` | Included original config plus `decoder-small-encoder.gin` overrides and the newly trained tokenizer checkpoint | Passed after generation fix; two MPS training steps, all **35 evaluation batches**, ranking metrics and checkpoint |
| `python train_rqvae.py ...` | Source-tree form; resumed the new Beauty checkpoint for one additional step | Passed; saved `checkpoint_2.pt` with iteration 2 |
| `python train_decoder.py ...` | Source-tree form; one MPS step at batch size 8 | Passed; checkpoint written. Full evaluation was exercised by the installed CLI above |
| `rqvae-train configs/rqvae_ml1m.gin` | Original config plus short-run/encoder overrides on the actual public dataset | Passed; **3,416 filtered movie items**, two MPS training steps, evaluation and checkpoint |
| `rqvae-train configs/rqvae_ml32m.gin` | Original config plus short-run/encoder overrides on the actual public dataset | Passed; **87,585 movie items**, public ML32M preprocessing, two MPS steps, evaluation and checkpoint |

The JSON report includes the exact derived configs rather than treating these
short runs as execution of unchanged research workloads. For example:

```gin
include "configs/rqvae_amazon.gin"
train.iterations=2
train.save_model_every=2
train.eval_every=2
train.save_dir_root="out/readme-verification/amazon/"
train.seed=13
train.item_text_encoder="sentence-transformers/all-MiniLM-L6-v2"
train.item_text_encoder_revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
train.item_text_batch_size=32
train.vae_input_dim=384
train.force_dataset_process=True
```

Run that derived configuration with:

```bash
conda run -n rqvae rqvae-train out/readme-verification/amazon-small-encoder.gin
```

Every saved verification checkpoint was loaded on CPU and checked for finite
model tensors and the expected iteration and preprocessing metadata. The local
768-feature Beauty example checkpoint also passed loading and semantic-ID
inference; this does not establish compatibility with freshly recomputed features.

## Failures found and corrected

**Sparse-catalog generation:** the old decoder sampled at most 64 tokens before
applying catalog-prefix masks. For a 256-token vocabulary and a sparse catalog,
it could miss all valid continuations and return out-of-catalog tuples with
`-inf` scores. A seeded reproduction returned `(185, 154)` and `(185, 247)`
for a catalog containing only `(0, 0)` and `(1, 1)`.

Generation now restricts sampling to catalog-valid children of the current
prefix. It keeps original model log probabilities for beam ranking, and repeats
a valid candidate if too few continuations exist for the requested beam count.
Regression cases cover 256-token sparse catalogs and more beams than available
catalog continuations, including logits whose probabilities underflow. Sampling
indices are drawn within the valid-child table so numerical zero probabilities
cannot admit an invalid vocabulary entry. The full real Beauty retrieval command passed on MPS
after the fix.

**Rotation-trick shape:** the helper's unrestricted `squeeze()` dropped the
feature axis for one-dimensional embeddings. A six-item, one-feature input
could become a `(6, 6)` output after broadcasting. Restricting the squeeze to
the internal matrix axis preserves `(6, 1)`. Tests now cover all three gradient
estimators with singleton batches, ordinary batches, and one-feature inputs,
including finite, nonzero input and codebook gradients.

Both sparse-catalog generation and the one-feature rotation case were also
checked directly on MPS in the rqvae environment after the fixes.

## Explicit limitations

- The unchanged default XXL model loaded and began a fresh Beauty encoding pass
  on MPS. Its observed progress projected approximately 1.5-2 hours, so that
  full cold-cache pass was deliberately interrupted. It is **not** recorded as
  a completed default-encoder run.
- An eight-item comparison of the existing unlabelled Beauty cache with fresh
  default-encoder outputs had cosine agreement of about 0.75-0.83. The strict
  compatibility check failed, so no old cache was reused or relabelled. This
  finding alone does not establish why the old features differ.
- Full research-scale iteration counts, convergence, and published benchmark
  reproduction were not tested. The two-step ranking values are not quality
  claims, particularly when semantic IDs collide.
- MovieLens retrieval remains unsupported. CUDA, distributed training, online
  W&B logging, and remote upload interfaces were not exercised.

Raw logs, derived configs and verification checkpoints are retained locally in
`out/readme-verification/` and intentionally excluded from version control.
