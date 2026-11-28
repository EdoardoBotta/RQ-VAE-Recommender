# Changelog

Notable user-visible changes are documented here. This project follows
[Semantic Versioning](https://semver.org/).

## Unreleased

Development version: 1.0.3.dev0. These review revisions are not yet archived.

- Document measured CPU/MPS memory by stage and batch size, distinguish runtime
  memory from model downloads, provide round RAM planning budgets by workload,
  and include a profiler and real-data CPU checks.

- Fix sparse-catalog generation returning invalid IDs or infinite beam scores;
  sample only valid continuations and handle small catalogs explicitly.
- Preserve rotation-trick tensor shapes for one-feature embeddings.
- Verify README command families in the rqvae conda environment on real Beauty,
  MovieLens 1M and MovieLens 32M data with explicit short-run configurations.

- Limit end-to-end retrieval claims to Amazon Reviews; remove the obsolete
  MovieLens decoder config and add a MovieLens 1M tokenizer config.
- Make text encoder, revision, encoding batch size, and device configurable.
  Separate feature caches by encoder/revision, preserve embedding dimensions,
  and validate checkpoint preprocessing compatibility.
- Add CPU verification of text preprocessing, both training entry points,
  checkpoint reuse, and catalog-constrained generation, plus regression tests.
- Correct MovieLens item metadata and Polars history conversion; make forced
  preprocessing reload the regenerated data.
- Correct training step counts and resumed checkpoint-save boundaries.
- Verify the Amazon/P5 ZIP checksum before extraction and report invalid downloads.
- Parse metadata as literals, disable W&B in shipped configs, remove the unused
  CUDA requirements file, and document Windows setup and resource requirements.
- Add the two missing paper DOIs and distinguish pinned release citations from
  the all-versions DOI.

## 1.0.2 - 2026-08-31

Archived tag: `v1_0_2`, DOI: https://doi.org/10.5281/zenodo.22200053.
That immutable snapshot incorrectly contains package/citation version 1.0.1;
these metadata corrections are recorded in the development revision above.

- Add standards-based Python packaging and command-line entry points.
- Add automated tests, continuous integration, and JOSS paper validation.
- Expand installation, usage, API, contribution, support, and citation guidance.
- Normalize list/tensor sequence storage during training subsampling and reject
  invalid corpus-cache IDs with actionable errors.
- Document the supported workflow and semantic-ID collision handling.

## 1.0.1 - 2026-08-24

- Archive the `v1_0_1` source release on Zenodo.
- Include RQ-VAE checkpoints for the documented Amazon and MovieLens workflows.
- Add NDCG evaluation and codebook-collapse diagnostics.

## 1.0.0 - 2026-06-30

- First tagged release of the two-stage semantic-ID tokenization and generative
  retrieval workflow.
