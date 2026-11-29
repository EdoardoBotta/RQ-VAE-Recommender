# Changelog

Notable user-visible changes are documented here. This project follows
[Semantic Versioning](https://semver.org/).

## 1.0.3 - 2026-11-29

- Archive the release at [DOI 10.5281/zenodo.24664037](https://doi.org/10.5281/zenodo.24664037).
- Make text encoders, revisions, encoding batches and devices configurable;
  separate feature caches and validate checkpoint compatibility.
- Add small-model CPU checks on real Beauty data and an ML1M tokenizer config.
- Fix preprocessing reloads, training/resume update counts, catalog-constrained
  generation and singleton feature shapes in the rotation-trick helper.
- Check the P5 archive checksum, improve download errors and parse metadata as
  literals.
- Remove the unsupported MovieLens retriever config and unrelated CUDA lockfile;
  disable W&B in examples and clarify supported workflows and RAM budgets.
- Synchronize release, citation and archive metadata for the JOSS review.

## 1.0.2 - 2026-08-31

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
