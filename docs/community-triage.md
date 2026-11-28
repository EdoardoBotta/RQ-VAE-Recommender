# Community issue and PR triage draft

Prepared from the public tracker and code on 2026-11-28. No replies, closures,
labels, or PR decisions have been posted. The author should review these
dispositions before communicating them. This is not a promise that the backlog
has been resolved.

## Older external pull requests

### PR #26 — codebook gradients

https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/26

The diff separates approximate embeddings used by the reconstruction path from
original codebook embeddings used by quantization loss. The current code already
computes `QuantizeLoss(query=x, value=emb)` from the original embedding before
returning the gradient-estimator output. Existing tests exercise nonzero input
and codebook gradients for STE, rotation trick, and Gumbel-Softmax. The old patch
also changes interfaces that have since moved.

Proposed disposition: acknowledge that the specific codebook-gradient concern
is covered by the present implementation; compare the reproduction once more
with the contributor before closing as superseded. Do not merge the stale diff
or claim it resolves the separate stacked-residual question in issue #67.

Draft reply:

> Thank you for identifying the distinction between estimator outputs and the
> original codebook embeddings. The current implementation computes the
> quantization loss directly from the original embedding inside `Quantize`,
> and the regression suite checks codebook gradients for all three modes. The
> original diff targets an older interface, so I propose treating it as
> superseded by the current loss implementation. If your reproduction still
> produces missing codebook gradients on the current revision, please share
> it so that we can add it as a regression case before closing this PR.

### PR #45 — custom embedding datasets

https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/45

The diff introduces `CustomDataset`, a CUSTOM dataset enum, `.npy` inputs,
feature-width changes, and a separate semantic-ID export entry point. It does
not implement custom-data retriever training, and its adapter relies on an
older PyG-like `.data`/`processed_paths` interface. The current review changes
remove the fixed text width but do not implement this custom-data feature.

Proposed disposition: request a scoped rebase for tokenizer training/export
with dimension, ID order, split, and checkpoint tests. Keep custom retriever
support as a separate proposal. Do not silently adopt or close the contribution.

Draft reply:

> Thank you for the custom-embedding adapter and export workflow. This remains
> a useful tokenizer extension. The data/cache interfaces have changed since
> this PR was opened, and the current review revisions now record embedding
> dimensions and checkpoint preprocessing identity. Could this be rebased as a
> tokenizer-only change with tests for embedding width, item-ID order, optional
> split masks, and semantic-ID export? Custom sequential retriever data would
> need a separate interface and verification. I would like to preserve that
> distinction when reviewing the proposal.

## Unanswered issues identified by the reviewer

| Issue | Assessment | Proposed next action / draft response |
| --- | --- | --- |
| [#67](https://github.com/EdoardoBotta/RQ-VAE-Recommender/issues/67), stacked residual gradients | The current code subtracts estimator outputs between residual levels. Per-layer codebook-gradient tests do not settle whether later commitment losses contribute the intended encoder gradient. | Acknowledge the precise concern and keep open for an analytic/autograd comparison of stacked STE gradients and reconstruction scaling. Do not describe PR #26 or the present documentation changes as its fix. |
| [#61](https://github.com/EdoardoBotta/RQ-VAE-Recommender/issues/61), training stagnation | Custom aligned embeddings and older CLI flags; no reproduced cause. | Request a minimal feature sample or synthetic reproduction, current gin file, package versions, feature scale/width, gradient mode, and codebook-usage traces. Explain that loss values alone do not establish the cause. |
| [#55](https://github.com/EdoardoBotta/RQ-VAE-Recommender/issues/55), extent of original-paper reproduction | No published benchmark-reproduction claim is established by this revision. | Explain that this is a TIGER-style research implementation, specify supported datasets/stages, and distinguish the new functionality checks from replication of published scores. |
| [#53](https://github.com/EdoardoBotta/RQ-VAE-Recommender/issues/53), collapsed codebooks | Could involve optimization or implementation details; current small checks do not establish a fix for the user's data. | Ask for a current config and minimal feature reproduction; inspect feature norms, K-means initialization, per-level usage, and gradients. Keep open until reproduced or the reporter confirms resolution. |
| [#51](https://github.com/EdoardoBotta/RQ-VAE-Recommender/issues/51), checkpoint selection | Entropy and codebook usage are diagnostics, not a demonstrated proxy for downstream recommendation quality. | Recommend choosing checkpoints with a predeclared held-out validation protocol, measuring downstream ranking separately from the final test set. Do not claim highest entropy is necessarily best. |
| [#43](https://github.com/EdoardoBotta/RQ-VAE-Recommender/issues/43), MovieLens retrieval | The limitation is now explicit; tokenizer preprocessing is covered by fixtures. Retrieval remains unsupported. | Link the revised support table and tokenizer configs. Acknowledge the retrieval feature request and keep it separate from a runnable tokenizer workflow. |
| [#40](https://github.com/EdoardoBotta/RQ-VAE-Recommender/issues/40), cache indexing and pipeline coupling | Current tests check cache bounds and padding; a cache must match the complete corpus and item order. The deployment-architecture suggestion remains broader work. | Point to the cache validation and request a reproduction if the shape error persists. Explain the corpus/ID-order invariant. Acknowledge the suggested asynchronous production pipeline as a separate design proposal. |

## Additional evidence of community engagement

- In [issue #24](https://github.com/EdoardoBotta/RQ-VAE-Recommender/issues/24),
  community members reported and investigated missing codebook gradients. The
  author identified this discussion as an example of community influence. The
  thread records the maintainer's fix in
  [commit f2b505d](https://github.com/EdoardoBotta/RQ-VAE-Recommender/commit/f2b505db13f2c73a8527403c1880b1bb600765e9)
  and the reporter's confirmation. The thread also links proposed PR #26, which
  remains open; it must not be described as merged.
- PR #27's empty-cluster K-means fix was merged as commit `6fa2b6f`.
- Issue #35's sequence-storage concern corresponds to the existing regression
  cases for list/tensor histories, padding, and minimum valid history length.
- Issue #58's semantic-ID stability question is addressed in the reproducibility
  guide's evaluation-mode, precision, hardware, and archived-ID-table guidance.
- Issue #46's ID collisions are documented in the tokenizer/API description.

The author has confirmed community influence through issue reporting and
investigation and plans to continue as the sole maintainer. Support remains
best-effort; no numerical response cadence has been promised. Drafting this
triage does not constitute posting responses or resolving the backlog.
