# Draft JOSS reviewer response

Unposted draft for author review. The proposed public message below contains
one paragraph per reviewer, with the reviewer tagged at the start. Changes are
prepared in [PR #77](https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/77);
this draft does not claim that the PR has been merged or the reviewers have
accepted the revision. Progress is tracked in the
[reviewer checklist](joss-review-checklist.md).

## Draft message

@aishukamal, thank you for your review and November follow-up. In [PR #77](https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/77), I have qualified the paper and README so that Amazon Reviews supports both tokenizer and retriever training/evaluation, while MovieLens 1M/32M supports data preparation and tokenizer training only; the obsolete MovieLens decoder configuration has also been removed. On community influence, [issue #24](https://github.com/EdoardoBotta/RQ-VAE-Recommender/issues/24) records users reporting and investigating missing codebook gradients, which informed [my fix](https://github.com/EdoardoBotta/RQ-VAE-Recommender/commit/f2b505db13f2c73a8527403c1880b1bb600765e9); the reporter subsequently confirmed that it worked. Separately, [PR #27](https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/27) contributed the merged empty-cluster K-means correction. Community involvement has therefore shaped the implementation through both investigation and contributed code. I plan to remain the sole maintainer, reviewing issues and proposed PRs on a best-effort basis as described in `SUPPORT.md`. The older backlog still needs responses; its [assessments and draft replies](https://github.com/EdoardoBotta/RQ-VAE-Recommender/blob/joss-review-revisions/docs/community-triage.md) are prepared, but have not been posted.

@theRizwan, thank you for reproducing the command failures and opening issues #72–#76. [PR #77](https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/77) makes the text encoder, revision, encoding batch size and device configurable through both training entry points (#72). During these Codex-assisted review revisions, Codex introduced `sentence-transformers/all-MiniLM-L6-v2` as a new optional encoder for the smaller verification configurations; it was not part of the original workflow. The original `sentence-t5-xxl` default is retained. MiniLM produces 384-dimensional features and requires a newly trained RQ-VAE tokenizer; caches are separated by encoder/revision and new checkpoints validate preprocessing compatibility. These checks do not establish equivalent recommendation quality or show that the original XXL configuration fits in 8 GB. The unchanged XXL model loaded and began encoding, but its full cold-cache pass was stopped and remains unverified. The README now provides executable CPU-check configurations, documents downloads and first-run costs, and links a [RAM guide](https://github.com/EdoardoBotta/RQ-VAE-Recommender/blob/joss-review-revisions/docs/hardware-requirements.md) with round planning budgets explicitly labelled as estimates, plus nine measured profiles. [Command verification](https://github.com/EdoardoBotta/RQ-VAE-Recommender/blob/joss-review-revisions/docs/readme-command-validation.md) records the README API/CLI checks, short real-data Beauty/ML1M/ML32M tokenizer runs and complete Beauty ranking evaluation with explicit MiniLM/two-step overrides; the documented real-data CPU checks also passed. These are functionality checks, not complete research training or benchmark reproduction. Verification additionally found and fixed invalid sparse-catalog generation and a rotation-trick shape error; 42 regression tests pass in the `rqvae` conda environment and Ubuntu CI on Python 3.10/3.12. For #73, I removed the stale MovieLens decoder configuration and qualified MovieLens support as tokenizer-only. For #74, the existing v1.0.2 archive is now cited with DOI `10.5281/zenodo.22200053`, the historical metadata mismatch is documented, and these revisions are labelled unreleased `1.0.3.dev0`; publishing the final revision and synchronizing its version-specific DOI remain pending before acceptance. For #75, I removed the unrelated CUDA/macOS lock file; `pyproject.toml` and `requirements.txt` define the supported dependencies. For #76, I recorded the P5 archive's source, size and SHA-256, added checksum/ZIP validation before extraction and clear invalid-download errors; hosting remains third-party and no project-controlled mirror is claimed. I also added the Lee and Rajput DOIs, disabled W&B logging in shipped configurations with opt-in instructions, and added the ML1M tokenizer configuration. GitHub private vulnerability reporting is now enabled; investigation and verification of the emailed finding remain pending and will be handled privately. The March insertion spike corresponds to compiler dumps added in `59e384ce` and removed in `111065b7`. On community and future maintenance, issue #24 and merged PR #27 provide concrete examples of community influence; I plan to remain the sole maintainer with best-effort support. PRs #26/#45 and the seven unanswered issues you identified have been assessed in the [triage draft](https://github.com/EdoardoBotta/RQ-VAE-Recommender/blob/joss-review-revisions/docs/community-triage.md), but contributor replies and dispositions are still pending; this revision does not claim that the backlog is resolved.

@nehak2018, thank you for testing installation, the API example and the tests on Windows. [PR #77](https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/77) aligns the paper and README: Amazon Reviews supports both training stages and ranking evaluation, while MovieLens 1M/32M supports data preparation and tokenizer training only; the obsolete MovieLens decoder configuration has been removed. For scope and significance, the intended contribution is a compact, inspectable PyTorch workflow connecting semantic-ID learning to generative retrieval, with interchangeable quantization estimators for focused research and teaching. The paper's supporting evidence includes independent QuaSID reuse for public-dataset experiments, the public Beauty tokenizer checkpoint, and its comparison with GRID and GenRec; the new short verification runs are functionality checks and do not establish recommendation quality or reproduce published benchmark scores. On the development timeline, the project has been public since June 2024. During the seven-month period with no visible GitHub contributions, no project work occurred, including private or unpublished development: it was a pause in development. The March 2025 insertion spike was temporary compiler debug output added in `59e384ce` and removed in `111065b7`. To improve accessibility, the Summary now introduces conventional and generative recommendation before RQ-VAE and explains semantic IDs in plain language. The README and contributor guide now include both PowerShell and Command Prompt activation commands; Windows execution has not been retested in this revision. Finally, the existing v1.0.2 archive and citation references are corrected to DOI `10.5281/zenodo.22200053`, and the current revision is explicitly identified as unreleased `1.0.3.dev0`. Publication of the final revision and synchronization of its archive, release version and citations remain pending before acceptance.

## Source reviews and coverage

These links are for checking the draft against the reviewers' original comments;
the coverage notes are not part of the proposed public message.

- [@aishukamal's review](https://github.com/openjournals/joss-reviews/issues/11241#issuecomment-6102817157)
  and [November follow-up](https://github.com/openjournals/joss-reviews/issues/11241#issuecomment-6783716651):
  Amazon/MovieLens workflow scope and community influence.
- [@theRizwan's review](https://github.com/openjournals/joss-reviews/issues/11241#issuecomment-6109581880):
  #72 encoder configurability/resources and command verification; #73 stale
  MovieLens config; #74 release/archive metadata; #75 dependencies; #76 source
  integrity; private reporting and the unresolved emailed finding; Lee/Rajput
  DOIs; compiler-artifact history; community influence, open PRs and unanswered
  issues; future maintenance; W&B defaults and the ML1M example.
- [@nehak2018's review](https://github.com/openjournals/joss-reviews/issues/11241#issuecomment-6112917518)
  and [earlier Summary suggestion](https://github.com/openjournals/joss-reviews/issues/11241#issuecomment-5626923034):
  supported functionality, scope/significance, development timeline and gap,
  accessible Summary, Windows activation, and final release/archive consistency.

## Author inputs and remaining follow-through

The author supplied the issue #24 community-influence example, the plan to
remain sole maintainer, and the fact that no project work occurred during the
seven-month contribution gap. The draft uses these statements without promising
a response-time cadence.

- Review the code, manuscript and draft, including the newly introduced optional
  MiniLM encoder and the limits of its validation.
- Supply the emailed security report privately, with credentials removed, so it
  can be reproduced and any required fix verified. Do not include its private
  contents in the public response or claim the finding is resolved.
- Review the proposed backlog replies and dispositions in
  [community-triage.md](community-triage.md); they have not been communicated.
- Complete the final release/archive process in [release-plan.md](release-plan.md).
  The current v1.0.2 DOI must not be presented as archiving the new changes.
- Check the current PR's CI and paper proof before publication. The current
  42-case regression suite and paper build have passed; no new code is introduced
  by this response-format revision.
- Post the reviewed response and fix/evidence links when authorized, then ask
  reviewers to revisit their own outstanding checklist items. No reviewer
  checkbox or issue status has been changed by preparing this draft.
