# Draft JOSS reviewer responses

Author review required. These responses have not been posted to the JOSS
thread. The revision is published in PR #77. The author has supplied the
community, maintenance, and development-gap statements below. The marked
security-report section still needs follow-up. Do not include the private
security report in public responses.

Review thread: https://github.com/openjournals/joss-reviews/issues/11241

Progress is tracked by reviewer in
[the revision checklist](joss-review-checklist.md).

## Author inputs received

- **Community influence:** community members have reported and investigated
  issues that led to code changes. The author identified issue #24 as a concrete
  example; its thread records the maintainer's fix and reporter confirmation.
  Merged external PR #27 provides a separate example of contributed code.
- **Maintenance:** the author plans to remain the sole maintainer. No specific
  response-time commitment was supplied; existing best-effort support applies.
- **Development gap:** no project work occurred during the seven-month period
  without visible GitHub contributions, including no private development.

## Inputs still needed from the author

1. **Private security report:** provide the report privately with any credentials
   removed. The reporting channel is enabled, but the emailed finding cannot
   be declared resolved without its reproduction details and verification.
2. **Final release:** review/approve the revision and proposed release 1.0.3.
   Final archive/citation synchronization needs the new version DOI, ideally
   reserved in a Zenodo draft before the release tag is created. The existing
   1.0.2 DOI must not be presented as archiving these new changes.

## Status update to the editor and all reviewers

Thank you for the reviews and for your patience. I have prepared revisions at
https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/77 addressing the supported workflow scope, configurable text
preprocessing, example configurations, dependency cleanup, dataset integrity,
and citation metadata. The paper now states that Amazon Reviews supports both
training stages, while MovieLens supports semantic-ID tokenizer training only.

The revised CPU verification runs real text encoding and both training entry
points, including tokenizer checkpoint reuse and ranking evaluation. A separate
CPU pass also preprocessed all 12,101 Amazon Beauty items with the smaller
encoder. Commands, versions, timings, and limitations are recorded in
`docs/review-validation.md`. The automated regression suite passes.

At the author's request, the README command families were also checked in the
existing rqvae conda environment on MPS with real Beauty, ML1M and ML32M data.
Short runs verified training, checkpointing and evaluation; exact overrides and
the unfinished cold-cache XXL check are recorded in
`docs/readme-command-validation.md`. These checks found and fixed sparse-catalog
generation returning invalid IDs, with regression coverage added.

The development changes are identified as unreleased 1.0.3.dev0. The currently
archived 1.0.2 release is now cited correctly. Final release/DOI synchronization
and the private security-report follow-up remain pending; I will update the
thread when those steps are complete.

## Reply to @aishukamal

Thank you for the review and your November follow-up. I have addressed the
MovieLens scope mismatch in https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/77. The paper now explicitly limits
end-to-end retrieval training and evaluation to Amazon Reviews, and describes
MovieLens 1M/32M as tokenizer-training workflows. I also removed the stale
MovieLens decoder config so the repository no longer presents it as runnable.

The community has helped identify and investigate issues that resulted in code
changes. For example, in [issue #24](https://github.com/EdoardoBotta/RQ-VAE-Recommender/issues/24),
users reported missing codebook gradients and investigated their cause. That
discussion informed my fix in
[commit f2b505d](https://github.com/EdoardoBotta/RQ-VAE-Recommender/commit/f2b505db13f2c73a8527403c1880b1bb600765e9),
and the reporter subsequently confirmed that the code worked. Separately,
[PR #27](https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/27) contributed
the empty-cluster K-means correction, which was merged. These are concrete
examples of community influence through both bug investigation and contributed
code.

I plan to continue as the sole maintainer. Community members can raise and
investigate issues and propose PRs, while I remain responsible for reviewing
and merging changes. Support remains best-effort, as documented in `SUPPORT.md`.
The outstanding PRs and unanswered issues identified in the review still need
follow-through. `docs/community-triage.md` records assessments and proposed
replies, but those tracker responses have not yet been posted. I am not claiming
that PRs #26 or #45 have been merged by this revision.

## Reply to @theRizwan

Thank you for the detailed reproduction and linked issues. Revisions are at
https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/77. Point by point:

- **#72 — preprocessing resources:** both training functions now expose the
  text encoder, revision, encoding batch size, and device through gin. The
  original XXL default is retained for existing checkpoints and its first-run
  cost is documented. The smaller verification configs pin MiniLM with 384
  features. Caches are separated by encoder/revision; checkpoints record this
  identity, and mismatches are rejected even when feature widths agree.
  The complete real-encoder CPU fixture run passed, and a separate full Beauty
  preprocessing pass covered 12,101 items in 32.52 seconds at about 2.69 GiB
  peak process RSS. The fixture run used under 0.7 GiB peak subprocess RSS on
  this machine. These are measured verification runs, not minimum requirements
  or benchmark-quality claims.
  The later rqvae conda/MPS audit also completes the real-data Beauty and
  MovieLens tokenizer command checks and full Beauty retrieval evaluation with
  explicit short-run/MiniLM overrides. It does not claim completion of the
  unchanged XXL cold-cache preprocessing or full research iteration counts.
  The README also provides ready-to-run real-data CPU-check configurations.
  `docs/hardware-requirements.md` reports nine CPU/MPS profiles and distinguishes
  model-file sizes, weight-only estimates, process RAM and MPS allocator counters.
  The Beauty CPU tokenizer and small retriever measured about 3.0 and 1.2 GiB
  process RSS respectively on the 48 GiB test machine; these are observations,
  not a guarantee of a minimum machine capacity.
- **#73 — obsolete MovieLens config:** removed `decoder_ml32m.gin`, qualified
  the paper's scope, and made the unsupported-dataset error explicit. Both
  MovieLens tokenizer backends have offline preprocessing regression checks.
- **#74 — release metadata:** corrected citations for the existing archived
  v1.0.2 release to `10.5281/zenodo.22200053`, documented the concept DOI, and
  recorded the historical snapshot's metadata error. The current branch is
  explicitly 1.0.3.dev0 and is not claimed to be in the older archive. The
  final revision release and its matching DOI remain pending before acceptance.
- **#75 — macOS requirements:** removed the unused CUDA dependency lock file.
  The supported dependency definitions remain `pyproject.toml` and
  `requirements.txt`.
- **#76 — Amazon source:** downloaded the P5 ZIP, recorded its size and SHA-256,
  and added ZIP/checksum validation before extraction, including clear errors
  for HTML/quota responses. The data source remains third-party hosted; no
  project-controlled mirror is being claimed.
- **References:** verified and added the Lee and Rajput DOIs to `paper.bib`.
- **Minor documentation:** all shipped gin configs now disable W&B logging;
  opt-in instructions are documented, and a MovieLens 1M tokenizer config is
  included.

Private vulnerability reporting is now enabled. [AUTHOR: Confirm receipt of
the emailed report and supply it privately for investigation. Do not state that
the reported finding is fixed until its reproduction has been checked.]

Thank you also for explaining the compiler-dump insertion spike. I checked the
two commits: `59e384ce` added `tl_out/` artifacts and `111065b7` removed them.
On community influence, issue #24 documents a user report and collaborative
investigation of missing codebook gradients that informed my fix in commit
`f2b505d`; the reporter then confirmed it worked. PR #27 is a separate merged
external contribution. I plan to remain the sole maintainer, responsible for
reviewing issues and proposed PRs, with support provided on a best-effort basis.
Assessments and draft replies for the older PRs and unanswered issues are in
`docs/community-triage.md`; posting those responses is still pending.

## Reply to @nehak2018

Thank you for the review and the Windows installation check. In https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/77:

- The paper now limits the two-stage retrieval workflow to Amazon Reviews and
  explicitly states that MovieLens supports tokenizer training only. The stale
  MovieLens decoder config has been removed.
- The Summary now explains semantic IDs in plain language, alongside its
  introductory explanation of conventional and generative retrieval.
- The README and contributor guide include Windows PowerShell and Command
  Prompt virtual-environment activation commands.
- Archived-release citations now consistently identify v1.0.2 and its existing
  Zenodo record. The development version is labelled separately. A final
  revision release and matching citation/DOI update are still required before
  acceptance.

On the development timeline: the public repository began in June 2024, and
development continued through subsequent releases. The apparent March 2025
insertion spike comes from temporary compiler debug artifacts added in
`59e384ce` and removed in `111065b7`.

During the seven-month period with no visible GitHub contributions, I did not
work on the project. There was no private or unpublished development during
that period; it was a pause in development.

For scope and significance, the intended contribution is a compact, inspectable
training workflow for semantic-ID recommendation research. The paper's existing
QuaSID reuse example, public checkpoint, and comparison with GRID and GenRec
remain the supporting evidence. The revised workflow description distinguishes
that research use from the currently unsupported MovieLens retrieval stage.

## Final follow-through before requesting completed checklists

- Review the changes published in PR #77 and its validation results.
- Review the community, maintenance, and development-gap responses now supplied
  from the author's statements.
- Assess and verify the private security finding, coordinating privately.
- Complete the final release/archive process in `docs/release-plan.md`.
- Run the revised paper-PDF workflow and inspect the proof.
- Run remote CI and optionally the manually dispatched CPU verification workflow.
- Post the reviewed responses; link #72–#76 to fixes and evidence. Keep each
  issue open until its required work is actually complete.
- Ask reviewers to rerun the documented checks and revisit their own checklists.
