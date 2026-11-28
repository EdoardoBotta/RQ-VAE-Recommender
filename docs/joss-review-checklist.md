# JOSS review revision checklist

Updated: 2026-11-28. Changes are prepared on `joss-review-revisions`; see its
[PR #77](https://github.com/EdoardoBotta/RQ-VAE-Recommender/pull/77) for CI and merge status.

Checked items mean our implementation, verification, or draft is complete at
the stated scope. They do not mean a GitHub issue is closed, a change has been
published, or a reviewer has accepted it. The reviewers control their own JOSS
checklists.

## @theRizwan

[Full review](https://github.com/openjournals/joss-reviews/issues/11241#issuecomment-6109581880)

- [x] **#72: configurable preprocessing and documented resources.** Both training
  entry points accept encoder, revision, encoding batch size, and device.
  Encoder-specific caches and checkpoint compatibility checks are implemented.
  Real MiniLM encoding and both training stages passed on a small synthetic
  fixture; full Amazon Beauty preprocessing also passed for 12,101 items.
  Evidence: [validation](review-validation.md), [reproducibility](reproducibility.md).
  The later [README command audit](readme-command-validation.md) also verifies
  the real-data training entry points in the rqvae conda environment on MPS,
  with the documented short-run/encoder overrides and cold-cache limitations.
  The [memory guide](hardware-requirements.md) now adds nine measured profiles,
  clearly labelled XXL estimates and unmeasured setups, plus ready-to-run
  real-data CPU-check configurations.
- [x] **#73: stale MovieLens decoder config and workflow claims.** Removed the
  invalid config, qualified the paper, and clarified the unsupported-dataset
  error. MovieLens tokenizer backends have fixture regression checks.
- [ ] **#74: final release/version/archive consistency — partially addressed.**
  The current archived v1.0.2 citation is corrected, its historical metadata
  error is documented, and development is labelled 1.0.3.dev0. The new final
  release, version DOI, and synchronized final citations are still pending.
  See [release plan](release-plan.md).
- [x] **#75: unrelated CUDA/macOS dependency file.** Removed
  `requirements_macos.txt`; supported dependency definitions agree.
- [x] **#76: Amazon source integrity.** Downloaded and hashed the P5 ZIP,
  documented size/source/digest, and added ZIP/checksum validation and actionable
  invalid-download errors. No project-controlled mirror is claimed; the review
  offered a documented checksum as the minimum alternative.
- [x] **Private reporting channel.** Enabled GitHub private vulnerability
  reporting and verified the repository setting through the API.
- [ ] **Private security finding.** Await the emailed report, reproduce it,
  implement any remaining fix, and verify it privately. Enabling the reporting
  channel alone does not resolve the finding.
- [x] **References / #71.** Verified and added the Lee and Rajput DOIs.
- [x] **Development spike explanation.** Verified that the two cited commits
  added and then removed compiler debug artifacts.
- [x] **Community evidence and backlog assessment prepared.** Documented the
  merged external PR and assessed older PRs #26/#45 plus the seven unanswered
  issues. [Triage and draft replies](community-triage.md).
- [x] **Community/maintenance statements incorporated.** The author supplied
  issue #24 as an example of community influence and confirmed plans to remain
  the sole maintainer. The reply cites the resulting fix, distinguishes merged
  PR #27, and states best-effort support without inventing a response cadence.
- [ ] **Reviewer and backlog responses communicated.** The updated reviewer
  answer and proposed tracker replies have not been posted.
- [x] **Minor: W&B behavior.** Shipped configs disable logging; opt-in behavior
  is documented.
- [x] **Minor: MovieLens 1M tokenizer example.** Added a gin config, verified
  config parsing, and completed public ML1M preprocessing plus a two-step
  tokenizer training/evaluation/checkpoint run on MPS. This is not a claim of
  training convergence or benchmark reproduction.

Outstanding reviewer checklist areas: Good practices still depends on the
security finding and final release; Functionality/Installation instructions
have local fixes and verification for reviewer rerun; References have a local
fix. None of the reviewer's boxes has been changed by us.

## @aishukamal

[Full review](https://github.com/openjournals/joss-reviews/issues/11241#issuecomment-6102817157)

- [x] **Functionality scope.** Paper now agrees with the README: Amazon supports
  both stages; MovieLens supports tokenizer training only. Stale decoder config
  removed.
- [x] **Community influence response drafted.** Public evidence and proposed
  maintenance follow-through are collected in the response and triage documents.
- [x] **Community influence facts supplied.** The response now includes the
  author-confirmed issue #24 example, verified fix/reporter confirmation, and
  the sole-maintainer plan.
- [ ] **Community influence response posted.** The response remains a draft.

## @nehak2018

[Full review](https://github.com/openjournals/joss-reviews/issues/11241#issuecomment-6112917518)

- [x] **Functionality scope.** Qualified Amazon/MovieLens claims and removed the
  unusable MovieLens decoder config.
- [x] **Scope/significance clarification drafted.** Response identifies the
  intended research workflow and cites the existing independent reuse evidence.
- [x] **Insertion-spike evidence checked.** Compiler-dump history verified.
- [x] **Development gap explained in the draft.** The author confirmed that no
  project work, including private work, occurred during the seven-month gap.
- [x] **Accessible Summary.** Added a plain-language semantic-ID explanation.
- [x] **Windows setup instructions.** Added PowerShell and Command Prompt
  activation commands. Windows execution has not been retested locally.
- [ ] **Final release/archive synchronization.** Existing archive references are
  corrected; final revision release and version-specific DOI remain pending.

## Shared publication and verification steps

- [x] Current local regression suite in the rqvae conda environment: **42 tests
  passed**, **91% coverage** over the measured source-module groups. The earlier
  29-case suite and its 92% result remain recorded as historical validation.
- [x] README command families checked on real Beauty, ML1M and ML32M data with
  explicit short-run/encoder overrides; source-tree command forms, tokenizer
  resume, checkpoint loads and full Beauty ranking evaluation also passed.
  [Command matrix and limitations](readme-command-validation.md).
- [x] Response draft uses one paragraph per reviewer, starting with their tag,
  in [joss-review-responses.md](joss-review-responses.md). It explicitly identifies
  MiniLM as an optional encoder newly introduced during the Codex-assisted review
  revisions, explains the required tokenizer retraining, and distinguishes its
  functionality checks from validation of the original XXL workflow or quality.
- [ ] Author reviews the code, manuscript, factual statements, and replies.
- [x] Author supplied community-influence, sole-maintainer, and seven-month
  development-pause facts; incorporated without additional commitments.
- [x] Published revision PR #77 and inserted its link in response drafts.
- [x] Remote regression tests passed on Ubuntu/Python 3.10 and 3.12 for commit
  `6d9bc64` (29 cases per job; run `46182933018`). Check the PR for the latest
  head's check status.
- [x] Generated paper proof passed the JOSS PDF workflow. All four pages were
  rendered with Poppler and visually inspected; the reviewed manuscript and
  bibliography match the current source. Final publication metadata is pending.
- [ ] Complete the final release/archive process after security follow-up.
- [ ] Post approved responses and fix/evidence links, then ask reviewers to
  revisit their own outstanding checklist items.
