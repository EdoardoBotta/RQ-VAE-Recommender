# Draft JOSS reviewer responses

Author review required. These responses have not been posted to the JOSS
thread. The revision is published in PR #77. Complete the marked personal
history and maintenance sections before posting. Do not include the private
security report in public responses.

Review thread: https://github.com/openjournals/joss-reviews/issues/11241

Progress is tracked by reviewer in
[the revision checklist](joss-review-checklist.md).

## Inputs needed from the author

1. **Development gaps:** a short, accurate explanation of the quiet periods;
   whether any work happened outside the public repository; approximate dates
   and nature of that work, if applicable. Do not imply private work if there
   was none. No personal detail beyond what you wish to disclose is needed.
2. **Community influence and maintenance:** confirm the examples below, add
   other examples you remember, and confirm a sustainable issue/PR triage
   cadence. Existing support documentation promises best-effort help, with no
   response-time guarantee. A numerical service-level promise is unnecessary.
3. **Private security report:** provide the report privately with any credentials
   removed. The reporting channel is enabled, but the emailed finding cannot
   be declared resolved without its reproduction details and verification.
4. **Final release:** review/approve the revision and proposed release 1.0.3.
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

On community involvement, there is a concrete external code contribution in
PR #27: the empty-cluster K-means correction was merged in commit `6fa2b6f`.
External reports also identify important interfaces to support: #35 concerns
sequence handling, #58 concerns semantic-ID stability, and #46 concerns ID
collisions. The repository now has regression checks for sequence handling and
documentation on ID reproducibility and collision disambiguation. The current
revisions also clarify the MovieLens limitation raised in #43. I distinguish
these examples of external engagement from a claim of multiple core maintainers.

[AUTHOR: Confirm the community examples and add any further direct influence
you can substantiate. Confirm the maintenance approach below before posting.]

My proposed maintenance approach is best-effort triage prioritizing correctness,
reproducibility, and runnable examples, with explicit status/disposition for
older PRs rather than leaving their scope unclear. PRs #26 and #45 need individual
follow-through: #26's specific codebook-loss concern appears covered by the
present implementation, while #45 needs a scoped rebase against the changed
data interfaces. I am not treating either PR as merged by this revision.
`docs/community-triage.md` records the assessment and proposed replies for those
PRs and the seven unanswered issues identified in the review. Those replies
still require author review and posting.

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
The community examples and proposed maintenance approach are included in my
reply to @aishukamal. [AUTHOR: Confirm that approach and complete the pending
issue/PR responses before describing the tracker follow-through as completed.]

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

[AUTHOR: Add 2–4 factual sentences explaining the periods without public
commits, including whether there was private work or simply a pause. This
information cannot be inferred reliably from the commit graph.]

For scope and significance, the intended contribution is a compact, inspectable
training workflow for semantic-ID recommendation research. The paper's existing
QuaSID reuse example, public checkpoint, and comparison with GRID and GenRec
remain the supporting evidence. The revised workflow description distinguishes
that research use from the currently unsupported MovieLens retrieval stage.

## Final follow-through before requesting completed checklists

- Review the changes published in PR #77 and its validation results.
- Complete the author's personal-history and maintenance statements.
- Assess and verify the private security finding, coordinating privately.
- Complete the final release/archive process in `docs/release-plan.md`.
- Run the revised paper-PDF workflow and inspect the proof.
- Run remote CI and optionally the manually dispatched CPU verification workflow.
- Post the reviewed responses; link #72–#76 to fixes and evidence. Keep each
  issue open until its required work is actually complete.
- Ask reviewers to rerun the documented checks and revisit their own checklists.
