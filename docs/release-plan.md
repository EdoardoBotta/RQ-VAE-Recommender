# Revision release plan

Proposed final version: **1.0.3**. Current working version: **1.0.3.dev0**.
No release tag or archive has been created for these revisions.

## Current metadata

The reviewed tag `v1_0_2` is archived as
[10.5281/zenodo.22200053](https://doi.org/10.5281/zenodo.22200053).
Its immutable snapshot still contains the old 1.0.1 metadata. The working tree
now explicitly distinguishes the unreleased development version from the latest
archived citation. The concept DOI `10.5281/zenodo.22076162` covers all versions.
The old archive must not be edited or described as containing these fixes.

## Finalization after author review

1. Resolve the private security report and review the code, paper, and responses.
   Confirm the final version (1.0.3 is proposed).
2. Obtain the **new version-specific DOI**, preferably reserving it in a new
   version draft in the existing Zenodo record series before tagging. Verify
   that the intended archive workflow will use that draft. Do not combine a
   manual draft with GitHub auto-archiving without checking how they interact.
3. In one final metadata update:
   - Set `pyproject.toml` to version 1.0.3 and its Archive URL to the new DOI.
   - Set `CITATION.cff` to version 1.0.3, the actual release date, and new DOI;
     retain the concept DOI as the all-versions identifier.
   - Update the README archived-version paragraph and BibTeX, `paper.bib`'s
     `botta2026rqvae` entry, the paper's archive sentence, and the Public artifacts
     section in `docs/reproducibility.md` to the same release and DOI.
   - Move the Unreleased changelog notes to `1.0.3 - YYYY-MM-DD` and remove the
     development-only wording. Keep the explanation of v1.0.2's historical error.
   - Update the November 2026 AI disclosure after the author's final review.
4. Build the wheel/source archive and confirm version, included example configs,
   and citation metadata. Run CI, the actual-encoder CPU workflow, and the JOSS
   draft-PDF workflow; inspect the resulting paper proof.
5. Create a new immutable tag and release from that reviewed commit. Publish the
   matching Zenodo version using the chosen archiving workflow. Verify that its
   source, version, DOI, and release date agree; do not move the old tag.
6. Update the JOSS review thread with the final version, DOI, fixes, and validation
   links. Ask the reviewers to recheck their outstanding items. These steps
   publish external artifacts and have not been performed by this local revision.
