# Overleaf Venue Reorganization Design

## Goal

Reorganize `/Users/miaoyidi/Desktop/partition/overleaf/spatio-temporal-batching` so the active paper remains easy to compile in Overleaf, venue-specific variants are easy to find, and old drafts, notes, presentations, and supporting materials are preserved without deletion.

## Constraints

- Do not delete content.
- Preserve the active Overleaf compile path for `main.tex`.
- Keep the active manuscript root simple for collaborators.
- Use Git-visible moves so the reorganization can be reviewed.
- Do not silently change manuscript content except for relative paths required to make moved venue variants compile.
- Keep meeting notes carefully separated into active, review-related, and archived material.

## Target Structure

The project root remains the active Transportation Science/TRSC manuscript:

```text
main.tex
sections/
figures/
ref.bib
informs*.cls
informs*.bst
informs_Logo.*
endnotes.sty
README.md
```

Venue-specific variants move under `venues/`:

```text
venues/
  trb-cav/
  msom-abstract/
  tsl-abstract/
```

Archived and non-active materials move under `archive/`:

```text
archive/
  old-drafts/
  templates/
  edits/
  experiments-notes/
  presentations/
  commercialization/
  literature/
```

Research notes move under `notes/`:

```text
notes/
  active/
  reviews/
  archive/
```

## Venue Handling

`TR-B/` becomes `venues/trb-cav/`. The TR-B paper should compile from its own venue folder. Figures referenced by `CAV-paper.tex` must exist under `venues/trb-cav/figures/`, including figures currently only present in root `figures/`. Submission snapshots should remain preserved under `venues/trb-cav/submissions/`.

`MSOM_conference/` becomes `venues/msom-abstract/`.

`TSL_conference/` becomes `venues/tsl-abstract/`.

## Meeting Notes Handling

`meetings/notes.tex` becomes `notes/active/research-log.tex`. It remains the broad evolving research notebook.

`meetings/cav_notes.tex` becomes `notes/active/cav-positioning.tex`.

`TR-B/reviews.tex` becomes `notes/reviews/trb-20251130-review.tex`. It includes actual TR-B reviewer comments plus duplicate February meeting notes. The content is preserved as-is, but the root README should note that the February sections overlap with `notes/active/research-log.tex`.

Meeting images and reviewer-list assets move to `notes/archive/meeting-assets/`.

## Documentation

Add a root `README.md` describing:

- `main.tex` as the active compile root.
- The purpose of `venues/`, `notes/`, and `archive/`.
- Local compile commands for `main.tex` and `venues/trb-cav/CAV-paper.tex`.
- The fact that no files were deleted.
- Known caveats, including duplicated historical notes where preserved intentionally.

## Verification

After moving files:

1. Run `latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=/private/tmp/latexcheck-main main.tex` from the project root.
2. Run `latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=/private/tmp/latexcheck-trb CAV-paper.tex` from `venues/trb-cav`.
3. Check both PDFs exist.
4. Check `git status --short` to confirm the reorganization is Git-visible and contains no deletions beyond renames/moves.
