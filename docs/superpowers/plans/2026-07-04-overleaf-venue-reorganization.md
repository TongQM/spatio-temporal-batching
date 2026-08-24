# Overleaf Venue Reorganization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorganize the Overleaf project into active root manuscript files, venue-specific folders, curated notes, and archives without deleting anything.

**Architecture:** Keep the active `main.tex` manuscript at the project root to preserve Overleaf usability. Move venue variants into `venues/`, long-lived notes into `notes/`, and old/supporting materials into `archive/`, then document the map in a root README.

**Tech Stack:** Git, LaTeX, `latexmk`, BibTeX, shell file operations.

---

### Task 1: Prepare Target Directories

**Files:**
- Create directories under `/Users/miaoyidi/Desktop/partition/overleaf/spatio-temporal-batching`

- [ ] **Step 1: Create target directories**

Run:

```bash
mkdir -p venues notes/active notes/reviews notes/archive/meeting-assets archive/old-drafts archive/templates archive/edits archive/experiments-notes archive/presentations archive/commercialization archive/literature
```

Expected: command exits `0`.

- [ ] **Step 2: Check project is clean before moving**

Run:

```bash
git status --short
```

Expected: no output.

### Task 2: Move Venue Variants

**Files:**
- Move: `TR-B/` to `venues/trb-cav/`
- Move: `MSOM_conference/` to `venues/msom-abstract/`
- Move: `TSL_conference/` to `venues/tsl-abstract/`

- [ ] **Step 1: Move venue folders**

Run:

```bash
git mv TR-B venues/trb-cav
git mv MSOM_conference venues/msom-abstract
git mv TSL_conference venues/tsl-abstract
```

Expected: commands exit `0`.

- [ ] **Step 2: Preserve TR-B compile assets**

Copy root-level figures referenced by `venues/trb-cav/CAV-paper.tex` into `venues/trb-cav/figures/` when they are missing there.

Required files:

```text
figures/routes_partition.jpg
figures/original_partition_with_depot.pdf
figures/ridership_8am.pdf
figures/ridership_5pm.pdf
figures/ridership_wednesday.pdf
figures/ridership_saturday.pdf
figures/total_ridership_by_district_bar.pdf
figures/total_ridership_by_district_pie.pdf
figures/odd_map.pdf
figures/partitions_before_after_20251122_031128.pdf
figures/averaged_scalability_comparison.pdf
figures/accuracy_vs_time_pareto.pdf
```

Expected: each listed basename exists in `venues/trb-cav/figures/`.

### Task 3: Move Notes

**Files:**
- Move: `meetings/notes.tex` to `notes/active/research-log.tex`
- Move: `meetings/cav_notes.tex` to `notes/active/cav-positioning.tex`
- Move: `venues/trb-cav/reviews.tex` to `notes/reviews/trb-20251130-review.tex`
- Move: meeting images and misc reviewer assets to `notes/archive/meeting-assets/`

- [ ] **Step 1: Move active notes**

Run:

```bash
git mv meetings/notes.tex notes/active/research-log.tex
git mv meetings/cav_notes.tex notes/active/cav-positioning.tex
```

Expected: commands exit `0`.

- [ ] **Step 2: Move TR-B review notes**

Run:

```bash
git mv venues/trb-cav/reviews.tex notes/reviews/trb-20251130-review.tex
```

Expected: command exits `0`.

- [ ] **Step 3: Move meeting assets**

Run:

```bash
git mv meetings/20251020-1.jpeg notes/archive/meeting-assets/20251020-1.jpeg
git mv meetings/20251020-2.jpeg notes/archive/meeting-assets/20251020-2.jpeg
git mv meetings/misc notes/archive/meeting-assets/misc
```

Expected: commands exit `0`.

### Task 4: Move Archives

**Files:**
- Move old drafts, templates, edit PDFs, experiments notes, presentations, commercialization documents, and literature.

- [ ] **Step 1: Move old drafts**

Run:

```bash
git mv Heinz1stPaper.tex archive/old-drafts/Heinz1stPaper.tex
git mv before_restructring09.25.tex archive/old-drafts/before_restructring09.25.tex
git mv prevversion.tex archive/old-drafts/prevversion.tex
```

Expected: commands exit `0`.

- [ ] **Step 2: Move templates**

Run:

```bash
git mv Operations-Research-template.tex archive/templates/Operations-Research-template.tex
git mv INFORMS-Style-Instructions-2016-02-22.pdf archive/templates/INFORMS-Style-Instructions-2016-02-22.pdf
```

Expected: commands exit `0`.

- [ ] **Step 3: Move support archives**

Run:

```bash
git mv edits archive/edits
git mv experiments archive/experiments-notes
git mv presentation archive/presentations/presentation
git mv slides archive/presentations/slides
git mv Commercialization archive/commercialization
git mv literature archive/literature
```

Expected: commands exit `0`.

### Task 5: Add Root README

**Files:**
- Create: `/Users/miaoyidi/Desktop/partition/overleaf/spatio-temporal-batching/README.md`

- [ ] **Step 1: Create README**

Add a README describing the active root, folder map, compile commands, and note that no content was deleted.

- [ ] **Step 2: Review README for stale paths**

Run:

```bash
rg -n "TR-B|MSOM_conference|TSL_conference|meetings/" README.md
```

Expected: references only appear when explaining historical locations or moved paths.

### Task 6: Verify Compiles

**Files:**
- Build output in `/private/tmp/latexcheck-main`
- Build output in `/private/tmp/latexcheck-trb`

- [ ] **Step 1: Compile active root manuscript**

Run from project root:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=/private/tmp/latexcheck-main main.tex
```

Expected: exits `0`, writes `/private/tmp/latexcheck-main/main.pdf`.

- [ ] **Step 2: Compile TR-B venue manuscript**

Run from `venues/trb-cav`:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=/private/tmp/latexcheck-trb CAV-paper.tex
```

Expected: exits `0`, writes `/private/tmp/latexcheck-trb/CAV-paper.pdf`.

- [ ] **Step 3: Inspect Git status**

Run from project root:

```bash
git status --short
```

Expected: moved files and new files are visible; no unexpected untracked build artifacts in the project.
