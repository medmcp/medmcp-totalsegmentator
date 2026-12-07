---
name: segment-anatomy
description: Workflow for segmenting anatomical structures and measuring their volumes on CT or MR with TotalSegmentator
---

# Anatomy segmentation & volumetry workflow

`segment_anatomy` labels anatomical structures in a CT or MR volume and can write a
per-structure **volume CSV**. The default task `total` covers 117 structures on
whole-body CT; `total_mr` is the 50-structure MR counterpart; around 30 focused tasks
cover anatomy the whole-body models miss or segment less well.

## When to use

- The user wants organs, bones, muscles or vessels labelled on a CT or MR volume.
- The user wants a **volume** or a measurement for a specific structure (liver volume,
  spleen volume, muscle area).
- The user wants a mask to feed another tool (cropping, radiomics, dose planning).

## Steps

1. **Resolve anatomy to a task before running anything.** If the user named a
   structure rather than a task, call `find_structures` first. Several tasks segment
   the same structure at different scope: the liver appears in `total`, but Couinaud
   segments need `liver_segments` and lesions need `liver_lesions`. Picking the
   general model when the user wanted the specific one produces a confident,
   useless answer. `list_segmentation_tasks` shows everything available.
2. **Match the modality.** CT tasks and MR tasks are not interchangeable — a task
   name ending in `_mr` is the MR variant. `segment_anatomy` checks the volume's
   intensity range and returns a `warnings` entry if it looks like the wrong
   modality, but it does **not** block: relay the warning and confirm before
   accepting the result.
3. **Run `segment_anatomy`** with `device="auto"` and the default
   `speed="standard"` (full resolution, 1.5 mm for `total`/`total_mr`); use `"fast"`
   or `"fastest"` only when the user asked for a quick result. Check the resolved
   `device` in the result — if it fell back to `cpu`, say so, because runtime changes
   from about a minute to many minutes. Always say which resolution produced the
   result (`speed`, `resolution_mm`).
4. **Report the requested structure.** When the user asked for a specific volume, read
   the CSV at `volumes_path` and report the matching rows (values in **mm³**). Offer
   the full CSV rather than dumping every row. A row with `at_border = true` is cut off
   by the edge of the scan: say so, and give its volume as a lower bound.

## Narrowing a whole-body run

On `total` / `total_mr` only, pass `structures=[...]` to segment just what was asked
for. It crops the volume to that region first, so it is substantially faster than a
full run — the right default when the user wants one organ. Names must match the
task's spelling exactly (`kidney_left`, not "left kidney"); `list_task_structures`
gives the exact list. On any other task `structures` is rejected: those tasks are
already specific.

## Gotchas

- **DICOM input needs converting first.** These tools take NIfTI. If the user points
  at a DICOM series, convert it with the DICOM stack before segmenting.
- **`speed` trades away small structures.** `"fast"` (3 mm) and `"fastest"` (6 mm) are
  for triage and for CPU runs. Anything small — adrenal glands, vessels, nodules —
  needs `"standard"`. Never quote a volume measured at `"fastest"` as a real number
  without saying which resolution produced it.
- **Output is one multilabel volume by default** (`<stem>_desc-totalseg_dseg.nii.gz`
  beside the input), which the workspace viewer renders directly as a labelled
  overlay — offer to open it. The label index → name table is the `_dseg.tsv` at
  `labels_path` (columns `index`, `name`). Only pass `separate_masks=True` when a
  downstream tool actually needs one file per structure: the masks then go into the
  folder `<stem>_desc-totalseg/` beside the input, under TotalSegmentator's names
  (`liver.nii.gz`), listed in `mask_paths`.
- **Use the paths the result returns.** The volume CSV is under
  `results/medmcp/totalsegmentator/<the input's folders>/`, not beside the input
  (`data/case01/ct.nii.gz` → `…/totalsegmentator/data/case01/ct_desc-totalseg_volumes.csv`); tasks other than `total`
  name their files `desc-totalseg<task>` (`…_desc-totalseglivervessels_dseg.nii.gz`).
  Pass `segmentation_path`, `labels_path` and `volumes_path` on as given instead of
  building a name. Only pass `output_dir` when the user named a folder.
- **Comparing volumes across subjects** — raw mm³ scales with body size. For cohort
  comparisons normalise (e.g. by height, or by a reference structure) and say which
  normalisation you used.
- **Some structures need a license and are not installed.** `find_structures` reports
  those under `unavailable` with the reason (brain structures, coronary arteries, face
  masking, and the non-commercial aneurysm model). Relay that verbatim — do not
  substitute a different task and present it as the thing that was asked for.
- **Tissue types (`tissue_types`, `tissue_4_types`) run with the user's own licence.**
  The weights are not in the image; the user places them in the workspace once. Until
  then `segment_anatomy` answers `status="weights_required"` with numbered setup steps:
  relay them as given. Never ask for the licence number. The first run records the
  weights' SHA-256 in the user's folder; if they change later the run is refused with
  `status="weights_changed"`: relay the message (the user deletes the marker file only
  if they replaced the weights themselves). For muscle and fat
  measurements at a vertebral level, see the `body-composition` skill.
- **Small field of view.** The whole-body models expect a body scan. For an image
  smaller than 150 mm in two axes or 100 mm in any (`field_of_view_mm`; e.g. an 86 mm
  prostate T2 slab) the result carries a warning: relay it, and when the volume
  differs from a reference, name the small field of view as a likely reason.
- **These are estimates, not clinical findings.** TotalSegmentator is not a medical
  device. Present output as a research measurement, and never as a diagnosis.
