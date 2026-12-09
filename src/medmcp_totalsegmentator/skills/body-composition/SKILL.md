---
name: body-composition
description: Workflow for CT body composition (skeletal muscle and fat area and HU at a vertebral level) for a cohort, from picking the diagnostic CT to a table for survival or regression models
---

# CT body composition at a vertebral level

Measures skeletal muscle and fat **area (cm²)** and **attenuation (mean/SD HU)** on one
axial slice through the centre of a vertebral body (or a thin slab around it), the way
opportunistic body-composition studies do. The result is one row per patient for the
statistics stack (e.g. a Cox model with age, sex and stage).

## Steps

1. **Pick the right CT per patient.** Use the diagnostic CT of the time point the
   question asks for (usually the baseline before treatment), not the CT of a PET/CT or
   SPECT/CT study.
   - `explore_dicom` (DICOM stack) lists each study's series. A study that also holds
     PT or NM series is a PET/CT or SPECT/CT study: its CT is for attenuation correction
     (low dose, thick slices, smooth kernel), whatever the CT series is called.
   - Convert the candidate study with `convert_dcm_to_nifti`, then run
     `check_ct_series` on its CT volumes. It labels each one (`diagnostic_candidate`,
     `attenuation_correction_likely`, `radiotherapy_planning_likely`, `derived`,
     `unclear`) from the dcm2niix sidecars and names a `preferred` soft-tissue
     reconstruction.
   - Show the choice per patient and let the user confirm before segmenting. Headers
     can be wrong; never pick silently.
2. **More than a few CTs: one batch.** Write a table with one row per patient
   (`subject_id`, `ct`: the confirmed NIfTI path) and call
   `measure_body_composition_batch(cases_path=..., levels=[...])` (`output_dir` only
   when the user names a folder). It is
   one background job (one approval) that runs steps 3 and 4 for every CT: task `total`
   (all structures), `vertebrae_body`, `body`, and `tissue_types` when the user's weights
   are set up, else the licence-free `abdominal_muscles` (one source for the whole
   batch; `tissue_source` says which). It checks every CT first and lists the ones it
   cannot run under `problems`. Follow it with `body_composition_batch_status(job_id)`;
   `body_composition.csv` in the batch folder (`summary_csv`; by default
   `results/medmcp/totalsegmentator/<table name>_bodycomp-batch/`; one row per
   patient, level and tissue, with `status` and `error`) fills as CTs finish, with a
   `qc.png` per patient. The segmentations and overlays go beside each CT, as the
   single tools put them. Calling it
   again with the same arguments continues; other `levels` or `slab_mm` reuse the
   segmentations. Do not segment and measure CT by CT for a cohort. For one or two CTs,
   or to look at one first, use steps 3 and 4 directly.
3. **Segment.** All from `segment_anatomy`, on the chosen CT:
   - Vertebrae (required): task `total` with
     `structures=["vertebrae_T10", ..., "vertebrae_L4"]` (narrow and fast), plus task
     `vertebrae_body` so the slice is centred on the vertebral body.
   - Tissues, best first: task `tissue_types` (subcutaneous fat, torso fat, skeletal
     muscle). It needs the user's own TotalSegmentator licence: if the result has
     `status="weights_required"` or `"licence_invalid"`, relay the message with its
     numbered steps and stop that branch. Never ask for the licence number.
   - Licence-free alternative: task `abdominal_muscles` (muscle, T4-L4 only) and task
     `body` (trunk outline; fat is then taken by HU threshold), optionally
     `trunk_cavities` (fat inside the abdominal cavity, a visceral-fat approximation).
     Say these are approximations of the tissue model.
4. **Measure** with `measure_body_composition(ct_path, segmentations=[...the
   segmentation_path of each run...], levels=[...])`. Pass the paths the results
   return (the label maps sit beside the CT, each with its `_dseg.tsv`); do not build
   names. It reports per level whether the vertebra is fully in the
   scan (`coverage`), whether the body is cut off at the image edge, and the first
   usable level as `recommended_level` with `level_reason`.
5. **Choose one level for the whole cohort, before looking at outcomes.** L3 is the
   reference level, but a chest CT often stops above it; T12 or L1 is then the usual
   choice. Low-dose screening chest CTs often stop inside T12 too: if T12 is `cut` in
   many patients, offer a thoracic level (`levels=["T8", "T10"]`; the licence-free
   muscle reaches up to T4) and let the user choose. Run the first few patients, look at which levels are `full` across them, fix
   the level, and use the same level, `slab_mm` and HU windows for everyone. Report the
   level and why. Patients where that level is not covered are missing data: say how
   many, do not substitute another level for them.
6. **Check quality.** Open `overlay_path` over the CT in the viewer (or the batch's
   `qc_png`) for a sample of patients (and every flagged one). Relay every warning: a cut vertebra, a body cut at
   the image edge (fat is then a lower bound), approximations, a tilted gantry.
7. **Hand the table to the statistics stack.** Take the rows of the chosen level (the
   batch's `body_composition.csv`, or the `csv_path` rows of single runs under
   `results/medmcp/totalsegmentator/<the CT's folders>/`; one row per patient and
   tissue) into one table with the clinical variables.

## Gotchas

- **HU windows** are the standard ones: muscle -29 to 150 HU, fat -190 to -30 HU
  (`muscle_hu`, `fat_hu`). `area_cm2` counts only voxels in the window;
  `mask_area_cm2` is the segmented area before the window.
- **Contrast phase, kernel, slice thickness and dose change HU.** Contrast raises muscle
  HU; a sharp (lung/bone) kernel and low dose widen the SD. Keep them as covariates or
  restrict the cohort, and say which.
- **Do not mix sources.** Values from `tissue_types` and from the licence-free
  approximations are not interchangeable; use one source for the whole cohort.
- **Indices need height.** Skeletal muscle index = muscle area / height² (cm²/m²). Only
  compute it when the user gives height, and name the formula. Other indices likewise.
- **Statistics are not done here.** This stack measures; tests, models and confidence
  intervals come from the statistics stack.
- These are research measurements, not clinical findings.
