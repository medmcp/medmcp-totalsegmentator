# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-09

### Added

- Body composition: `measure_body_composition` gives muscle and fat area (cm²) and mean/SD HU on the slice through a vertebral body (L3, L1, T12, ...), says which levels the scan fully covers and which it uses, and writes a CSV (`results/medmcp/totalsegmentator/<the CT's folders>/<stem>_bodycomp.csv`) and a QC overlay beside the CT (`<stem>_desc-bodycomp_dseg.nii.gz` with its `.tsv`), each with a `.json` sidecar. Before, there was no measurement at a vertebral level.
- Tissue types: `segment_anatomy` runs `tissue_types` and `tissue_4_types` with the user's own TotalSegmentator licence and weights placed in `<workspace>/.medmcp-workspace/models/totalsegmentator/` (a folder in the older `.medmcp/models/totalsegmentator/` is still read), on a per-run copy of their config, refuses weights that changed since first use, and otherwise answers `weights_required` with the setup steps. Before, these tasks were refused.
- CT selection: `check_ct_series` labels CT volumes as diagnostic, PET/CT or SPECT/CT attenuation CT, planning CT or derived images from their dcm2niix sidecars, and a `body-composition` skill covers the whole workflow. Before, nothing told these CTs apart.
- Body composition for a cohort: `measure_body_composition_batch` segments and measures many CTs as one background job (a MedMCP job container when the core runs jobs), checks every CT first, writes one table with a row per CT, level and tissue plus a QC picture per CT (by default in `results/medmcp/totalsegmentator/<cases table>_bodycomp-batch/`, with sidecars; segmentations beside each CT; job records in `.medmcp-workspace/totalsegmentator/jobs/`), and continues where it stopped; `body_composition_batch_status` and `stop_body_composition_batch` follow it. Before, every CT took four segment_anatomy calls and a measurement by hand.

### Fixed

- `segment_anatomy` refuses `speed="fast"` up front for tasks without a fast model (e.g. `vertebrae_body`, `abdominal_muscles`, `trunk_cavities`) and says to use `speed="standard"`. Before, it failed with a TotalSegmentator traceback.
- `measure_body_composition` treats muscle labels that are listed but empty (a segmentation run with a `structures` subset) as not passed and says so. Before, it reported 0 cm² muscle.

## [0.1.0] - 2026-12-09

First cut of `medmcp-totalsegmentator` — the whole-body anatomy stack for MedMCP. An
MCP server exposing TotalSegmentator's CT and MR segmentation as tools an agent calls
by name. All model weights are baked into the container image, so every tool runs with
networking denied.

**Not licensed for clinical use.** TotalSegmentator is not a medical device.

### Changed

- `segment_anatomy` follows MedMCP's file convention (`_outputs.py`, copied from
  medmcp-template). What it produces is unchanged; names and places are new. The
  method is `desc-totalseg` for `total` and `desc-totalseg<task>` for every other task
  (`desc-totalseglivervessels`), so two tasks on one image no longer overwrite each
  other. Every output gets a `.json` sidecar (sources, tool, settings), and the result
  also returns `mask_paths` and `sidecar_paths`. An `output_dir` the user gives still
  takes everything, with the new names inside.

  | Output (input `data/case01/ct.nii.gz`, task `total`) | Before | After |
  |---|---|---|
  | Label map | `ct_dseg.nii.gz` beside the input | `ct_desc-totalseg_dseg.nii.gz` beside the input |
  | Label table | `ct_labels.csv` (`label`, `structure`) | `ct_desc-totalseg_dseg.tsv` (`index`, `name`) |
  | One mask per structure | folder `ct_seg/` | folder `ct_desc-totalseg/` (same file names inside) |
  | Volume CSV | `ct_volumes.csv` beside the input | `results/medmcp/totalsegmentator/data/case01/ct_desc-totalseg_volumes.csv` (under the input's folders, so cases sharing a file name do not collide) |
  | Sidecars | none | `ct_desc-totalseg_dseg.json`, `ct_desc-totalseg.json`, `ct_desc-totalseg_volumes.json` |

### Added

- Releases: a version tag publishes the image as `:X.Y.Z`, `:X.Y` and `:latest`, signed, with a GitHub Release, and the stack reports its own version to MedMCP. Before, it reported the mcp library's version.
- Every tool declares its effect (read-only, writes new files, destructive) for MedMCP's approval card.
- `segment_anatomy` — segments anatomical structures on a CT or MR volume across 31
  tasks, from the 117-structure whole-body `total` model to focused models for
  vertebrae, liver segments, lung nodules, head and neck anatomy, and teeth. Writes a
  single multilabel `*_dseg.nii.gz` by default — one file the workspace viewer renders
  directly as a labelled overlay — plus a label→structure CSV and a per-structure
  volume CSV in mm³. `separate_masks=True` gives one binary mask per structure instead.
- `find_structures`, `list_segmentation_tasks` and `list_task_structures` — pure data
  lookups (no GPU, no model load) that let the agent resolve anatomy to a task before
  running anything. Picking the wrong task is the easiest way to get a confident,
  meaningless answer, so "segment the liver" resolves to a concrete task first.
- Shared device convention: `device="auto"` (the default) resolves to cuda > mps > cpu,
  and the resolved device is reported back, so an `auto` → CPU fallback is never silent.
  A CPU run also warns about runtime, which changes by an order of magnitude.
- Deterministic modality check: the input's intensity range is sniffed for Hounsfield
  units and a mismatch with the task's modality comes back as a warning. Running a CT
  task on an MR scan otherwise produces a plausible-looking, meaningless result. It
  warns and never blocks — the header cannot actually confirm modality.
- Resolution and field of view in the result: `resolution_mm` (1.5 / 3 / 6 mm for the
  whole-body tasks at `standard` / `fast` / `fastest`) is shown on the report's Model
  line, and `field_of_view_mm` is read from the header. A `total`/`total_mr` input
  smaller than 150 mm in two axes or 100 mm in any axis (a small-FOV prostate slab, say)
  gets a warning that the result may be less reliable.
- Container image: `Dockerfile` (`FROM medmcp-base`; torch pinned to the cu128 build at
  `2.7.1` so it runs on any host driver >= R570; ~8.8 GiB of weights baked across 42
  datasets), `org.medmcp.stack` label for one-click install. **arm64-clean**: every
  dependency resolves to a pure-Python or linux-aarch64 wheel, so unlike the neuro
  stack nothing compiles from source on aarch64.
- `segment-anatomy` skill covering task selection, modality matching, and volumetry.

### Fixed

- Output names: a source whose name ends in `_` or `-` (dcm2niix's `3000534_.nii.gz`) no longer gives a doubled separator (`3000534__desc-…`); `_outputs.py` from medmcp-template.
- Organs cut off by the edge of the scan were missing from the volume CSV; they are now
  listed with their measured volume, `at_border = true` and a warning that it is a lower bound.
- The arm64 image could not be built at all. TotalSegmentator requires `fury<2`, whose
  newest release caps `vtk` below 9.4 — and vtk only began publishing linux-aarch64
  wheels at 9.5.0, so the arm64 leg failed during dependency install. The cap is now
  lifted by an override; fury and vtk are only used by preview/rendering code that the
  segmentation path never imports. A test walks the lock with environment markers
  evaluated for linux/aarch64 and fails if any package that architecture actually
  needs has no aarch64 wheel and no sdist — checking each package's *latest* release on
  PyPI does not catch this, because a transitive cap can pin an older version.
- The image no longer carries TotalSegmentator's preview-rendering, HTML-reporting and
  radiomics dependencies (vtk, fury, dipy, pyarrow and friends), which the segmentation
  path never imports. Together with the graphics libraries they needed, that takes the
  image from 22.3 GB to 21.5 GB. They cannot be resolved away, because
  TotalSegmentator declares them as hard requirements, so they are removed after
  install; a test blocks them and imports the segmentation chain, so an upstream
  release that starts using one fails CI rather than the image build. matplotlib and
  the DICOM packages stay: nnU-Net's trainer and TotalSegmentator's `nnunet` module
  import them at module scope.
- The image workflow no longer rebuilds on commits that cannot change the image (docs,
  tests), and skips dependency-bump pull requests, which were each spending two full
  multi-gigabyte builds.
- A one-line code change no longer re-downloads all 9.6 GB of weights when building the
  image. The weight-baking layer now depends only on the module that decides which
  weights are needed, rather than on the whole source tree.

### Security

- **Only Apache-2.0 weights are bundled**, so the image stays redistributable under a
  single unambiguous license. Tasks needing a TotalSegmentator license number are
  excluded, as is `brain_aneurysm` (CC BY-NC 4.0, no commercial license available) —
  which upstream does *not* flag in `commercial_models`, so filtering on its own
  `requires_license()` predicate would have pulled a non-commercial model into the
  image. The policy is enforced in one module and asserted by tests, including that
  every bundled weights URL points at the public GitHub release rather than the
  license backend. The container build reads its download list from that same module,
  so the image cannot ship a different set than the tools offer.
- **Upstream telemetry is disabled.** TotalSegmentator POSTs run metadata (platform,
  Python version, CUDA availability, task, license number) to
  `stats.totalsegmentator.com` and offers no environment-variable kill switch. The
  image writes `send_usage_stats: false` at build time and the runner re-asserts it at
  run time for host-native use. `--network none` blocks it in the container, but the
  send is wrapped in `try/except` and fails silently, so the sandbox alone was the
  wrong thing to rely on.
- Segmentation runs in a **subprocess**: TotalSegmentator prints to stdout
  unconditionally, and stdout belongs to the MCP framing. It also keeps torch out of
  the server's import path, so tool discovery answers in ~0.5 s rather than racing the
  agent's start-up budget — a stack that answers too slowly loads with no tools at all.
