# medmcp-totalsegmentator

Whole-body anatomy segmentation for the [medmcp](https://github.com/medmcp) ecosystem. Exposes an **MCP (Model Context Protocol) server** over stdio that an LLM agent can invoke to segment anatomical structures on CT and MR images, and to measure their volumes. Wraps [TotalSegmentator](https://github.com/wasserth/TotalSegmentator).

<p align="center">
  <a href="https://medmcp.ai"><b>medmcp.ai</b></a> ·
  <a href="https://github.com/medmcp/medmcp">Main repository</a>
</p>

> [!NOTE]
> **This repository is for developers** who build, extend, or run the TotalSegmentator stack from source. **If you just want to use MedMCP, you don't need this repo** — install the MedMCP app and add this stack through the workspace UI (one-click install). See [medmcp.ai](https://medmcp.ai) or the [main repository](https://github.com/medmcp/medmcp) to get started.

> [!WARNING]
> MedMCP and its ecosystem are research software under active development and are
> **not licensed for clinical use**. TotalSegmentator is not a medical device and its
> output is an estimate, not a clinical finding.

---

## Tool inventory

| Tool name | Description | Inputs | Outputs |
|---|---|---|---|
| `segment_anatomy` | Segment anatomical structures on a CT or MR volume | `input_path: Path`, `output_dir: Path?`, `task: str = "total"`, `structures: list[str]?`, `speed: "standard"\|"fast"\|"fastest"`, `device: "auto"\|"cuda"\|"mps"\|"cpu"`, `separate_masks: bool`, `compute_volumes: bool` | A multilabel `<stem>_desc-totalseg_dseg.nii.gz` with its label table `…_dseg.tsv` (or a folder `<stem>_desc-totalseg/` of binary masks), a per-structure volume CSV (mm³), a `.json` sidecar for each, the resolved device, and warnings ([where they go](#where-outputs-go)) |
| `list_segmentation_tasks` | List every available task with its modality and structure count | — | 31 tasks |
| `list_task_structures` | Exact structure names a task produces, in label order | `task: str` | Structure list |
| `find_structures` | Find which tasks produce a named structure | `query: str` | Matching structures → tasks, plus any matches only a non-bundled model could produce |
| `measure_body_composition` | Muscle and fat area (cm²) and mean/SD HU on the slice (or slab) through a vertebral body centre, with a coverage check per level | `ct_path: Path`, `segmentations: list[Path]`, `levels: list[str] = ["L3","L1","T12"]`, `slab_mm: float = 0`, `muscle_hu = [-29,150]`, `fat_hu = [-190,-30]`, `apply_hu_window: bool`, `output_dir: Path?` | Per level: coverage (`full`/`cut`/`not_found`), body cut at the image edge, per tissue area, mean/SD HU and source; the recommended level and why; a CSV under `results/medmcp/totalsegmentator/` and a QC overlay `<stem>_desc-bodycomp_dseg.nii.gz` beside the CT, with sidecars |
| `check_ct_series` | Label CT volumes as diagnostic or as the CT of a PET/CT or SPECT/CT, from their dcm2niix sidecars | `ct_paths: list[Path]` | Per series: verdict, evidence, kernel class, tube current, slice spacing; the preferred series |
| `measure_body_composition_batch` | Body composition for many CTs as one background job: per CT the segmentations `measure_body_composition` needs (`total`, `vertebrae_body`, `body`, and `tissue_types` with the user's weights or else `abdominal_muscles`), then the measurement; continues where it stopped | `output_dir: str?`, `cases_path: str?` (CSV/TSV: subject, CT path) or `cases: list?`, `levels: list[str] = ["L3","L1","T12"]`, `slab_mm: float = 0`, `speed: "standard"\|"fast"`, `device` | `job_id`; per CT the segmentations and the overlay beside the CT, its CSV under `results/`, a `qc.png`; `body_composition.csv` in the batch folder (default `results/medmcp/totalsegmentator/<table>_bodycomp-batch/`) (one row per CT, level and tissue, with status and error) that fills as CTs finish; input problems per CT |
| `body_composition_batch_status` | Progress of a batch (also by the MedMCP job id), from any chat | `job_id: str?` | Done, failed (with reasons), current CT, elapsed and remaining time, the summary CSV |
| `stop_body_composition_batch` | Stop a running batch; finished CTs are kept | `job_id: str` | The status after the stop |

## Where outputs go

`segment_anatomy` follows MedMCP's file convention
([NAMING.md](https://github.com/medmcp/medmcp-template/blob/main/NAMING.md)). For an
input `data/case01/ct.nii.gz` and the default task `total`:

```
<workspace>/
├── data/case01/
│   ├── ct.nii.gz                            the input
│   ├── ct_desc-totalseg_dseg.nii.gz         the label map (default)
│   ├── ct_desc-totalseg_dseg.tsv            its labels: index, name
│   ├── ct_desc-totalseg_dseg.json           what made it
│   ├── ct_desc-totalseg/                    separate_masks=True: one mask per structure,
│   │   ├── liver.nii.gz                       named as TotalSegmentator names them
│   │   └── …
│   └── ct_desc-totalseg.json                what made the folder
└── results/medmcp/totalsegmentator/
    └── data/case01/                         the input's folders, so cases never collide
        ├── ct_desc-totalseg_volumes.csv     volumes in mm³
        └── ct_desc-totalseg_volumes.json
```

Every other task names its outputs `desc-totalseg<task>` (letters and digits only):
`liver_vessels` writes `ct_desc-totalseglivervessels_dseg.nii.gz`, so different tasks
on the same image never replace each other, while re-running one task replaces its own
files. An `output_dir` the user names takes every output, under the same names. A
source folder that cannot be written sends the segmentation to
`results/medmcp/derived/<that folder>` and the result says so.

`measure_body_composition` does the same: its QC overlay is a label map on the CT's
grid and goes beside it (`ct_desc-bodycomp_dseg.nii.gz`, `ct_desc-bodycomp_dseg.tsv`,
`ct_desc-bodycomp_dseg.json`); its table goes to
`results/medmcp/totalsegmentator/data/case01/ct_bodycomp.csv` with `ct_bodycomp.json`.
It reads a label map through the `_dseg.tsv` beside it (or a `_labels.csv` from
before the convention).

`measure_body_composition_batch` puts each CT's segmentations, overlay and CSV in the
same places. Its own files go to a batch folder,
`results/medmcp/totalsegmentator/<cases table name>_bodycomp-batch/` (or the
`output_dir` the user names, which then also takes the segmentations, per CT):
`body_composition.csv` with `body_composition.json`, and per CT `<case_id>/qc.png`
with `qc.json` and the case record `case.json`. Its job records are workspace state, in
`<workspace>/.medmcp-workspace/totalsegmentator/jobs/`.

## Available tasks

`segment_anatomy` takes a `task`. `total` and `total_mr` are the general whole-body
models; the rest are focused models covering anatomy the whole-body models omit, or
segmenting it more accurately. Ask the agent for a structure by name and it will pick
the task for you (`find_structures`).

| Task | Modality | Structures | Segments |
|---|---|---|---|
| **Whole body** | | | |
| `total` | CT | 117 | Every major organ, bone, muscle and vessel in one pass — the default |
| `total_mr` | MR | 50 | The whole-body model for MR images |
| `body` | CT | 2 | Body outline: trunk, extremities, skin |
| `body_mr` | MR | 2 | Body outline for MR images |
| **Spine** | | | |
| `vertebrae_body` | CT | 2 | Vertebral bodies without the arch, plus intervertebral discs |
| `vertebrae_pp` | CT | 24 | Individually labelled vertebrae C1–L5; fewer errors than the `total` vertebrae |
| `vertebrae_pp_refined` | CT | 24 | As `vertebrae_pp`, with sharper borders; slower |
| `vertebrae_mr` | MR | 25 | Individually labelled vertebrae and sacrum on MR |
| **Chest** | | | |
| `lung_vessels` | CT | 4 | Pulmonary arteries, veins, airways and airway walls |
| `lung_vessels_LEGACY` | CT | 2 | Previous lung vessel model (vessels, trachea/bronchia) |
| `lung_nodules` | CT | 2 | Lung and lung nodules |
| `pleural_pericard_effusion` | CT | 3 | Pleural and pericardial effusion |
| `trunk_cavities` | CT | 4 | Abdominal and thoracic cavity, pericardium, mediastinum |
| `breasts` | CT | 1 | Breast tissue |
| **Abdomen** | | | |
| `liver_segments` | CT | 8 | The eight Couinaud liver segments |
| `liver_segments_mr` | MR | 8 | Couinaud liver segments on MR |
| `liver_vessels` | CT | 2 | Liver vessels and liver tumour |
| `liver_lesions` | CT | 1 | Liver lesions |
| `liver_lesions_mr` | MR | 1 | Liver lesions on MR |
| `kidney_cysts` | CT | 2 | Kidney cysts; more accurate than the ones inside `total` |
| `abdominal_muscles` | CT | 22 | Abdominal and trunk muscle groups (T4–L4 only) |
| **Head & neck** | | | |
| `head_glands_cavities` | CT | 19 | Eyes, lenses, optic nerves, salivary glands, pharynx, nasal cavity |
| `head_muscles` | CT | 11 | Masticatory muscles, tongue, digastric |
| `headneck_bones_vessels` | CT | 12 | Larynx, hyoid, cartilage, carotid arteries, jugular veins |
| `headneck_muscles` | CT | 23 | Neck and shoulder-girdle muscles |
| `craniofacial_structures` | CT | 7 | Mandible, skull, sinuses, upper and lower teeth |
| `teeth` | CT | 77 | Individual teeth by FDI number, jawbones, canals, implants, crowns |
| `oculomotor_muscles` | CT | 19 | Extraocular muscles, eyeballs, optic nerves, skull |
| `cerebral_bleed` | CT | 1 | Intracerebral haemorrhage |
| `ventricle_parts` | CT | 12 | Ventricle subdivisions (horns, body, trigone) |
| **Other** | | | |
| `hip_implant` | CT | 1 | Hip implants |

**Not included.** Some TotalSegmentator models need a licence number and are not part
of this stack: body-composition tissue types, brain structures, heart chambers,
coronary arteries, aortic sinuses, appendicular bones, thigh and shoulder muscles, and
face masking (for anonymisation), plus a brain-aneurysm model restricted to
non-commercial use. Ask for one of those structures and the agent will tell you which
model produces it and why it is unavailable here. Licences — free for non-commercial
use — come from [TotalSegmentator](https://backend.totalsegmentator.com/license-academic/).

**Tissue types with your own licence.** `tissue_types` (subcutaneous fat, torso fat,
skeletal muscle) and `tissue_4_types` (plus intermuscular fat) run with your own
TotalSegmentator licence and weights; nothing of them is in the image. Set them up once
on a computer with internet access, then copy the folder into the workspace:

```bash
pip install TotalSegmentator==<the version the tool names>
export TOTALSEG_HOME_DIR=$HOME/medmcp-totalseg      # a new, empty folder
totalseg_set_license -l <your licence number>
totalseg_download_weights -t tissue_types
# copy $HOME/medmcp-totalseg to <workspace>/.medmcp-workspace/models/totalsegmentator/
```

`.medmcp-workspace/` is the workspace's state folder in MedMCP's file convention. A
folder set up earlier in `<workspace>/.medmcp/models/totalsegmentator/` is still read
where it is, as long as the new one does not exist; it is never moved.

Until then `segment_anatomy` answers `status="weights_required"` with these steps. The
licence number stays in that folder's `config.json`, which TotalSegmentator checks
offline; the tools never read or show it. Each run uses a temporary copy of that file, so
upstream's own writes (a run counter, the telemetry switch) never change yours.

The checkpoints are Python pickles, which run code when loaded, and upstream publishes no
hashes for these licensed weights. So the first run records the SHA-256 of every file
in the weights folder in `medmcp-weights.sha256.json` next to `config.json` (trust on
first use: you vouch for what you copied in). Later runs refuse to start
(`status="weights_changed"`) if any file changed. If you replace the weights on purpose,
delete that file. Without the tissue model,
`measure_body_composition` uses licence-free approximations (muscle from
`abdominal_muscles`, fat by HU threshold in the `body` trunk mask) and labels them.

## Skill inventory

Skills are SKILL.md files the agent loads on demand to follow multi-step workflows. They are bundled under `src/medmcp_totalsegmentator/skills/` and discovered automatically via `server_config()`.

| Skill name | Description |
|---|---|
| `segment-anatomy` | Workflow for anatomy segmentation and structure volumetry. Covers resolving a named structure to a task before running anything (several tasks segment the same anatomy at different scope), matching CT/MR modality, narrowing a whole-body run with `structures`, and reading a volume out of the CSV in mm³. |
| `body-composition` | Muscle and fat area and HU at a vertebral level for a cohort: picking the diagnostic CT rather than a PET/CT attenuation CT, segmenting vertebrae and tissues (with or without the licensed tissue model), fixing one level for all patients, quality checks, and the table for the statistics stack. |

---

### Bundled tools

| Tool / weights | Used by | Source | License |
|---|---|---|---|
| TotalSegmentator | `segment_anatomy` | [upstream](https://github.com/wasserth/TotalSegmentator), weights baked into the image | [Apache-2.0](https://github.com/wasserth/TotalSegmentator/blob/master/LICENSE) |
| nnU-Net | segmentation engine | [upstream](https://github.com/MIC-DKFZ/nnUNet), dependency | [Apache-2.0](https://github.com/MIC-DKFZ/nnUNet/blob/master/LICENSE) |

### Citation

Results produced with this stack should cite the underlying work, not this package:

- **TotalSegmentator** — Wasserthal J, et al. TotalSegmentator: Robust Segmentation of
  104 Anatomic Structures in CT Images. *Radiology: Artificial Intelligence* 5(5)
  (2023). [doi:10.1148/ryai.230024](https://doi.org/10.1148/ryai.230024)
- **TotalSegmentator MRI** (for `*_mr` tasks) — D'Antonoli TA, et al. *Radiology*
  314(2) (2025). [doi:10.1148/radiol.241613](https://doi.org/10.1148/radiol.241613)
- **nnU-Net** — Isensee F, et al. *Nature Methods* 18:203-211 (2021).
  [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z)

Individual tasks carry further citation requirements for the datasets they derive
from; see the upstream README's task list.

Full third-party attribution belongs in [`NOTICE`](NOTICE).

### Hardware requirements

- `segment_anatomy`: CUDA GPU recommended. A whole-body CT at `speed="standard"`
  (1.5 mm) is roughly a minute on a modern GPU; on CPU it runs into many minutes, so
  prefer `speed="fast"` or a `structures` subset there. The tool reports the resolved
  device and warns when it falls back to CPU.
- Disk: the image is large — about 21.5 GB, most of it the CUDA/PyTorch stack and
  ~9.8 GB of model weights. It carries only what segmentation needs: TotalSegmentator's
  preview-rendering, HTML-reporting and radiomics dependencies are not installed.
- The discovery tools (`list_*`, `find_structures`) are pure data lookups — no GPU, no
  model load.
- **Runs fully offline.** Every bundled model is baked into the image, nothing is
  downloaded at run time, and TotalSegmentator's usage reporting is switched off. The
  licensed tissue models are read from the workspace, never fetched.

---

## Development

### Develop in the dev container (recommended)

This repo ships a dev container (`.devcontainer/`) with the full toolchain
(Python 3.12 + uv, `just`, git, Docker CLI). It derives from the shared
`medmcp-base` image, so build that once from the core repo first (`just docker-base`
in a `medmcp` checkout). Then open the repo with the **Dev Container** action in
PyCharm (2024.2+) or **Reopen in Container** in VS Code — `uv sync` runs on first
start. See the core repo's [CONTRIBUTING](https://github.com/medmcp/medmcp/blob/main/CONTRIBUTING.md)
for IDE specifics.

### Local install (alternative)

```bash
just setup     # install uv, sync dev environment, register pre-commit hooks
just check     # lint + format-check + typecheck + tests
just fix       # auto-fix lint and format
```

For local agent use, install the stack into its own uv tool environment:

```bash
uv tool install --editable .
```

The package registers itself via the `[medmcp.stacks]` entry point. The local
agent autodiscovers it on the next session — no manual config needed.

### Container image (deployment)

```bash
just docker-build           # build the stack image (FROM medmcp-base)
```

It is a stdio MCP server. The medmcp **core** launches it on demand via a
`stacks.d/<your-package>.toml` manifest (`docker run -i …`; GPU stacks add
`--device nvidia.com/gpu=all`, CDI), so deployment nodes need no host Python
install. Build both architectures — the core refuses to install a foreign-arch
image rather than failing later with "exec format error". Pin any GPU/CUDA build
in `pyproject.toml` against the fleet driver floor (CUDA 12.8 / driver R570).

### Staying in sync with the template

Files shared with [medmcp-totalsegmentator](https://github.com/medmcp/medmcp-totalsegmentator) are
listed in `scripts/shared-files.txt`. The **Template drift** workflow reports when
one of them diverges; `./scripts/sync-from-template.sh` pulls them back. A change
that belongs in every stack goes in the template, not here.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: fork, `just setup`, `just check`, open a PR against `main`.

### Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://pfriedri.github.io"><img src="https://avatars.githubusercontent.com/u/101359393?v=4?s=100" width="100px;" alt="Paul Friedrich"/><br /><sub><b>Paul Friedrich</b></sub></a><br /><a href="https://github.com/medmcp/medmcp-totalsegmentator/commits?author=pfriedri" title="Code">💻</a> <a href="https://github.com/medmcp/medmcp-totalsegmentator/commits?author=pfriedri" title="Documentation">📖</a> <a href="https://github.com/medmcp/medmcp-totalsegmentator/pulls?q=is%3Apr+reviewed-by%3Apfriedri" title="Reviewed Pull Requests">👀</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://allcontributors.org) specification — contributions of any kind are welcome!

## License

[Apache 2.0](LICENSE). Third-party tools, model weights, and templates bundled by
this stack retain their own licenses and are attributed in [`NOTICE`](NOTICE).
