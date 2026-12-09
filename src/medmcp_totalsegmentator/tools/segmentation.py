"""Whole-body anatomy segmentation on CT and MR volumes using TotalSegmentator.

The Apache-2.0 tasks run from weights baked into the container image; the license
policy and the reasons behind it live in :mod:`_catalog`. The licence-gated tissue
tasks run only from the user's own licence and weights in the workspace
(:mod:`_user_weights`). Either way a call never reaches the network.

Outputs follow MedMCP's file convention (``_outputs``, NAMING.md in medmcp-template):
the segmentation is an image derived from the input and goes beside it, the volume
CSV is a table and goes to ``results/medmcp/totalsegmentator/<the input's folders>/``,
and every output gets
a ``.json`` sidecar saying what made it.
"""

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

from medmcp_totalsegmentator import _outputs
from medmcp_totalsegmentator.tools import _catalog, _user_weights
from medmcp_totalsegmentator.tools._ts import (
    WHOLE_BODY_RESOLUTION_MM,
    Device,
    Speed,
    cuda_unavailable_note,
    field_of_view_mm,
    modality_warning,
    resolve_device,
    small_fov_warning,
    to_totalseg_device,
)

# Tail of the subprocess's stderr quoted back when a run fails. Enough to carry a
# torch OOM or an nnU-Net trace; short enough not to flood the chat.
_ERROR_TAIL_LINES: int = 25

# Only the whole-body "total" models support restricting the run to a subset of
# structures; upstream raises for anything else, so we check first and say why.
_ROI_SUBSET_TASKS: tuple[str, ...] = ("total", "total_mr")

#: The stack's short name in result paths and sidecars (``results/medmcp/<stack>/``).
STACK: str = "totalsegmentator"
#: The ``desc-`` value of the default whole-body CT task; other tasks append their name.
_DESC: str = "totalseg"


class SegmentationResult(TypedDict):
    """A completed segmentation run."""

    status: Literal["ok"]
    task: str
    modality: str
    input_path: str
    segmentation_path: str
    output_kind: Literal["multilabel", "separate_masks"]
    labels_path: str | None
    volumes_path: str | None
    mask_paths: list[str]
    sidecar_paths: list[str]
    num_structures: int
    structures: list[str]
    device: str
    speed: str
    resolution_mm: float | None
    field_of_view_mm: list[float] | None
    warnings: list[str]
    _render: str


def _validate_structures(task: str, structures: list[str]) -> list[str]:
    """Check a requested structure subset against the task, returning it unchanged.

    Raises:
        ValueError: if the task cannot restrict its output, or a name is not one of
            the structures it produces.
    """
    if task not in _ROI_SUBSET_TASKS:
        raise ValueError(
            f"'structures' only works with the whole-body tasks "
            f"({', '.join(_ROI_SUBSET_TASKS)}), not {task!r}. Task {task!r} is already "
            "specific -- run it without 'structures' and read the labels it produces."
        )
    known = set(_catalog.structures_for(task))
    unknown = [name for name in structures if name not in known]
    if unknown:
        raise ValueError(
            f"Not structures of task {task!r}: {', '.join(unknown)}. Names must match "
            "exactly -- call list_task_structures to see them, or find_structures to "
            "search across tasks."
        )
    return structures


def method_desc(task: str) -> str:
    """The ``desc-`` value of a task's outputs: ``totalseg``, or ``totalseg<task>``.

    The default whole-body CT task ``total`` is ``totalseg``; every other task adds
    its own name, letters and digits only (``liver_vessels`` -> ``totalseglivervessels``,
    ``total_mr`` -> ``totalsegtotalmr``). Different tasks run on the same image would
    otherwise write the same file name and replace each other's label map and label
    table, though they label different structures.
    """
    return _DESC if task == "total" else _outputs.method_value(f"{_DESC}{task}")


def _write_label_table(dseg: Path, task: str) -> Path:
    """Write the ``index``/``name`` table beside a multilabel segmentation (``_dseg.tsv``)."""
    structures = _catalog.structures_for(task)
    return _outputs.write_label_table(dseg, dict(enumerate(structures, start=1)))


def _write_volumes_csv(statistics_path: Path, destination: Path) -> tuple[Path, list[str]] | None:
    """Convert TotalSegmentator's statistics.json into a volumes CSV.

    Upstream records volume in mm^3 and a mean/median intensity per structure. The
    CSV keeps both and drops structures with zero volume, which are simply the
    classes the model did not find in this field of view. ``at_border`` marks a
    structure cut off by the edge of the scan: its volume covers only the part inside.

    Returns:
        The CSV path and the cut-off structures, or ``None`` if the statistics file
        was unreadable.
    """
    try:
        raw: dict[str, Any] = json.loads(statistics_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    rows: list[tuple[str, float, float, bool]] = []
    for name, values in sorted(raw.items()):
        if not isinstance(values, dict):
            continue
        stats = cast(dict[str, Any], values)
        volume = float(stats.get("volume", 0.0))
        if volume > 0.0:
            at_border = bool(stats.get("at_border", False))
            rows.append((name, volume, float(stats.get("intensity", 0.0)), at_border))
    with destination.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["structure", "volume_mm3", "intensity_mean", "at_border"])
        writer.writerows((n, v, i, str(b).lower()) for n, v, i, b in rows)
    return destination, [row[0] for row in rows if row[3]]


def _border_warning(cut: list[str]) -> str:
    """The warning for structures cut off by the edge of the scan."""
    named = ", ".join(cut) if len(cut) <= 5 else f"{len(cut)} structures"
    return (
        f"{named} reach the edge of the scan and are only partly inside it (at_border in "
        "the volume CSV): their volumes are lower bounds, not whole-organ volumes."
    )


def _user_weights_problem(task: str, status: str, message: str) -> dict[str, Any]:
    """The result when a licence-gated task cannot run: nothing was segmented."""
    return {
        "status": status,
        "task": task,
        "segmentation_path": None,
        "message": message,
        "_render": (
            "DISPLAY RULES -- follow exactly:\n"
            f"Nothing was segmented ({status}): task {task!r} runs only with the user's "
            "own TotalSegmentator licence and weights. Tell the user exactly this, keeping "
            "any numbered steps: "
            + message
            + "\nNever ask the user for their licence number and never pass one to a tool.\n"
            "NEXT ACTION: Offer the licence-free alternative while they set it up: "
            "skeletal muscle from task 'abdominal_muscles' (T4-L4) and fat by HU "
            "threshold inside the 'body' task's body_trunc mask, measured with "
            "measure_body_composition. Say these are approximations of the tissue model."
        ),
    }


def segment_anatomy(
    input_path: Path,
    output_dir: Path | None = None,
    task: str = "total",
    structures: list[str] | None = None,
    speed: Speed = "standard",
    device: Device = "auto",
    separate_masks: bool = False,
    compute_volumes: bool = True,
) -> dict[str, Any]:
    """Segment anatomical structures in a CT or MR volume.

    The default task ``total`` labels 117 structures across a whole-body CT (organs,
    bones, muscles, vessels); ``total_mr`` is its 50-structure MR counterpart, and
    around 30 further focused tasks cover things the whole-body models do not
    (per-vertebra bodies, lung nodules, liver segments, head and neck anatomy, teeth).
    Call ``list_segmentation_tasks`` to see them, or ``find_structures`` to look up
    which task produces a particular structure.

    ``tissue_types`` (subcutaneous fat, torso fat, skeletal muscle) and
    ``tissue_4_types`` (plus intermuscular fat) need a TotalSegmentator licence and are
    not bundled. They run from the user's own licence and weights in
    ``<workspace>/.medmcp-workspace/models/totalsegmentator`` (a folder set up earlier
    in ``<workspace>/.medmcp/models/totalsegmentator`` is still read); when those are
    missing the result has ``status="weights_required"`` and step-by-step setup
    instructions, and nothing is segmented. Never ask for, or pass, a licence number.

    By default the result is a **single multilabel volume** -- one file the workspace
    viewer renders directly as a labelled overlay -- plus a table naming each label
    index. Set ``separate_masks=True`` to get one binary mask per structure in a
    folder instead, which is what you want when a downstream tool consumes individual
    masks.

    Where it writes (MedMCP's file convention), for an input
    ``<workspace>/data/case01/ct.nii.gz`` and the task ``total``:

    - beside the input: ``ct_desc-totalseg_dseg.nii.gz`` with its label table
      ``ct_desc-totalseg_dseg.tsv`` (``index``, ``name``), or with
      ``separate_masks=True`` the folder ``ct_desc-totalseg/`` holding
      TotalSegmentator's own mask names (``liver.nii.gz``, ``spleen.nii.gz``, ...);
    - the volume table, under the input's folders so cases never collide:
      ``results/medmcp/totalsegmentator/data/case01/ct_desc-totalseg_volumes.csv``;
    - a ``.json`` sidecar beside each (for the mask folder: ``ct_desc-totalseg.json``).

    Other tasks name their outputs ``desc-totalseg<task>`` (``liver_vessels`` ->
    ``ct_desc-totalseglivervessels_dseg.nii.gz``), so they never replace each other.
    Running the same task again replaces its earlier files.

    Runtime scales with the field of view. On a GPU a whole-body CT takes roughly a
    minute at ``speed="standard"``; on CPU it is far slower, so prefer ``"fast"``
    (3 mm) there. Restricting ``structures`` on a ``total`` task is usually the
    bigger win: it crops the volume to the region of interest first.

    Args:
        input_path: NIfTI volume to segment (``.nii`` or ``.nii.gz``).
        output_dir: A folder the user asked for: every output goes into it as is,
            under the names above. Leave empty for the convention: the segmentation
            beside the input, the volume CSV under ``results/medmcp/totalsegmentator/``.
        task: Which segmentation task to run. Defaults to ``"total"`` (whole-body CT).
        structures: Restrict a ``total``/``total_mr`` run to these structure names
            (exact matches). Speeds the run up considerably. ``None`` segments all.
        speed: ``"standard"`` (1.5 mm, best quality), ``"fast"`` (3 mm) or
            ``"fastest"`` (6 mm, rough). Lower resolution loses small structures; keep
            the default unless the user asked for a quick result.
        device: ``"auto"`` (default), ``"cuda"``, ``"mps"`` or ``"cpu"``.
        separate_masks: Write one binary mask per structure instead of a single
            multilabel volume.
        compute_volumes: Also write a per-structure volume CSV (mm^3) alongside the
            segmentation. Adds a little runtime.

    Returns:
        ``status`` (``ok``; ``weights_required`` or ``licence_invalid`` for a
        licence-gated task that cannot run, with a ``message``), paths to the
        segmentation (``segmentation_path``: the label map, or the mask folder), its
        label table (``labels_path``), the volume CSV (``volumes_path``), the masks in
        the folder (``mask_paths``) and every sidecar written (``sidecar_paths``); the
        structures requested, the resolved device, the model's resolution
        (``resolution_mm`` for the whole-body tasks) and the input's
        ``field_of_view_mm``, and any warnings worth relaying (among them a field of
        view much smaller than a body scan).

    Raises:
        FileNotFoundError: if ``input_path`` does not exist.
        ValueError: if the task is unknown or excluded, or ``structures`` is invalid.
        RuntimeError: if the segmentation itself fails.
    """
    input_path = Path(input_path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input volume not found: {input_path}")

    user_home: Path | None = None
    first_use: str | None = None
    if task in _catalog.USER_LICENCE_TASKS:
        info = _catalog.user_task_info(task)
        try:
            user_home = _user_weights.find_user_weights(task)
            first_use = _user_weights.verify_user_weights(task, user_home)
        except _user_weights.UserWeightsError as exc:
            return _user_weights_problem(task, exc.status, str(exc))
    else:
        info = _catalog.task_info(task)
    requested = _validate_structures(task, structures) if structures else []
    if speed == "fast" and _catalog.fast_unavailable(task):
        raise ValueError(
            f"task {task!r} has no fast (3 mm) model; call again with speed='standard'."
        )

    named_dir = Path(output_dir).expanduser().resolve() if output_dir else None

    resolved = resolve_device(device)
    warnings: list[str] = []
    if first_use:
        warnings.append(first_use)
    if resolved == "cpu":
        note = cuda_unavailable_note()
        if note:
            warnings.append(note)
        if speed == "standard":
            warnings.append(
                "Running at full resolution on CPU can take many minutes per volume. "
                "speed='fast' or a 'structures' subset is much quicker."
            )
    contradiction = modality_warning(input_path, task, info["modality"])
    if contradiction:
        warnings.append(contradiction)
    fov = field_of_view_mm(input_path)
    small_fov = small_fov_warning(fov, task)
    if small_fov:
        warnings.append(small_fov)
    resolution = WHOLE_BODY_RESOLUTION_MM[speed] if task in _ROI_SUBSET_TASKS else None

    desc = method_desc(task)
    multilabel = not separate_masks
    # The segmentation is always gzipped NIfTI, whatever the input's extension.
    output = (
        _outputs.derived_path(
            input_path, desc=desc, suffix="dseg", ext=".nii.gz", output_dir=named_dir
        )
        if multilabel
        else _outputs.derived_set_folder(input_path, desc=desc, output_dir=named_dir)
    )
    if named_dir is None and output.parent != input_path.parent:
        warnings.append(
            f"The input's folder ({input_path.parent}) cannot be written, so the "
            f"segmentation went to {output.parent} instead."
        )

    with tempfile.TemporaryDirectory(prefix="medmcp_totalseg_") as scratch:
        scratch_dir = Path(scratch)
        statistics_path = scratch_dir / "statistics.json" if compute_volumes else None
        request = {
            "input_path": str(input_path),
            "output": str(output),
            "task": task,
            "multilabel": multilabel,
            "fast": speed == "fast",
            "fastest": speed == "fastest",
            "device": to_totalseg_device(resolved),
            "roi_subset": requested or None,
            "statistics_path": str(statistics_path) if statistics_path else None,
            "totalseg_home": str(user_home) if user_home else None,
        }
        request_file = scratch_dir / "request.json"
        result_file = scratch_dir / "result.json"
        request_file.write_text(json.dumps(request))

        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "medmcp_totalsegmentator.tools._run_totalseg",
                str(request_file),
                str(result_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0 or not result_file.exists():
            if output.is_dir() and not any(output.iterdir()):
                output.rmdir()  # the mask folder made for this run, left empty
            tail = "\n".join(completed.stderr.strip().splitlines()[-_ERROR_TAIL_LINES:])
            # Upstream quotes a rejected licence number back; it never reaches the chat.
            tail = _user_weights.redact_licence(tail)
            if user_home is not None and _user_weights.is_licence_failure(completed.stderr):
                return _user_weights_problem(
                    task,
                    "licence_invalid",
                    "TotalSegmentator did not accept the licence in "
                    f"{user_home / _user_weights.CONFIG_FILE}: {tail.strip()}\n"
                    "Redo steps 4 to 6 of the setup (totalseg_set_license, then copy the "
                    "folder again). " + _user_weights.HANDS_OFF,
                )
            raise RuntimeError(f"TotalSegmentator failed on {input_path.name}:\n{tail}")
        run_result: dict[str, Any] = json.loads(result_file.read_text())

        volumes_path: Path | None = None
        if statistics_path and statistics_path.exists():
            volumes_csv = _outputs.result_path(
                STACK, f"desc-{desc}_volumes", ".csv", source=input_path, output_dir=named_dir
            )
            written_csv = _write_volumes_csv(statistics_path, volumes_csv)
            if written_csv is not None:
                volumes_path, cut = written_csv
                if cut:
                    warnings.append(_border_warning(cut))

    labels_path: Path | None = None
    if multilabel:
        labels_path = _write_label_table(output, task)

    written: list[str] = run_result.get("structures_written") or []
    reported = requested or written
    mask_paths = [str(output / f"{name}.nii.gz") for name in written]

    # The label table is described by the label map's sidecar (``X_dseg.json`` would
    # be its sidecar's name too), so it gets none of its own.
    parameters: dict[str, object] = {
        "task": task,
        "structures": requested or None,
        "speed": speed,
        "resolution_mm": resolution,
        "device": resolved,
        "separate_masks": separate_masks,
        "compute_volumes": compute_volumes,
    }
    sidecars = [
        _outputs.write_sidecar(
            path, stack=STACK, tool="segment_anatomy", sources=[input_path], parameters=parameters
        )
        for path in (output, volumes_path)
        if path is not None
    ]
    volumes_line = "  Volumes: <volumes_path>\n" if volumes_path else ""
    model_line = (
        f"  Model:  {speed} ({resolution:g} mm"
        + (", low resolution" if resolution > WHOLE_BODY_RESOLUTION_MM["standard"] else "")
        + ")\n"
        if resolution is not None
        else f"  Model:  {speed}\n"
    )
    result: SegmentationResult = {
        "status": "ok",
        "task": task,
        "modality": info["modality"],
        "input_path": str(input_path),
        "segmentation_path": str(output),
        "output_kind": "multilabel" if multilabel else "separate_masks",
        "labels_path": str(labels_path) if labels_path else None,
        "volumes_path": str(volumes_path) if volumes_path else None,
        "mask_paths": mask_paths,
        "sidecar_paths": [str(path) for path in sidecars],
        "num_structures": len(requested) if requested else info["num_structures"],
        "structures": reported,
        "device": resolved,
        "speed": speed,
        "resolution_mm": resolution,
        "field_of_view_mm": fov,
        "warnings": warnings,
        "_render": (
            "DISPLAY RULES -- follow exactly:\n"
            "Report the segmentation as a compact key-value list:\n"
            "  Input:  <input_path>\n"
            "  Output: <segmentation_path>\n"
            "  Task:   <task> (<num_structures> structures, <modality>)\n"
            f"{model_line}"
            f"{volumes_line}"
            "  Device: <device>\n"
            "Substitute values from the result dict. Omit internal keys. Do NOT list "
            "every structure unless the user asked for specific ones.\n"
            "Relay every entry of 'warnings' verbatim -- they change how the result "
            "should be read.\n"
            "NEXT ACTION: Tell the user the output path and offer to open it in the "
            "viewer as an overlay. If they asked for a measurement, read the volume "
            "CSV at <volumes_path> and report the matching rows (values in mm^3) "
            "instead of dumping the file. The tool already verified every path it "
            "returns -- do not recheck them."
        ),
    }
    # A plain dict: FastMCP's structured output drops keys starting with "_" from a
    # TypedDict, and the licence results above have a different shape.
    return dict(result)
