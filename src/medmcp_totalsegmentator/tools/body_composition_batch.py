"""Body composition over many CTs, as one background job.

``measure_body_composition_batch`` takes the CTs (a table or a list), checks them and
starts one background job that runs, CT by CT, what the single-CT workflow does by
hand: ``segment_anatomy`` for the tasks the measurement needs, then
``measure_body_composition`` on the result.

- With a core that runs stack jobs (``MEDMCP_JOBS=1``) the tool answers with a
  ``medmcp_job`` request and the core runs ``medmcp-totalsegmentator-job call
  measure_body_composition_batch '<arguments>'`` in a container of its own, so the batch
  keeps running when the chat is idle or closed.
- Otherwise the same command runs as a detached process in this container, which the
  core removes when the stack is idle.

The tasks: ``total`` (all structures: the vertebrae, and the back and psoas muscles),
``vertebrae_body`` (centres the slice on the vertebral body) and ``body`` (the trunk
outline), plus the tissues: ``tissue_types`` when the user's own licence and weights are
set up (see :mod:`_user_weights`), otherwise the licence-free ``abdominal_muscles``. One
source for the whole batch, decided when it starts.

Where it writes follows MedMCP's file convention (``_outputs``). The batch folder is
the ``output_dir`` the user names, else
``results/medmcp/totalsegmentator/<cases table stem>_bodycomp-batch/`` (or
``bodycomp-batch/`` for a list of CTs). It holds the summary table and, per CT,
``<case_id>/qc.png`` and ``<case_id>/case.json``. The segmentations and the single
tool's overlay are images derived from the CT and go beside it
(``<stem>_desc-totalseg_dseg.nii.gz``, ``<stem>_desc-totalsegvertebraebody_dseg.nii.gz``,
..., ``<stem>_desc-bodycomp_dseg.nii.gz``), its CSV under
``results/medmcp/totalsegmentator/<the CT's folders>/``; with a named ``output_dir``
everything goes into ``<output_dir>/<case_id>/`` instead (the segmentations under
``segmentations/<task>/``). Every file but ``case.json`` gets a ``.json`` sidecar. The
job records live in ``<workspace>/.medmcp-workspace/totalsegmentator/jobs/``.

Each CT runs in its own process and ends with a ``case.json`` record (done or failed,
with the reason). A case that fails is
recorded and the batch goes on. Calling the tool again with the same arguments
continues: finished cases are skipped when their CT is the one recorded (path and size,
then mtime or SHA-256); a case whose CT changed, and a failed one, runs again. A case
measured with other levels or slab keeps its segmentations and is only measured again.
``<batch folder>/body_composition.csv`` (one row per case, level and tissue) is
rewritten as cases finish.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal, cast

from medmcp_totalsegmentator import _outputs
from medmcp_totalsegmentator.tools import _catalog, _jobs, _user_weights
from medmcp_totalsegmentator.tools._cases import Case, find_cases
from medmcp_totalsegmentator.tools._ts import Device, resolve_device
from medmcp_totalsegmentator.tools._workspace import resolve_inside, workspace_root
from medmcp_totalsegmentator.tools.body_composition import CSV_COLUMNS, DEFAULT_LEVELS, level_name
from medmcp_totalsegmentator.tools.segmentation import STACK

JsonDict = dict[str, Any]
BatchSpeed = Literal["standard", "fast"]

TOOL = "measure_body_composition_batch"
JOBS_ENV = "MEDMCP_JOBS"
SUMMARY_FILE = "body_composition.csv"
CASE_RECORD = "case.json"
QC_FILE = "qc.png"
SEG_DIR = "segmentations"
#: The default batch folder's name under ``results/medmcp/totalsegmentator/``.
DEFAULT_BATCH = "bodycomp-batch"
WAITING = "waiting_for_job_slot"
_NIFTI_SUFFIXES = (".nii", ".nii.gz")
_DEVICES = ("auto", "cuda", "mps", "cpu")

# The tasks every case runs, then the tissue task: the licensed tissue model when the
# user set it up, else the licence-free muscle model.
BASE_TASKS: tuple[str, ...] = ("total", "vertebrae_body", "body")
TISSUE_TASK = "tissue_types"
LICENCE_FREE_TISSUE_TASK = "abdominal_muscles"

SUMMARY_COLUMNS: list[str] = [
    "case_id",
    "subject_id",
    "session_id",
    "status",
    "recommended_level",
    *CSV_COLUMNS,
    "note",
    "ct",
    "case_csv",
    "overlay",
    "qc_png",
    "seconds",
    "warnings",
    "error",
]
# Per CT on one GPU at speed="standard" (all four tasks and the measurement): 7 to 11
# min for three TCGA lung CTs (5 mm and 0.6 mm slices) on a GPU shared with other
# work, about 4 min for the first of them on an idle one. Rounded up, for planning.
MINUTES_PER_CASE_GPU = 8.0
_STARTUP_WATCH_SEC = 15.0
_LAUNCHED: dict[str, subprocess.Popen[bytes]] = {}

JOB_NOTE = (
    "MedMCP runs this as a background job in a container of its own. It keeps running "
    "when this chat is idle or closed and when MedMCP restarts, until every CT is done "
    "or it is stopped (stop_body_composition_batch, or Stop in the Tool stacks window)."
)
SESSION_NOTE = (
    "This runs in the background inside the TotalSegmentator tool container, which "
    "MedMCP removes about two minutes after the last call to this stack: it only keeps "
    "running while body_composition_batch_status is called now and then. Finished CTs are "
    "kept; calling measure_body_composition_batch again with the same arguments continues "
    "with the rest."
)
RESEARCH_NOTE = (
    "TotalSegmentator is a research tool, not a medical device; these are research "
    "measurements, not clinical findings."
)
SLOT_REFUSAL_HINT = (
    "If MedMCP answers 'MedMCP did not start the background job: ... already running', "
    "its background-job slot is busy (one job at a time by default, possibly a job of "
    "another tool stack): wait until the running job is done, then make the same call "
    "again."
)


def core_runs_jobs() -> bool:
    """Whether the core offered to run the job in a container of its own."""
    return os.environ.get(JOBS_ENV, "").strip() == "1"


# ── settings and inputs ───────────────────────────────────────────────────────────


def _tissue_source() -> tuple[str, str | None]:
    """``tissue_types`` when the user's weights are set up, else the licence-free task.

    Returns the task and a note for the user (the first-use note of the weights, or why
    the licence-free approximations are used).

    Raises:
        ValueError: The user's weights are there but differ from the recorded ones.
    """
    try:
        root = _user_weights.find_user_weights(TISSUE_TASK)
    except _user_weights.UserWeightsError:
        return LICENCE_FREE_TISSUE_TASK, (
            "The licensed tissue_types weights are not set up, so the licence-free "
            "approximations are used for every CT (muscle from abdominal_muscles, fat by HU "
            "threshold inside the body outline); segment_anatomy(task='tissue_types') shows "
            "how to set them up."
        )
    try:
        note = _user_weights.verify_user_weights(TISSUE_TASK, root)
    except _user_weights.UserWeightsError as exc:
        raise ValueError(str(exc)) from exc
    return TISSUE_TASK, note


def _settings(tissue_task: str, speed: str, levels: list[str], slab_mm: float) -> JsonDict:
    """What makes two runs of a case comparable.

    ``segmentation`` decides whether a case's masks can be reused, ``measurement``
    whether its numbers can.
    """
    tasks = [*BASE_TASKS, tissue_task]
    speeds = {
        t: ("standard" if speed == "fast" and _catalog.fast_unavailable(t) else speed)
        for t in tasks
    }
    return {
        "segmentation": {"tasks": tasks, "speeds": speeds},
        "measurement": {"levels": levels, "slab_mm": float(slab_mm)},
    }


def _ct_problem(path: str, ws: Path | None) -> str | None:
    """Why a CT cannot be used, or None."""
    try:
        p = resolve_inside(path, "CT", ws)
    except ValueError as exc:
        return str(exc)
    if not p.is_file():
        return f"CT not found: {p}"
    if not p.name.lower().endswith(_NIFTI_SUFFIXES):
        return f"not a NIfTI file (.nii or .nii.gz): {p.name}; convert the DICOM series first"
    try:
        from medmcp_totalsegmentator.tools._masks import load_image

        shape = tuple(int(n) for n in load_image(p).shape)
    except Exception as exc:
        return f"CT not readable as NIfTI: {p.name}: {exc}"
    if len(shape) != 3:
        return f"CT is not a 3D volume (shape {shape}): {p.name}"
    return None


def read_case(case_dir: Path) -> JsonDict | None:
    """A case's ``case.json``, or None."""
    try:
        data: object = json.loads((case_dir / CASE_RECORD).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return cast("JsonDict", data) if isinstance(data, dict) else None


def fingerprint(path: str) -> JsonDict:
    """What identifies an input file: resolved path, size, mtime_ns and sha256."""
    p = Path(path).resolve()
    st = p.stat()
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return {
        "path": str(p),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def _same_input(old: JsonDict, path: str) -> bool:
    """Whether *path* is still the input recorded as *old* (path, size, then content)."""
    try:
        p = Path(path).resolve()
        st = p.stat()
    except OSError:
        return False
    if str(p) != old.get("path") or st.st_size != old.get("size"):
        return False
    if st.st_mtime_ns == old.get("mtime_ns"):
        return True
    # Rewritten or touched: the same content still counts as unchanged.
    return fingerprint(path)["sha256"] == old.get("sha256")


def inputs_changed(rec: JsonDict, case: JsonDict) -> bool:
    """Whether the case's CT differs from the one its record was made from."""
    old = rec.get("inputs")
    if not isinstance(old, dict):
        return True
    ct = cast("JsonDict", old).get("ct")
    return not (isinstance(ct, dict) and _same_input(cast("JsonDict", ct), str(case["ct"])))


def case_state(case_dir: Path, settings: JsonDict, case: JsonDict) -> str:
    """``done`` (reuse it), ``inputs_changed`` (done from another CT: run again) or ``to_run``."""
    rec = read_case(case_dir)
    if not rec or rec.get("status") != "done" or rec.get("settings") != settings:
        return "to_run"
    if not (rec.get("case_csv") and Path(str(rec["case_csv"])).is_file()):
        return "to_run"
    return "inputs_changed" if inputs_changed(rec, case) else "done"


def job_id_for(output_dir: Path) -> str:
    """Deterministic job id for one output folder, so a re-run finds the same record."""
    return _jobs.job_id_for(output_dir)


def default_output_dir(cases_path: str | None, workspace: Path | None = None) -> Path:
    """The batch folder when the user names none (not created).

    ``results/medmcp/totalsegmentator/<cases table stem>_bodycomp-batch``, or
    ``.../bodycomp-batch`` for CTs given as a list, so the same call finds the same
    folder (and job) again.
    """
    ws = workspace if workspace is not None else workspace_root()
    name = _outputs.result_name(DEFAULT_BATCH, "", source=Path(cases_path) if cases_path else None)
    return _outputs.results_root(ws) / STACK / name


def prepare_batch(
    output_dir: str | None = None,
    cases_path: str | None = None,
    cases: list[dict[str, Any]] | None = None,
    levels: list[str] | None = None,
    slab_mm: float = 0.0,
    speed: BatchSpeed = "standard",
    device: Device = "auto",
    subject_column: str | None = None,
    session_column: str | None = None,
    ct_column: str | None = None,
    role: str | None = None,
) -> JsonDict:
    """Validate a measure_body_composition_batch call and return the job request.

    Shared by the tool and the job entrypoint, so the job refuses what the tool refuses.

    Raises:
        ValueError: A path outside the workspace, an unknown speed or device, a negative
            slab, columns or a role that cannot be found, or changed tissue weights.
        FileNotFoundError: The cases table does not exist.
    """
    if speed not in ("standard", "fast"):
        raise ValueError("speed must be 'standard' (1.5 mm, the default) or 'fast' (3 mm)")
    if device not in _DEVICES:
        raise ValueError(f"device must be one of {', '.join(_DEVICES)}")
    if slab_mm < 0:
        raise ValueError("slab_mm must be 0 (single slice) or positive")
    wanted = [level_name(lv) for lv in (levels or list(DEFAULT_LEVELS))]
    bad = [lv for lv in wanted if not re.fullmatch(r"[CTLS]\d{1,2}", lv)]
    if bad:
        raise ValueError(f"not vertebral levels: {', '.join(bad)} (use e.g. 'L3', 'T12')")
    ws = workspace_root()
    named = output_dir is not None and bool(str(output_dir).strip())
    out = resolve_inside(
        str(output_dir) if named else default_output_dir(cases_path, ws), "output_dir", ws
    )
    if out.exists() and not out.is_dir():
        raise ValueError(f"output_dir {out} exists and is not a folder")
    table = resolve_inside(cases_path, "cases_path", ws) if cases_path else None
    found = find_cases(
        cases_path=table,
        cases=cases,
        subject_column=subject_column,
        session_column=session_column,
        ct_column=ct_column,
        role=role,
    )
    tissue_task, tissue_note = _tissue_source()
    settings = _settings(tissue_task, speed, wanted, slab_mm)
    runnable: list[Case] = []
    problems = [dict(p) for p in found.problems]
    for case in found.cases:
        why = _ct_problem(case.ct, ws)
        if why:
            problems.append({"case_id": case.case_id, "reason": why})
        else:
            case.ct = str(Path(case.ct).resolve())
            runnable.append(case)
    states = {c.case_id: case_state(out / c.case_id, settings, c.as_dict()) for c in runnable}
    return {
        "output_dir": str(out),
        "named_output_dir": named,
        "source": found.source,
        "settings": settings,
        "tissue_note": tissue_note,
        "device": device,
        "cases": [c.as_dict() for c in runnable],
        "problems": problems,
        "already_done": [cid for cid, st in states.items() if st == "done"],
        "inputs_changed": [cid for cid, st in states.items() if st == "inputs_changed"],
        "job_id": job_id_for(out),
        "registry": str(_jobs.registry(out)),
    }


# ── one case (runs in its own process, see medmcp_totalsegmentator.job) ─────────────


def _reusable_segmentations(prev: JsonDict | None, settings: JsonDict, case: JsonDict) -> JsonDict:
    """The task -> segmentation of an earlier run that can be used again.

    Only from a run with the same tasks and speeds on the same CT, and only files that
    are still there (with their label table).
    """
    old_settings = cast("JsonDict", (prev or {}).get("settings") or {})
    if not prev or old_settings.get("segmentation") != settings["segmentation"]:
        return {}
    if inputs_changed(prev, case):
        return {}
    segs: JsonDict = dict(prev.get("segmentations") or {})
    return {
        task: path
        for task, path in segs.items()
        if Path(str(path)).is_file() and _outputs.label_table_path(str(path)).is_file()
    }


def _qc_title(case: JsonDict, measured: JsonDict) -> str:
    level = measured.get("recommended_level")
    return f"{case['case_id']}: " + (
        f"{level} recommended" if level else "no requested level usable"
    )


def write_qc(measured: JsonDict, png: Path, title: str) -> str | None:
    """Draw the QC picture; the reason when it could not be drawn, else None.

    One panel per level that was measured: the CT's centre slice in a soft-tissue window
    (-160 to 240 HU) with the measured tissues in colour, radiological orientation
    (patient's right on the left, anterior up).
    """
    try:
        import nibabel as nib
        import numpy as np
        from matplotlib.colors import ListedColormap
        from matplotlib.figure import Figure
        from matplotlib.patches import Patch

        from medmcp_totalsegmentator.tools._masks import load_image

        full = [e for e in measured["levels"] if e.get("coverage") == "full"]
        overlay_path = measured.get("overlay_path")
        labels_path = measured.get("labels_path")
        if not full or not overlay_path or not labels_path:
            return "QC picture not drawn: no level was measured"
        ct = load_image(Path(str(measured["ct_path"])))
        overlay = load_image(Path(str(overlay_path)))
        with Path(str(labels_path)).open(newline="") as fh:
            names = {int(r["index"]): r["name"] for r in csv.DictReader(fh, delimiter="\t")}
        canonical = cast(Any, nib.as_closest_canonical(ct))  # pyright: ignore[reportUnknownMemberType]
        canonical_overlay = cast(Any, nib.as_closest_canonical(overlay))  # pyright: ignore[reportUnknownMemberType]
        to_canonical = np.linalg.inv(np.asarray(canonical.affine, dtype=float))
        affine = np.asarray(ct.affine, dtype=float)
        codes = cast(tuple[str, ...], nib.aff2axcodes(affine))  # pyright: ignore[reportUnknownMemberType, reportPrivateImportUsage]
        si = next(i for i, c in enumerate(codes) if c in ("S", "I"))
        shape = [int(n) for n in ct.shape[:3]]
        palette = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]
        cmap = ListedColormap(palette[: max(1, len(names))])
        pixdim = [float(z) for z in canonical.header.get_zooms()[:3]]
        fig = Figure(figsize=(4.2 * len(full), 4.8), dpi=110)
        axes = fig.subplots(1, len(full), squeeze=False)[0]
        for ax, entry in zip(axes, full, strict=True):
            voxel = [n / 2 for n in shape]
            voxel[si] = float(entry["centre_slice"])
            world = affine @ np.array([*voxel, 1.0])
            k = round(float((to_canonical @ world)[2]))
            hu = np.asarray(canonical.dataobj[:, :, k], dtype=np.float32)
            lab = np.asarray(canonical_overlay.dataobj[:, :, k], dtype=np.int16)
            shown = hu[::-1, ::-1].T
            labels = lab[::-1, ::-1].T
            aspect = pixdim[1] / pixdim[0]
            ax.imshow(shown, cmap="gray", vmin=-160, vmax=240, aspect=aspect)
            masked = np.ma.masked_where(labels == 0, labels - 1)
            ax.imshow(
                masked,
                cmap=cmap,
                vmin=-0.5,
                vmax=max(1, len(names)) - 0.5,
                alpha=0.45,
                interpolation="nearest",
                aspect=aspect,
            )
            mark = " (recommended)" if entry["level"] == measured.get("recommended_level") else ""
            cut = ", body cut at edge" if entry.get("body_cut_in_plane") else ""
            ax.set_title(f"{entry['level']}{mark}{cut}", fontsize=10)
            ax.set_axis_off()
        handles = [
            Patch(color=palette[(i - 1) % len(palette)], label=name)
            for i, name in sorted(names.items())
        ]
        # matplotlib types its **kwargs as unknown.
        fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), fontsize=8)  # pyright: ignore[reportUnknownMemberType]
        fig.suptitle(title, fontsize=11)  # pyright: ignore[reportUnknownMemberType]
        fig.savefig(str(png))  # pyright: ignore[reportUnknownMemberType]
    except Exception as exc:
        return f"QC picture not drawn: {type(exc).__name__}: {exc}"
    return None


_ERROR_LINE = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Interrupt)\b.*")


def short_error(exc: BaseException) -> str:
    """The reason a case failed, in one line: the program's last error line if any.

    TotalSegmentator's message ends with a Python traceback; its last
    ``SomethingError: ...`` line says what went wrong. The whole output stays in the job
    log.
    """
    text = _user_weights.redact_licence(str(exc).strip())
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    hits = [ln for ln in lines[1:] if _ERROR_LINE.match(ln)]
    first = lines[0] if lines else ""
    if hits:
        head = first.split(":", 1)[0] if first else type(exc).__name__
        return f"{type(exc).__name__}: {head}: {hits[-1][:400]}"
    return f"{type(exc).__name__}: {text[-400:]}"


def run_case(request: JsonDict, case: JsonDict) -> JsonDict:
    """Segment and measure one CT; write its ``case.json`` into ``<batch folder>/<case_id>/``.

    The segmentations and the measurement go where the single tools put them (beside
    the CT, the CSV under ``results/``), or into the case folder when the user named
    the batch folder. Never raises for a failing case: the reason goes into the record.
    """
    from medmcp_totalsegmentator.tools.body_composition import measure_body_composition
    from medmcp_totalsegmentator.tools.segmentation import segment_anatomy

    settings: JsonDict = request["settings"]
    seg_settings: JsonDict = settings["segmentation"]
    measurement: JsonDict = settings["measurement"]
    case_dir = Path(str(request["output_dir"])) / str(case["case_id"])
    case_dir.mkdir(parents=True, exist_ok=True)
    # A folder the user named takes everything; else the convention's places.
    named = bool(request.get("named_output_dir", True))
    prev = read_case(case_dir)
    reuse = _reusable_segmentations(prev, settings, case)
    segmentations: JsonDict = {}
    warnings: list[str] = []
    record: JsonDict = {
        **case,
        "status": "failed",
        "settings": settings,
        "device": None,
        "started_at": time.time(),
    }
    t0 = time.monotonic()
    try:
        why = _ct_problem(str(case["ct"]), workspace_root())
        if why:
            raise FileNotFoundError(why)
        record["inputs"] = {"ct": fingerprint(str(case["ct"]))}
        device = resolve_device(cast(Device, request["device"]))
        record["device"] = device
        for task in seg_settings["tasks"]:
            if task in reuse:
                segmentations[task] = reuse[task]
                continue
            res = segment_anatomy(
                Path(str(case["ct"])),
                output_dir=case_dir / SEG_DIR / task if named else None,
                task=task,
                speed=seg_settings["speeds"][task],
                device=cast(Device, device),
                compute_volumes=False,
            )
            if res.get("status") != "ok":
                raise RuntimeError(f"task {task}: {res.get('status')}: {res.get('message')}")
            segmentations[task] = res["segmentation_path"]
            new: list[str] = [str(w) for w in cast("list[Any]", res.get("warnings") or [])]
            warnings.extend(w for w in new if w not in warnings)
        measured = measure_body_composition(
            Path(str(case["ct"])),
            [Path(str(p)) for p in segmentations.values()],
            levels=list(measurement["levels"]),
            slab_mm=float(measurement["slab_mm"]),
            output_dir=case_dir if named else None,
        )
        new = [str(w) for w in cast("list[Any]", measured.get("warnings") or [])]
        warnings.extend(w for w in new if w not in warnings)
        record.update(
            {
                "status": "done",
                "error": None,
                "recommended_level": measured.get("recommended_level"),
                "level_reason": measured.get("level_reason"),
                "levels": measured.get("levels"),
                "case_csv": measured.get("csv_path"),
                "overlay": measured.get("overlay_path"),
                "labels": measured.get("labels_path"),
                "segmentations_reused": sorted(reuse),
            }
        )
        qc_png = case_dir / QC_FILE
        qc_problem = write_qc(measured, qc_png, _qc_title(case, measured))
        if qc_problem:
            warnings.append(qc_problem)
        else:
            record["qc_png"] = str(qc_png)
            _outputs.write_sidecar(
                qc_png,
                stack=STACK,
                tool=TOOL,
                sources=[str(case["ct"]), str(measured.get("overlay_path"))],
                parameters={"levels": measurement["levels"], "slab_mm": measurement["slab_mm"]},
            )
    except Exception as exc:
        record["error"] = short_error(exc)
    record["segmentations"] = segmentations
    record["warnings"] = warnings
    record["seconds"] = round(time.monotonic() - t0, 1)
    record["finished_at"] = time.time()
    _jobs.write_json(case_dir / CASE_RECORD, record)
    return record


# ── the summary table ──────────────────────────────────────────────────────────


def _case_rows(request: JsonDict, case: JsonDict) -> list[JsonDict]:
    """The rows of one case: one per level and tissue, or one saying why there are none."""
    out = Path(str(request["output_dir"]))
    rec = read_case(out / str(case["case_id"])) or {}
    if rec and rec.get("settings") != request["settings"]:
        rec = {}  # made with other settings: it runs again, not a result for this batch
    elif rec and rec.get("status") == "done" and inputs_changed(rec, case):
        rec = {}  # made from another CT: it runs again
    base: JsonDict = {
        "case_id": case["case_id"],
        "subject_id": case.get("subject_id"),
        "session_id": case.get("session_id"),
        "status": rec.get("status", "pending"),
        "recommended_level": rec.get("recommended_level"),
        "ct": case.get("ct"),
        "case_csv": rec.get("case_csv"),
        "overlay": rec.get("overlay"),
        "qc_png": rec.get("qc_png"),
        "seconds": rec.get("seconds"),
        "warnings": " | ".join(rec.get("warnings") or []),
        "error": rec.get("error"),
    }
    levels: list[JsonDict] = list(rec.get("levels") or []) if rec.get("status") == "done" else []
    if not levels:
        return [base]
    rows: list[JsonDict] = []
    for entry in levels:
        info = {k: v for k, v in entry.items() if k != "tissues"}
        tissues: list[JsonDict] = list(entry.get("tissues") or [])
        for item in tissues or [{}]:
            rows.append({**base, **info, **item})
    return rows


def summary_rows(request: JsonDict) -> list[JsonDict]:
    """Every row of the request's cases (input problems included), in request order."""
    rows: list[JsonDict] = []
    for case in request["cases"]:
        rows.extend(_case_rows(request, case))
    for problem in request["problems"]:
        rows.append(
            {"case_id": problem["case_id"], "status": "input_problem", "error": problem["reason"]}
        )
    return rows


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return json.dumps(value)
    return value


def write_summary(request: JsonDict) -> Path:
    """Rewrite ``<batch folder>/body_composition.csv`` from the case records, with its sidecar."""
    out = Path(str(request["output_dir"]))
    out.mkdir(parents=True, exist_ok=True)
    path = out / SUMMARY_FILE
    tmp = out / f".{SUMMARY_FILE}.{os.getpid()}.tmp"
    with tmp.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in summary_rows(request):
            writer.writerow({k: _cell(row.get(k)) for k in SUMMARY_COLUMNS})
    tmp.replace(path)
    _outputs.write_sidecar(
        path,
        stack=STACK,
        tool=TOOL,
        sources=[str(c["ct"]) for c in request["cases"]],
        parameters={
            "source": request.get("source"),
            "segmentation": request["settings"]["segmentation"],
            "measurement": request["settings"]["measurement"],
            "device": request.get("device"),
        },
    )
    return path


# ── the tools ──────────────────────────────────────────────────────────────────


def _active_batches(reg: Path, exclude: str | None = None) -> list[JsonDict]:
    return [
        s
        for s in _jobs.all_states(reg)
        if s.get("job_id") != exclude and _jobs.effective_status(s) in _jobs.ACTIVE
    ]


def _watch(jdir: Path, proc: subprocess.Popen[bytes]) -> JsonDict:
    """Wait briefly for the job to start running, or to fail fast."""
    deadline = time.monotonic() + _STARTUP_WATCH_SEC
    state: JsonDict | None = None
    while time.monotonic() < deadline:
        state = _jobs.read_state(jdir)
        if state is not None and state.get("pid") == proc.pid and state.get("status") != "starting":
            break
        if proc.poll() is not None:
            state = _jobs.read_state(jdir)
            break
        time.sleep(0.5)
    if state is None or state.get("pid") != proc.pid:
        if proc.poll() is not None:
            return {
                "status": "failed",
                "error": f"job exited with code {proc.returncode}: "
                + _jobs.read_tail(jdir / _jobs.LOG_FILE, 800).strip(),
            }
        return {"status": "starting", "error": None}
    return {"status": _jobs.effective_status(state), "error": state.get("error")}


def _launch(jdir: Path, arguments: JsonDict) -> subprocess.Popen[bytes]:
    """Start the job as a detached process in this container."""
    jdir.mkdir(parents=True, exist_ok=True)
    args = json.dumps(arguments, default=str)
    cmd = [sys.executable, "-m", "medmcp_totalsegmentator.job", "call", TOOL, args]
    with (jdir / _jobs.LOG_FILE).open("ab") as log:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    _LAUNCHED[jdir.name] = proc
    return proc


def measure_body_composition_batch(
    output_dir: str | None = None,
    cases_path: str | None = None,
    cases: list[dict[str, Any]] | None = None,
    levels: list[str] | None = None,
    slab_mm: float = 0.0,
    speed: BatchSpeed = "standard",
    device: Device = "auto",
    subject_column: str | None = None,
    session_column: str | None = None,
    ct_column: str | None = None,
    role: str | None = None,
) -> dict[str, Any]:
    """Measure body composition on many CTs as ONE background job (one approval), with one table.

    Use this instead of calling segment_anatomy and measure_body_composition per CT
    whenever there are more than a few CTs. Returns at once with a ``job_id``; follow it
    with body_composition_batch_status, stop it with stop_body_composition_batch.

    Per CT it runs what the single-CT workflow does: segment_anatomy with tasks
    ``total`` (all structures), ``vertebrae_body`` and ``body``, plus ``tissue_types``
    when the user's own licence and weights are set up, else the licence-free
    ``abdominal_muscles`` (one source for the whole batch; the result says which); then
    measure_body_composition at ``levels``. About 4 to 10 min per CT on a GPU (more for
    thin-slice CTs or a busy GPU), far longer on CPU.

    The CTs (NIfTI; convert DICOM first and pick the diagnostic series, check_ct_series)
    come from one of:

    - ``cases_path``: a CSV/TSV with one row per CT: subject, optional session, CT path
      (columns found by usual names such as subject_id / ct / path, or name them with
      ``*_column``). A confirmed selection with a ``role`` column works too (``role``
      picks the CT role when there are several).
    - ``cases``: a list of ``{"subject_id", "session_id"?, "ct"}`` (absolute paths).

    Every CT is checked first; ones that cannot run (missing file, not NIfTI, not 3D,
    outside the workspace) are listed in ``problems`` with the reason and do not run.

    Where it writes (MedMCP's file convention): the batch folder is ``output_dir`` when
    the user names one, else ``results/medmcp/totalsegmentator/<cases table
    stem>_bodycomp-batch/`` (``bodycomp-batch/`` for a list). Per CT (case_id =
    subject[_session]) it holds ``<case_id>/qc.png`` (the measured slices with the
    tissues in colour) and ``<case_id>/case.json``; the segmentations and the overlay go
    beside the CT (``<stem>_desc-totalseg_dseg.nii.gz``, ...,
    ``<stem>_desc-bodycomp_dseg.nii.gz``) and the CT's own CSV under
    ``results/medmcp/totalsegmentator/<the CT's folders>/``, as the single tools put
    them. A named ``output_dir`` takes all of it in ``<output_dir>/<case_id>/``.
    ``body_composition.csv`` in the batch folder has one row per CT, level and tissue
    (the single tool's columns plus case_id, subject_id, status, recommended_level,
    error...) and fills as CTs finish. A CT that fails is recorded with the reason and
    the batch goes on. Calling again with the same arguments continues: finished CTs are
    skipped, failed ones retried, a finished CT whose file changed since runs again
    (``n_rerun_inputs_changed``); with other levels or slab_mm the segmentations are
    reused and only the measurement runs again.

    Args:
        output_dir: A folder the user asked for, in the workspace (absolute path): every
            output goes into it. Leave empty for the convention's places (above).
        cases_path: The CT list as CSV/TSV.
        cases: The CT list given directly, instead of cases_path.
        levels: Vertebrae to measure, in order of preference. Default
            ``["L3", "L1", "T12"]``; every level is measured where the scan covers it.
        slab_mm: Half-width of a slab around the centre slice in mm (0 = one slice).
        speed: ``"standard"`` (default, 1.5 mm) or ``"fast"`` (3 mm, where the task has
            a fast model).
        device: ``"auto"`` (default), ``"cuda"``, ``"mps"`` or ``"cpu"``.
        subject_column: Subject column of the table.
        session_column: Session column of the table (optional).
        ct_column: CT path column of the table.
        role: The CT role of a confirmed selection with several roles.

    Returns:
        ``job_id``, ``status`` (``requested`` when MedMCP runs the job, else ``starting``
        / ``running`` / ``failed``; ``nothing_to_do`` when every CT is done;
        ``waiting_for_job_slot`` when another job of this stack runs), ``tissue_source``,
        ``n_cases``, ``n_already_done``, ``n_to_run``, ``problems``, ``estimated_time``,
        ``summary_csv`` and a ``note`` on where the job runs.
    """
    arguments: JsonDict = {
        k: v
        for k, v in {
            "output_dir": output_dir,
            "cases_path": cases_path,
            "cases": cases,
            "levels": levels,
            "slab_mm": slab_mm,
            "speed": speed,
            "device": device,
            "subject_column": subject_column,
            "session_column": session_column,
            "ct_column": ct_column,
            "role": role,
        }.items()
        if v is not None
    }
    request = prepare_batch(**arguments)
    reg = Path(str(request["registry"]))
    job_id = str(request["job_id"])
    jdir = _jobs.job_dir(reg, job_id)
    current = _jobs.read_state(jdir)
    if current is not None and _jobs.effective_status(current) in _jobs.ACTIVE:
        raise RuntimeError(
            f"This batch is already running (job {job_id}); follow it with "
            "body_composition_batch_status."
        )
    n_cases = len(request["cases"])
    n_done = len(request["already_done"])
    n_run = n_cases - n_done
    summary = write_summary(request)
    problems: list[JsonDict] = list(request["problems"])
    tissue_task = request["settings"]["segmentation"]["tasks"][-1]
    base: JsonDict = {
        "job_id": job_id,
        "output_dir": request["output_dir"],
        "source": request["source"],
        "tissue_source": (
            "tissue_types (the licensed tissue model)"
            if tissue_task == TISSUE_TASK
            else "licence-free approximations (abdominal_muscles; fat by HU in the body outline)"
        ),
        "tissue_note": request.get("tissue_note"),
        "levels": request["settings"]["measurement"]["levels"],
        "n_cases": n_cases,
        "n_already_done": n_done,
        "n_rerun_inputs_changed": len(request["inputs_changed"]),
        "rerun_inputs_changed": list(request["inputs_changed"])[:20],
        "n_to_run": n_run,
        "n_problems": len(problems),
        "problems": problems[:20],
        "estimated_time": (
            f"about {_jobs.fmt_minutes(n_run * MINUTES_PER_CASE_GPU * 60)} on a GPU "
            "(much longer on CPU)"
            if n_run
            else None
        ),
        "summary_csv": str(summary),
        "log": str(jdir / _jobs.LOG_FILE),
    }
    report = (
        "tissue_source (and tissue_note if set), levels, n_cases, n_already_done, n_to_run "
        "(of which n_rerun_inputs_changed were done before from CT files that have changed "
        "since, so they run again), estimated_time and output_dir; then every entry of "
        "problems (case_id and reason) as CTs that will NOT run"
    )
    if n_run == 0:
        return {
            **base,
            "job_id": None,
            "status": "nothing_to_do",
            "note": "Every runnable CT is already done; nothing was started.",
            "_render": (
                "DISPLAY RULES:\nSay that every runnable CT is already done and nothing "
                f"was started. Report: {report}.\nNEXT ACTION: offer summary_csv (one row "
                "per CT, level and tissue) and the QC pictures (qc_png column)."
            ),
        }
    nxt = (
        "NEXT ACTION: tell the user the job_id, that body_composition_batch_status(job_id) "
        "shows progress at any time (also from a new chat), and that body_composition.csv "
        "fills as CTs finish. While it runs, prepare what comes next (clinical table, "
        "analysis plan). Do not poll in a loop unless asked."
    )
    if core_runs_jobs():
        holder = _jobs.slot_holder(reg, exclude=job_id)
        if holder is not None:
            note = (
                f"The batch was NOT started: MedMCP runs at most {_jobs.max_jobs()} "
                f"background job{'s' if _jobs.max_jobs() != 1 else ''} at a time, and job "
                f"{holder.get('job_id')} of this stack is still running. Nothing was queued; "
                "make the same call again when that job is done "
                f"(body_composition_batch_status {holder.get('job_id')} shows its progress)."
            )
            return {
                **base,
                "job_id": None,  # nothing started: no id that looks like a queued job
                "status": WAITING,
                "note": note,
                "running_job": {
                    "job_id": holder.get("job_id"),
                    "status": _jobs.effective_status(holder),
                },
                "retry_call": {"tool": TOOL, "arguments": arguments},
                "_render": (
                    "DISPLAY RULES:\nThe batch was NOT started because another background "
                    "job is running. Tell the user this note in plain words: " + note + "\n"
                    "NEXT ACTION: offer to check the running job and to make retry_call "
                    "again once it is done. Do not poll in a loop."
                ),
            }
        _jobs.clear_stop(jdir)
        return {
            **base,
            "status": "requested",
            "note": JOB_NOTE,
            "medmcp_job": {"name": f"Body composition {n_run} CTs"},
            "_render": (
                f"DISPLAY RULES:\nReport: {report}.\nLook at medmcp_job: only if it says "
                "started: true was the batch started; then say so and repeat note. If it "
                "does not say started: true, the batch was NOT started; say that plainly. "
                + SLOT_REFUSAL_HINT
                + f"\nMention once: {RESEARCH_NOTE}\n"
                + nxt
            ),
        }
    others = _active_batches(reg, exclude=job_id)
    if others:
        raise RuntimeError(
            f"Another body composition batch is running (job {others[0].get('job_id')}); two "
            "batches share one GPU. Wait for it (body_composition_batch_status) or stop it "
            "(stop_body_composition_batch), then call again."
        )
    _jobs.clear_stop(jdir)
    proc = _launch(jdir, arguments)
    seen = _watch(jdir, proc)
    return {
        **base,
        "status": seen["status"],
        "error": seen.get("error"),
        "note": SESSION_NOTE,
        "_render": (
            f"DISPLAY RULES:\nReport: {report}, and status. If status is failed, show error "
            "and stop. Otherwise say the batch runs in the background and repeat note.\n"
            f"Mention once: {RESEARCH_NOTE}\n" + nxt
        ),
    }


def _elapsed(state: JsonDict, status: str) -> float | None:
    started = state.get("started_at")
    if not isinstance(started, (int, float)):
        return None
    end = state.get("finished_at")
    if not isinstance(end, (int, float)):
        beat = state.get("heartbeat_at")
        end = beat if status == "interrupted" and isinstance(beat, (int, float)) else time.time()
    return max(0.0, float(end) - float(started))


def _summary(state: JsonDict, *, detailed: bool) -> JsonDict:
    status = _jobs.effective_status(state)
    progress: JsonDict = dict(state.get("progress") or {})
    request: JsonDict = dict(state.get("request") or {})
    total = int(progress.get("total") or len(request.get("cases", [])))
    finished = int(progress.get("finished") or 0)
    mean = progress.get("case_sec_mean")
    elapsed = _elapsed(state, status)
    out: JsonDict = {
        "job_id": state.get("job_id"),
        "status": status,
        "output_dir": request.get("output_dir"),
        "cases": total,
        "finished": finished,
        "done": int(progress.get("done") or 0),
        "skipped_already_done": int(progress.get("skipped") or 0),
        "rerun_inputs_changed": int(progress.get("rerun_inputs_changed") or 0),
        "failed": int(progress.get("failed") or 0),
        "input_problems": len(request.get("problems") or []),
        "current_case": progress.get("current") if status in _jobs.ACTIVE else None,
        "elapsed": _jobs.fmt_minutes(elapsed) if elapsed is not None else None,
        "estimated_remaining": (
            _jobs.fmt_minutes(max(0, total - finished) * float(mean))
            if status in _jobs.ACTIVE and isinstance(mean, (int, float))
            else None
        ),
        "runs_in": "MedMCP background job" if state.get("core_job_id") else "tool container",
    }
    if detailed:
        outdir = Path(str(request.get("output_dir") or "."))
        failed_cases: list[JsonDict] = []
        for case in cast("list[JsonDict]", request.get("cases") or []):
            rec = read_case(outdir / str(case["case_id"]))
            if rec and rec.get("status") == "failed":
                failed_cases.append({"case_id": case["case_id"], "error": rec.get("error")})
        out["failed_cases"] = failed_cases[:50]
        out["problems"] = list(request.get("problems") or [])[:50]
        out["summary_csv"] = str(outdir / SUMMARY_FILE)
        out["error"] = state.get("error")
        out["log"] = str(Path(str(state.get("job_dir", ""))) / _jobs.LOG_FILE)
        if status in {"failed", "interrupted", "stopped"}:
            out["log_tail"] = _user_weights.redact_licence(_jobs.read_tail(Path(out["log"]), 1500))
    return out


def _registry_here() -> Path:
    ws = workspace_root()
    return _jobs.registry(ws if ws is not None else Path.cwd())


def _find_batch(reg: Path, job_id: str) -> tuple[Path, JsonDict]:
    """The record of a batch, given its own job_id or the MedMCP core's id for its job.

    When the core runs the batch, the core shows its own job id; the job records it
    as ``core_job_id``, so either id finds the batch.

    Raises:
        FileNotFoundError: no batch has this id; the message lists the ids that exist.
    """
    states = _jobs.all_states(reg)
    jdir: Path | None = None
    with contextlib.suppress(ValueError):
        jdir = _jobs.job_dir(reg, job_id)
    state = _jobs.read_state(jdir) if jdir is not None else None
    if state is None:
        match = next((s for s in states if s.get("core_job_id") == job_id), None)
        if match is not None and match.get("job_id"):
            jdir = _jobs.job_dir(reg, str(match["job_id"]))
            state = match
    if state is None or jdir is None:
        ids = [str(s.get("job_id")) for s in states if s.get("job_id")][:5]
        known = ", ".join(ids) if ids else "none"
        raise FileNotFoundError(
            f"No body composition batch {job_id!r} under {reg}. Batch ids here (newest "
            f"first): {known}. The batch id is the job_id field of the "
            "measure_body_composition_batch result (bodycomp-<output folder>-<hash>); a "
            "MedMCP job id is also accepted once that job has started the batch."
        )
    return jdir, state


def body_composition_batch_status(job_id: str | None = None) -> dict[str, Any]:
    """Report the progress of a body composition batch (measure_body_composition_batch).

    Reads only files in the workspace, so it works from any chat, also after the chat
    that started the batch is closed. A batch whose process is gone is ``interrupted``;
    calling measure_body_composition_batch again with the same arguments continues it.

    Args:
        job_id: The batch's job_id (``bodycomp-...``, from
            measure_body_composition_batch); the MedMCP job id of the background job that
            runs it works too. Omit to list every batch in this workspace.

    Returns:
        For one batch: status, cases, finished, done, failed (with the reason per CT),
        skipped (already done before), the current CT, elapsed and estimated remaining
        time, and the summary CSV. Without job_id: ``jobs``, short summaries.
    """
    reg = _registry_here()
    if job_id is None:
        jobs = [_summary(s, detailed=False) for s in _jobs.all_states(reg)]
        return {
            "jobs": jobs,
            "_render": (
                "DISPLAY RULES:\nOne line per batch: job_id, status, finished/cases, failed, "
                "elapsed. Say 'no body composition batches' if empty.\nNEXT ACTION: offer "
                "details for one batch (body_composition_batch_status with its job_id)."
            ),
        }
    jdir, state = _find_batch(reg, job_id)
    state.setdefault("job_dir", str(jdir))
    summary = _summary(state, detailed=True)
    summary["_render"] = (
        "DISPLAY RULES:\nReport status, finished/cases, done, failed, skipped_already_done, "
        "rerun_inputs_changed (finished before, run again because the CT file changed), "
        "current_case, elapsed and (about) estimated_remaining; omit null fields. List every "
        "failed CT with its error, and every input problem with its reason.\n"
        "If failed: show error and the relevant part of log_tail. If interrupted or stopped: "
        "calling measure_body_composition_batch again with the same arguments continues "
        "with the CTs not yet done.\nNEXT ACTION: when done, give summary_csv (one row per "
        "CT, level and tissue), say which level is covered in how many CTs, and offer the "
        "QC pictures (qc_png column) for a visual check; do not poll repeatedly unless "
        "asked to wait."
    )
    return summary


def stop_body_composition_batch(job_id: str) -> dict[str, Any]:
    """Stop a running body composition batch.

    CTs already finished stay; the CT running now is ended and not recorded. Calling
    measure_body_composition_batch again with the same arguments continues.

    Args:
        job_id: The batch's job_id (from measure_body_composition_batch or
            body_composition_batch_status); the MedMCP job id of the background job that
            runs it works too.

    Returns:
        ``job_id`` and the status after the stop attempt.
    """
    reg = _registry_here()
    jdir, state = _find_batch(reg, job_id)
    job_id = str(state.get("job_id") or job_id)
    status = _jobs.effective_status(state)
    if status in _jobs.ACTIVE:
        _jobs.request_stop(jdir)
        pid = state.get("pid")
        if _jobs.pid_alive_here(state) and isinstance(pid, int):
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + _jobs.HEARTBEAT_SEC * 3
        while time.monotonic() < deadline:
            for jid, proc in list(_LAUNCHED.items()):
                if proc.poll() is not None:
                    del _LAUNCHED[jid]
            state = _jobs.read_state(jdir) or state
            if _jobs.effective_status(state) not in _jobs.ACTIVE:
                break
            time.sleep(0.5)
        status = _jobs.effective_status(state)
    shown = "stop requested" if status in _jobs.ACTIVE else status
    return {
        "job_id": job_id,
        "status": shown,
        "_render": (
            "DISPLAY RULES:\nReport job_id and status.\nNEXT ACTION: say that finished CTs "
            "are kept and that measure_body_composition_batch with the same arguments "
            "continues with the rest."
        ),
    }
