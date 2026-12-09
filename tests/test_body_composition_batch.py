"""measure_body_composition_batch on tiny phantoms, with TotalSegmentator faked.

The phantom CT is the one of test_body_composition (fat body, muscle block, L3 fully
inside, L1 cut by the top). TotalSegmentator is faked at the same seam as in
test_segmentation, the subprocess segment_anatomy starts: the fake writes the label map
each task would write, with the label numbers of the task's own structure list, so
segment_anatomy, its label table and measure_body_composition all run for real.
"""

import csv
import json
import os
import socket
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
import pytest

from medmcp_totalsegmentator import job
from medmcp_totalsegmentator.tools import _catalog, _jobs, _user_weights, segmentation
from medmcp_totalsegmentator.tools import body_composition_batch as batch
from medmcp_totalsegmentator.tools._cases import find_cases
from medmcp_totalsegmentator.tools.body_composition import CSV_COLUMNS
from tests.test_body_composition import (
    AFFINE,
    BODY,
    L1_SLICES,
    L3_SLICES,
    MUSCLE,
    SHAPE,
    _ct,  # pyright: ignore[reportPrivateUsage]
)

_save = cast(Callable[[Any, Any], None], nib.save)  # pyright: ignore[reportUnknownMemberType]


def _task_masks(task: str) -> dict[str, Any]:
    """What each faked task finds in the phantom, by structure name."""
    block = np.zeros(SHAPE, bool)
    l3 = block.copy()
    l3[56:64, :, L3_SLICES] = True
    l1 = block.copy()
    l1[56:64, :, L1_SLICES] = True
    muscle = block.copy()
    muscle[MUSCLE[0], MUSCLE[1], :] = True
    body = block.copy()
    body[BODY[0], BODY[1], :] = True
    return {
        "total": {"vertebrae_L3": l3, "vertebrae_L1": l1},
        "vertebrae_body": {"vertebrae_body": l3},
        "body": {"body_trunc": body},
        "abdominal_muscles": {"rectus_abdominis_right": muscle},
        "tissue_types": {"skeletal_muscle": muscle, "subcutaneous_fat": body & ~muscle},
    }[task]


class FakeTotalSegmentator:
    """Stands in for ``subprocess.run`` of segment_anatomy; records the tasks run."""

    def __init__(self, fail_tasks: tuple[str, ...] = ()) -> None:
        """Fail the given tasks like a crashed run; segment the others."""
        self.tasks: list[str] = []
        self.fail_tasks = fail_tasks

    def __call__(self, cmd: Sequence[str], **_: Any) -> subprocess.CompletedProcess[str]:
        """Play back one TotalSegmentator run: the task's label map and result file."""
        request_file, result_file = Path(cmd[-2]), Path(cmd[-1])
        request = json.loads(request_file.read_text())
        task = str(request["task"])
        self.tasks.append(task)
        if task in self.fail_tasks:
            return subprocess.CompletedProcess(list(cmd), 1, "", "RuntimeError: CUDA out of memory")
        names = _catalog.structures_for(task)
        data = np.zeros(SHAPE, dtype=np.uint8)
        for name, mask in _task_masks(task).items():
            data[mask & (data == 0)] = names.index(name) + 1
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        _save(nib.Nifti1Image(data, AFFINE), output)
        result_file.write_text(json.dumps({"output": str(output), "structures_written": []}))
        return subprocess.CompletedProcess(list(cmd), 0, "", "")


def _cpu(device: str) -> str:
    return "cpu"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace with three phantom CTs and no user weights."""
    root = tmp_path / "ws"
    (root / "ct").mkdir(parents=True)
    for subject in ("p1", "p2", "p3"):
        _save(nib.Nifti1Image(_ct(), AFFINE), root / "ct" / f"{subject}.nii.gz")
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(root))
    monkeypatch.setenv(_user_weights.ENV_OVERRIDE, str(root / ".medmcp-workspace" / "no-weights"))
    monkeypatch.delenv(batch.JOBS_ENV, raising=False)
    monkeypatch.setattr(segmentation, "resolve_device", _cpu)
    monkeypatch.setattr(batch, "resolve_device", _cpu)
    return root


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeTotalSegmentator:
    """The faked TotalSegmentator run."""
    runner = FakeTotalSegmentator()
    monkeypatch.setattr(segmentation.subprocess, "run", runner)
    return runner


def _table(ws: Path, rows: list[tuple[str, str]], name: str = "cases.csv") -> Path:
    path = ws / name
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["subject_id", "ct"])
        writer.writerows(rows)
    return path


def _three(ws: Path) -> Path:
    return _table(ws, [(s, f"ct/{s}.nii.gz") for s in ("p1", "p2", "p3")])


def _run_all(request: dict[str, Any]) -> list[dict[str, Any]]:
    records = [batch.run_case(request, case) for case in request["cases"]]
    batch.write_summary(request)
    return records


def _summary(ws: Path) -> list[dict[str, str]]:
    with (ws / "out" / batch.SUMMARY_FILE).open(newline="") as fh:
        return list(csv.DictReader(fh))


# ── the cases ──────────────────────────────────────────────────────────────────


def test_problems_are_reported_per_case_and_do_not_run(ws: Path) -> None:
    """A missing file, a non-NIfTI file and a doubled subject are refused; the rest run."""
    (ws / "ct" / "notes.txt").write_text("x")
    table = _table(
        ws,
        [
            ("p1", "ct/p1.nii.gz"),
            ("p2", "ct/missing.nii.gz"),
            ("p3", "ct/notes.txt"),
            ("p1", "ct/p1.nii.gz"),
            ("p4", ""),
        ],
    )
    request = batch.prepare_batch(str(ws / "out"), cases_path=str(table))
    assert [c["case_id"] for c in request["cases"]] == ["p1"]
    reasons = {p["case_id"]: p["reason"] for p in request["problems"]}
    assert "CT not found" in reasons["p2"]
    assert "not a NIfTI file" in reasons["p3"]
    assert "listed twice" in reasons["p1"]
    assert "no CT path" in reasons["p4"]


def test_paths_outside_the_workspace_are_refused(ws: Path, tmp_path: Path) -> None:
    """The CT and the output folder must lie in the workspace."""
    outside = tmp_path / "elsewhere.nii.gz"
    _save(nib.Nifti1Image(_ct(), AFFINE), outside)
    request = batch.prepare_batch(str(ws / "out"), cases=[{"subject_id": "x", "ct": str(outside)}])
    assert "outside the workspace" in request["problems"][0]["reason"]
    with pytest.raises(ValueError, match="outside the workspace"):
        batch.prepare_batch(str(tmp_path / "out"), cases=[{"subject_id": "x", "ct": "/x"}])


def test_selection_with_roles_needs_the_role(ws: Path) -> None:
    """A confirmed selection with several roles keeps only the role asked for."""
    path = ws / "selection.csv"
    path.write_text(
        "subject_id,session_id,path,role\n"
        "p1,base,ct/p1.nii.gz,ct_venous\n"
        "p1,base,ct/p2.nii.gz,ct_lung\n"
    )
    with pytest.raises(ValueError, match="several roles"):
        find_cases(cases_path=path, cases=None)
    found = find_cases(cases_path=path, cases=None, role="ct_venous")
    assert [(c.case_id, Path(c.ct).name) for c in found.cases] == [("p1_base", "p1.nii.gz")]


def test_bad_arguments_are_refused(ws: Path) -> None:
    """Unknown levels, a negative slab and neither or both case sources."""
    table = _three(ws)
    with pytest.raises(ValueError, match="not vertebral levels"):
        batch.prepare_batch(str(ws / "out"), cases_path=str(table), levels=["navel"])
    with pytest.raises(ValueError, match="slab_mm"):
        batch.prepare_batch(str(ws / "out"), cases_path=str(table), slab_mm=-1)
    with pytest.raises(ValueError, match="either cases_path"):
        batch.prepare_batch(str(ws / "out"))


# ── running the cases ──────────────────────────────────────────────────────────


def test_licence_free_batch_measures_every_case(ws: Path, fake: FakeTotalSegmentator) -> None:
    """Without the user's weights: total, vertebrae_body, body and abdominal_muscles."""
    request = batch.prepare_batch(str(ws / "out"), cases_path=str(_three(ws)))
    assert request["settings"]["segmentation"]["tasks"] == [
        "total",
        "vertebrae_body",
        "body",
        "abdominal_muscles",
    ]
    assert "licence-free" in request["tissue_note"]
    records = _run_all(request)
    assert [r["status"] for r in records] == ["done"] * 3, records[0].get("error")
    assert fake.tasks == ["total", "vertebrae_body", "body", "abdominal_muscles"] * 3
    rec = records[0]
    assert rec["recommended_level"] == "L3"
    assert Path(rec["qc_png"]).read_bytes()[:4] == b"\x89PNG"
    assert Path(rec["case_csv"]).is_file()

    rows = _summary(ws)
    header = list(rows[0])
    assert set(CSV_COLUMNS) <= set(header)
    assert {"subject_id", "status", "error"} <= set(header)
    p1 = [r for r in rows if r["subject_id"] == "p1"]
    l3 = {r["tissue"]: r for r in p1 if r["level"] == "L3"}
    assert set(l3) == {"skeletal_muscle", "trunk_fat_by_hu"}
    assert float(l3["skeletal_muscle"]["area_cm2"]) == pytest.approx(24 * 24 / 100)
    assert l3["skeletal_muscle"]["approximation"] == "True"
    # A level without a measurement still has its row, saying why.
    l1 = [r for r in p1 if r["level"] == "L1"]
    assert len(l1) == 1 and l1[0]["coverage"] == "cut" and l1[0]["tissue"] == ""
    assert {r["status"] for r in rows} == {"done"}


def test_tissue_types_is_used_when_the_user_set_it_up(
    ws: Path, fake: FakeTotalSegmentator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the user's weights in place the licensed tissue model replaces the approximations."""
    root = ws / ".medmcp-workspace" / "models" / "totalsegmentator"
    monkeypatch.setenv(_user_weights.ENV_OVERRIDE, str(root))
    fold = root / "nnunet" / "results" / _catalog.user_weights_folder("tissue_types") / "f"
    fold.mkdir(parents=True)
    (fold / "checkpoint_final.pth").write_bytes(b"x")
    (root / "config.json").write_text("{}")

    request = batch.prepare_batch(
        str(ws / "out"), cases=[{"subject_id": "p1", "ct": str(ws / "ct" / "p1.nii.gz")}]
    )
    assert request["settings"]["segmentation"]["tasks"][-1] == "tissue_types"
    assert "First use" in str(request["tissue_note"])
    rec = _run_all(request)[0]
    assert rec["status"] == "done", rec.get("error")
    assert fake.tasks[-1] == "tissue_types"
    l3 = {r["tissue"]: r for r in _summary(ws) if r["level"] == "L3"}
    assert l3["skeletal_muscle"]["approximation"] == "False"
    assert float(l3["subcutaneous_fat"]["area_cm2"]) == pytest.approx((48 * 48 - 24 * 24) / 100)


def test_a_failing_case_is_recorded_and_the_rest_run(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A TotalSegmentator failure fails that case only, with the reason."""
    runner = FakeTotalSegmentator(fail_tasks=("body",))
    monkeypatch.setattr(segmentation.subprocess, "run", runner)
    request = batch.prepare_batch(str(ws / "out"), cases_path=str(_three(ws)))
    rec = batch.run_case(request, request["cases"][0])
    assert rec["status"] == "failed"
    assert "out of memory" in rec["error"]
    # What was segmented before the failure is kept for the retry.
    assert set(rec["segmentations"]) == {"total", "vertebrae_body"}
    batch.write_summary(request)
    statuses = {r["case_id"]: r["status"] for r in _summary(ws)}
    assert statuses == {"p1": "failed", "p2": "pending", "p3": "pending"}

    retry = FakeTotalSegmentator()
    monkeypatch.setattr(segmentation.subprocess, "run", retry)
    assert batch.run_case(request, request["cases"][0])["status"] == "done"
    assert retry.tasks == ["body", "abdominal_muscles"]


def test_resume_skips_done_cases_and_reruns_changed_inputs(
    ws: Path, fake: FakeTotalSegmentator
) -> None:
    """Done cases are skipped; a CT with new content runs again; a touched one does not."""
    table = _three(ws)
    _run_all(batch.prepare_batch(str(ws / "out"), cases_path=str(table)))
    again = batch.prepare_batch(str(ws / "out"), cases_path=str(table))
    assert again["already_done"] == ["p1", "p2", "p3"]

    p2 = ws / "ct" / "p2.nii.gz"
    os.utime(p2)  # same content, new mtime: unchanged
    ct = _ct()
    ct[0, 0, 0] = -999
    _save(nib.Nifti1Image(ct, AFFINE), ws / "ct" / "p3.nii.gz")
    third = batch.prepare_batch(str(ws / "out"), cases_path=str(table))
    assert third["already_done"] == ["p1", "p2"]
    assert third["inputs_changed"] == ["p3"]


def test_other_levels_reuse_the_segmentations(ws: Path, fake: FakeTotalSegmentator) -> None:
    """Changing only levels or slab measures again without segmenting again."""
    table = _three(ws)
    _run_all(batch.prepare_batch(str(ws / "out"), cases_path=str(table)))
    n_runs = len(fake.tasks)
    request = batch.prepare_batch(
        str(ws / "out"), cases_path=str(table), levels=["L3"], slab_mm=2.0
    )
    assert request["already_done"] == []
    records = _run_all(request)
    assert len(fake.tasks) == n_runs
    assert all(r["status"] == "done" for r in records)
    assert records[0]["segmentations_reused"] == sorted(
        ["total", "vertebrae_body", "body", "abdominal_muscles"]
    )
    assert {r["level"] for r in _summary(ws)} == {"L3"}


def test_without_output_dir_outputs_follow_the_file_convention(
    ws: Path, fake: FakeTotalSegmentator
) -> None:
    """No output_dir: segmentations beside the CT, tables under results/, sidecars."""
    table = _three(ws)
    request = batch.prepare_batch(cases_path=str(table))
    out = ws / "results/medmcp/totalsegmentator/cases_bodycomp-batch"
    assert request["output_dir"] == str(out)
    assert request["named_output_dir"] is False
    assert batch.prepare_batch(cases_path=str(table))["job_id"] == request["job_id"]
    rec = _run_all(request)[0]
    assert rec["status"] == "done", rec.get("error")

    ct_dir = ws / "ct"
    assert rec["segmentations"] == {
        "total": str(ct_dir / "p1_desc-totalseg_dseg.nii.gz"),
        "vertebrae_body": str(ct_dir / "p1_desc-totalsegvertebraebody_dseg.nii.gz"),
        "body": str(ct_dir / "p1_desc-totalsegbody_dseg.nii.gz"),
        "abdominal_muscles": str(ct_dir / "p1_desc-totalsegabdominalmuscles_dseg.nii.gz"),
    }
    assert rec["overlay"] == str(ct_dir / "p1_desc-bodycomp_dseg.nii.gz")
    assert rec["labels"] == str(ct_dir / "p1_desc-bodycomp_dseg.tsv")
    case_csv = ws / "results/medmcp/totalsegmentator/ct/p1_bodycomp.csv"
    assert rec["case_csv"] == str(case_csv) and case_csv.is_file()
    assert rec["qc_png"] == str(out / "p1" / batch.QC_FILE)
    assert (out / "p1" / "qc.json").is_file()
    assert not (out / "p1" / batch.SEG_DIR).exists()

    summary = out / batch.SUMMARY_FILE
    assert summary.is_file()
    record = json.loads((out / "body_composition.json").read_text())
    assert record["GeneratedBy"][0]["Tool"] == batch.TOOL
    assert record["Sources"] == [str(ct_dir / f"{s}.nii.gz") for s in ("p1", "p2", "p3")]

    # Measuring again with other levels reuses the segmentations beside the CT.
    again = batch.prepare_batch(cases_path=str(table), levels=["L3"])
    n_runs = len(fake.tasks)
    assert batch.run_case(again, again["cases"][0])["status"] == "done"
    assert len(fake.tasks) == n_runs


def test_job_records_live_in_the_workspace_state(ws: Path) -> None:
    """Job records go to .medmcp-workspace; old ones in .medmcp are moved there."""
    old = ws / ".medmcp" / "totalsegmentator" / "jobs" / "bodycomp-old-12345678"
    old.mkdir(parents=True)
    (old / _jobs.STATE_FILE).write_text("{}")
    reg = _jobs.registry(ws / "out")
    assert reg == ws / ".medmcp-workspace" / "totalsegmentator" / "jobs"
    assert (reg / "bodycomp-old-12345678" / _jobs.STATE_FILE).is_file()
    assert not old.exists()


# ── the tools and the job ──────────────────────────────────────────────────────


def test_core_job_request(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With a core that runs jobs the tool asks for one, and writes the pending table."""
    monkeypatch.setenv(batch.JOBS_ENV, "1")
    result = batch.measure_body_composition_batch(
        str(ws / "out"), cases_path=str(_table(ws, [("p1", "ct/p1.nii.gz"), ("p9", "ct/x.nii.gz")]))
    )
    assert result["status"] == "requested"
    assert result["medmcp_job"] == {"name": "Body composition 1 CTs"}
    assert result["n_to_run"] == 1 and result["n_problems"] == 1
    assert {r["status"] for r in _summary(ws)} == {"pending", "input_problem"}


def _state(reg: Path, job_id: str, **extra: Any) -> Path:
    jdir = reg / job_id
    _jobs.write_json(
        jdir / _jobs.STATE_FILE,
        {
            "job_id": job_id,
            "status": "running",
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "started_at": time.time(),
            "heartbeat_at": time.time(),
            "job_dir": str(jdir),
            "progress": {"total": 3, "finished": 1, "done": 1},
            "request": {"output_dir": "/x", "cases": [], "problems": []},
            **extra,
        },
    )
    return jdir


def test_waits_for_the_job_slot(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another running job of this stack holds the slot: nothing starts, no job_id."""
    monkeypatch.setenv(batch.JOBS_ENV, "1")
    _state(_jobs.registry(ws / "out"), "bodycomp-other-12345678")
    result = batch.measure_body_composition_batch(str(ws / "out"), cases_path=str(_three(ws)))
    assert result["status"] == batch.WAITING
    assert result["job_id"] is None
    assert result["retry_call"]["tool"] == batch.TOOL


def test_nothing_to_do_when_every_case_is_done(ws: Path, fake: FakeTotalSegmentator) -> None:
    """A finished batch is not started again."""
    table = _three(ws)
    _run_all(batch.prepare_batch(str(ws / "out"), cases_path=str(table)))
    result = batch.measure_body_composition_batch(str(ws / "out"), cases_path=str(table))
    assert result["status"] == "nothing_to_do"
    assert result["job_id"] is None


def test_status_and_stop_accept_the_core_job_id(ws: Path) -> None:
    """The MedMCP job id finds the batch, in status and in stop."""
    reg = _jobs.registry(ws / "out")
    jdir = _state(
        reg,
        "bodycomp-out-12345678",
        core_job_id="core-42",
        pid=None,
        hostname="another-container",
        heartbeat_at=time.time() - 600,
    )
    status = batch.body_composition_batch_status("core-42")
    assert status["job_id"] == "bodycomp-out-12345678"
    assert status["runs_in"] == "MedMCP background job"
    assert status["status"] == "interrupted"  # another container, no recent heartbeat
    stopped = batch.stop_body_composition_batch("core-42")
    assert stopped == {**stopped, "job_id": "bodycomp-out-12345678", "status": "interrupted"}
    with pytest.raises(FileNotFoundError, match="bodycomp-out-12345678"):
        batch.body_composition_batch_status("nope")
    assert (jdir / _jobs.STATE_FILE).is_file()


def test_job_entrypoint_refuses_what_the_tool_refuses(
    ws: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bad arguments end the job with exit code 1 or 2 before anything runs."""
    assert job.call("measure_body_composition_batch", "not json") == 2
    assert job.call("segment_anatomy", "{}") == 2
    code = job.call(
        "measure_body_composition_batch",
        json.dumps({"output_dir": str(ws / "out"), "cases_path": str(ws / "nope.csv")}),
    )
    assert code == 1
    assert "refused" in capsys.readouterr().err


def test_job_runs_a_case_in_its_own_process(ws: Path, fake: FakeTotalSegmentator) -> None:
    """The ``case`` subcommand runs one case of the request the job wrote."""
    request = batch.prepare_batch(str(ws / "out"), cases_path=str(_three(ws)))
    jdir = ws / "jobdir"
    _jobs.write_json(jdir / job.REQUEST_FILE, request)
    assert job.run_one_case(jdir, "p2") == 0
    assert batch.read_case(ws / "out" / "p2") is not None
    assert job.run_one_case(jdir, "nobody") == 2
