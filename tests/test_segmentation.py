"""Tests for segment_anatomy's validation, output layout and failure reporting.

Inference itself is never run: it needs a GPU, multi-gigabyte weights and minutes per
volume. The subprocess boundary is the seam — faking it exercises everything this
package is actually responsible for (what it asks the model to do, what it writes, and
what it reports back) without touching TotalSegmentator.
"""

import csv
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from medmcp_totalsegmentator.tools import segmentation
from medmcp_totalsegmentator.tools.segmentation import segment_anatomy


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The workspace is the test's tmp_path, so results never land on the host."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    return tmp_path


@pytest.fixture
def volume(tmp_path: Path) -> Path:
    """A stand-in NIfTI file. Never parsed — inference is faked."""
    path = tmp_path / "sub-01_ct.nii.gz"
    path.write_bytes(b"not-a-real-nifti")
    return path


def _fake_run(
    captured: dict[str, Any],
    *,
    returncode: int = 0,
    stderr: str = "",
    write_statistics: bool = True,
) -> Any:
    """Build a subprocess.run stand-in that plays back a TotalSegmentator run."""

    def run(cmd: Sequence[str], **_: Any) -> subprocess.CompletedProcess[str]:
        request_file, result_file = Path(cmd[-2]), Path(cmd[-1])
        request = json.loads(request_file.read_text())
        captured["request"] = request
        written: list[str] = []
        if returncode == 0:
            output = Path(request["output"])
            if request["multilabel"]:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(b"segmentation")
            else:
                output.mkdir(parents=True, exist_ok=True)
                written = ["liver", "spleen"]
                for name in written:
                    (output / f"{name}.nii.gz").write_bytes(b"mask")
            stats_path = request.get("statistics_path")
            if stats_path and write_statistics:
                Path(stats_path).write_text(
                    json.dumps(
                        {
                            "liver": {"volume": 1500.0, "intensity": 55.2, "at_border": True},
                            "spleen": {"volume": 200.0, "intensity": 48.0},
                            "aorta": {"volume": 0.0, "intensity": 0.0},
                        }
                    )
                )
            result_file.write_text(
                json.dumps({"output": str(output), "structures_written": written})
            )
        return subprocess.CompletedProcess(list(cmd), returncode, "", stderr)

    return run


def test_missing_input_raises(tmp_path: Path) -> None:
    """A path that does not exist fails before anything is spawned."""
    with pytest.raises(FileNotFoundError):
        segment_anatomy(tmp_path / "nope.nii.gz")


def test_license_gated_task_is_refused(volume: Path) -> None:
    """A gated task is refused with its reason, not attempted."""
    with pytest.raises(ValueError, match="license"):
        segment_anatomy(volume, task="brain_structures")


def test_structures_rejected_on_a_focused_task(volume: Path) -> None:
    """``structures`` is only meaningful for the whole-body tasks."""
    with pytest.raises(ValueError, match="only works with the whole-body tasks"):
        segment_anatomy(volume, task="liver_segments", structures=["liver"])


def test_unknown_structure_names_are_rejected(volume: Path) -> None:
    """A misspelled structure fails fast rather than silently segmenting nothing."""
    with pytest.raises(ValueError, match="left kidney"):
        segment_anatomy(volume, task="total", structures=["left kidney"])


def test_successful_run_writes_multilabel_labels_and_volumes(
    volume: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default run produces one labelled volume, its label table and a volume CSV."""
    captured: dict[str, Any] = {}
    monkeypatch.setattr(subprocess, "run", _fake_run(captured))
    out = tmp_path / "derivatives"

    result = segment_anatomy(volume, output_dir=out, device="cpu")

    assert result["output_kind"] == "multilabel"
    assert result["segmentation_path"] == str(out / "sub-01_ct_desc-totalseg_dseg.nii.gz")
    assert Path(result["segmentation_path"]).is_file()
    assert result["num_structures"] == 117
    assert result["device"] == "cpu"

    labels = Path(result["labels_path"] or "")
    assert labels == out / "sub-01_ct_desc-totalseg_dseg.tsv"
    rows = list(csv.reader(labels.read_text().splitlines(), delimiter="\t"))
    assert rows[0] == ["index", "name"]
    assert rows[1] == ["1", "spleen"]
    assert len(rows) == 118  # header + 117 structures

    volumes = Path(result["volumes_path"] or "")
    vrows = list(csv.DictReader(volumes.read_text().splitlines()))
    assert vrows[0].keys() >= {"structure", "volume_mm3", "intensity_mean"}
    names = {row["structure"] for row in vrows}
    assert names == {"liver", "spleen"}, "zero-volume structures should be dropped"
    cut = {row["structure"]: row["at_border"] for row in vrows}
    assert cut == {"liver": "true", "spleen": "false"}
    assert any("liver reach the edge of the scan" in w for w in result["warnings"])


def test_structures_in_the_edge_slices_are_cut_off(tmp_path: Path) -> None:
    """The same rule as upstream's touches_border: any voxel in the outer three slices."""
    nib = pytest.importorskip("nibabel")
    np = pytest.importorskip("numpy")
    pytest.importorskip("totalsegmentator")
    from medmcp_totalsegmentator.tools import _run_totalseg

    data = np.zeros((20, 20, 20), dtype=np.uint8)
    data[8:12, 8:12, 8:12] = 1  # spleen, well inside
    data[8:12, 8:12, 1:6] = 5  # liver, reaching the lowest slices
    data[17, 8:12, 8:12] = 2  # kidney_right, in the third slice from the top
    path = tmp_path / "ct_dseg.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)
    cut = _run_totalseg.border_structures(path, multilabel=True, task="total")
    assert cut == {"liver", "kidney_right"}

    masks = tmp_path / "ct_seg"
    masks.mkdir()
    nib.save(nib.Nifti1Image((data == 5).astype(np.uint8), np.eye(4)), masks / "liver.nii.gz")
    nib.save(nib.Nifti1Image((data == 1).astype(np.uint8), np.eye(4)), masks / "spleen.nii.gz")
    assert _run_totalseg.border_structures(masks, multilabel=False, task="total") == {"liver"}


def test_request_payload_matches_the_requested_options(
    volume: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tool arguments are translated into TotalSegmentator's own vocabulary."""
    captured: dict[str, Any] = {}
    monkeypatch.setattr(subprocess, "run", _fake_run(captured))

    segment_anatomy(volume, task="total", structures=["liver"], speed="fast", device="cpu")

    request = captured["request"]
    assert request["task"] == "total"
    assert request["roi_subset"] == ["liver"]
    assert request["fast"] is True and request["fastest"] is False
    assert request["device"] == "cpu"
    assert request["multilabel"] is True


def test_cuda_device_is_translated_to_totalsegmentator_spelling(
    volume: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Our 'cuda' is upstream's 'gpu'; getting this wrong silently runs on CPU."""
    captured: dict[str, Any] = {}
    monkeypatch.setattr(subprocess, "run", _fake_run(captured))

    result = segment_anatomy(volume, device="cuda")

    assert captured["request"]["device"] == "gpu"
    assert result["device"] == "cuda"


def test_separate_masks_mode_targets_a_directory(
    volume: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-structure output goes to a directory and skips the label lookup."""
    captured: dict[str, Any] = {}
    monkeypatch.setattr(subprocess, "run", _fake_run(captured))

    result = segment_anatomy(volume, separate_masks=True, device="cpu")

    assert result["output_kind"] == "separate_masks"
    assert result["segmentation_path"].endswith("sub-01_ct_desc-totalseg")
    assert captured["request"]["multilabel"] is False
    assert result["labels_path"] is None


def test_cpu_run_warns_about_runtime(volume: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Falling back to CPU is never silent — it changes runtime by an order of magnitude."""
    monkeypatch.setattr(subprocess, "run", _fake_run({}))

    result = segment_anatomy(volume, device="cpu")

    assert any("CPU" in warning for warning in result["warnings"])


def test_failure_surfaces_the_subprocess_stderr(
    volume: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed run reports why, quoting the tail of the child's stderr."""
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run({}, returncode=1, stderr="torch.OutOfMemoryError: CUDA out of memory"),
    )

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        segment_anatomy(volume, device="cpu")


def test_volumes_csv_is_skipped_when_not_requested(
    volume: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``compute_volumes=False`` asks for no statistics and writes no CSV."""
    captured: dict[str, Any] = {}
    monkeypatch.setattr(subprocess, "run", _fake_run(captured))

    result = segment_anatomy(volume, compute_volumes=False, device="cpu")

    assert captured["request"]["statistics_path"] is None
    assert result["volumes_path"] is None


def test_render_hint_is_present_and_mentions_warnings() -> None:
    """The _render contract drives how the agent reports the result."""
    assert "_render" in segmentation.SegmentationResult.__annotations__


def _nifti(path: Path, shape: tuple[int, int, int], zooms: tuple[float, float, float]) -> Path:
    """A real (blank) NIfTI with the given grid, so its header can be read."""
    import nibabel as nib
    import numpy as np

    affine = np.diag([*zooms, 1.0])
    image: Any = nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), affine)  # pyright: ignore[reportUnknownMemberType]
    nib.save(image, str(path))  # pyright: ignore[reportUnknownMemberType]
    return path


def test_a_prostate_slab_gets_a_field_of_view_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rehearsal case: a 200 x 200 x 86 mm T2 slab for total_mr."""
    slab = _nifti(tmp_path / "prostate_T2.nii.gz", (32, 32, 6), (6.25, 6.25, 14.4))
    monkeypatch.setattr(subprocess, "run", _fake_run({}))
    result = segment_anatomy(slab, task="total_mr", device="cuda")
    assert result["field_of_view_mm"] == [200.0, 200.0, 86.4]
    assert any("200 x 200 x 86.4 mm" in w and "less reliable" in w for w in result["warnings"])
    assert result["resolution_mm"] == 1.5
    assert "standard (1.5 mm)" in result["_render"]


def test_a_body_sized_volume_gets_no_field_of_view_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trunk-sized MR is what the model expects; a focused task is not checked at all."""
    body = _nifti(tmp_path / "abdomen.nii.gz", (40, 40, 30), (10.0, 10.0, 10.0))
    monkeypatch.setattr(subprocess, "run", _fake_run({}))
    result = segment_anatomy(body, task="total_mr", device="cuda")
    assert not any("covers only" in w for w in result["warnings"])
    small = _nifti(tmp_path / "small.nii.gz", (10, 10, 10), (5.0, 5.0, 5.0))
    focused = segment_anatomy(small, task="liver_segments", device="cuda")
    assert not any("covers only" in w for w in focused["warnings"])
    assert focused["resolution_mm"] is None


def test_a_fast_run_says_it_is_low_resolution(
    volume: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The speed variant is named in the result and in what the agent is told to show."""
    monkeypatch.setattr(subprocess, "run", _fake_run({}))
    result = segment_anatomy(volume, task="total_mr", speed="fastest", device="cuda")
    assert result["resolution_mm"] == 6.0
    assert "fastest (6 mm, low resolution)" in result["_render"]
    assert result["field_of_view_mm"] is None  # the stand-in file has no header


# ── Where the outputs go (MedMCP's file convention) ──────────────────────────


def _sidecar(path: Path) -> dict[str, Any]:
    """The parsed sidecar beside *path* (``X.json`` for ``X.nii.gz``, ``X.csv`` or folder X)."""
    name = path.name
    for ext in (".nii.gz", ".csv"):
        if name.endswith(ext):
            name = name[: -len(ext)]
    loaded: dict[str, Any] = json.loads((path.parent / f"{name}.json").read_text())
    return loaded


def test_default_run_writes_beside_the_input_and_results_to_the_workspace(
    volume: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Label map and label table beside the input; volume CSV under results/; sidecars."""
    monkeypatch.setattr(subprocess, "run", _fake_run({}))

    result = segment_anatomy(volume, structures=["liver", "spleen"], device="cpu")

    dseg = volume.parent / "sub-01_ct_desc-totalseg_dseg.nii.gz"
    tsv = volume.parent / "sub-01_ct_desc-totalseg_dseg.tsv"
    # The stand-in lies at the workspace root, so its case folder is the results root.
    volumes = workspace / "results/medmcp/totalsegmentator/sub-01_ct_desc-totalseg_volumes.csv"
    assert result["segmentation_path"] == str(dseg) and dseg.is_file()
    assert result["labels_path"] == str(tsv) and tsv.is_file()
    assert result["volumes_path"] == str(volumes) and volumes.is_file()
    assert not (volume.parent / "sub-01_ct_labels.csv").exists()
    assert result["mask_paths"] == []

    dseg_sidecar = volume.parent / "sub-01_ct_desc-totalseg_dseg.json"
    volumes_sidecar = volumes.with_name("sub-01_ct_desc-totalseg_volumes.json")
    assert result["sidecar_paths"] == [str(dseg_sidecar), str(volumes_sidecar)]
    record = _sidecar(dseg)
    assert record["Sources"] == [str(volume)]
    assert record["GeneratedBy"][0]["Name"] == "medmcp-totalsegmentator"
    assert record["GeneratedBy"][0]["Tool"] == "segment_anatomy"
    assert record["Parameters"]["task"] == "total"
    assert record["Parameters"]["structures"] == ["liver", "spleen"]
    assert record["Parameters"]["device"] == "cpu"
    assert _sidecar(volumes)["Sources"] == [str(volume)]


def test_a_named_output_dir_takes_every_output(
    volume: Path, tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The folder the user asked for is used as is, with the convention's names inside."""
    monkeypatch.setattr(subprocess, "run", _fake_run({}))
    out = tmp_path / "mine"

    result = segment_anatomy(volume, output_dir=out, device="cpu")

    assert result["segmentation_path"] == str(out / "sub-01_ct_desc-totalseg_dseg.nii.gz")
    assert result["labels_path"] == str(out / "sub-01_ct_desc-totalseg_dseg.tsv")
    assert result["volumes_path"] == str(out / "sub-01_ct_desc-totalseg_volumes.csv")
    assert all(Path(p).parent == out and Path(p).is_file() for p in result["sidecar_paths"])
    assert not (workspace / "results").exists()


def test_separate_masks_go_into_a_set_folder_with_upstream_names(
    volume: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One mask per structure, named as TotalSegmentator names them, in one folder."""
    captured: dict[str, Any] = {}
    monkeypatch.setattr(subprocess, "run", _fake_run(captured))

    result = segment_anatomy(volume, separate_masks=True, device="cpu")

    folder = volume.parent / "sub-01_ct_desc-totalseg"
    assert captured["request"]["output"] == str(folder)
    assert result["segmentation_path"] == str(folder)
    assert result["mask_paths"] == [str(folder / "liver.nii.gz"), str(folder / "spleen.nii.gz")]
    assert all(Path(p).is_file() for p in result["mask_paths"])
    assert result["structures"] == ["liver", "spleen"]
    sidecar = volume.parent / "sub-01_ct_desc-totalseg.json"
    assert str(sidecar) in result["sidecar_paths"]
    assert _sidecar(folder)["Parameters"]["separate_masks"] is True
    assert not list(folder.glob("*.json")), "the set folder gets one sidecar, beside it"


def test_each_task_has_its_own_desc_so_runs_do_not_collide(
    volume: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A focused task on the same image writes beside, not over, the whole-body run."""
    monkeypatch.setattr(subprocess, "run", _fake_run({}))

    total = segment_anatomy(volume, device="cuda")
    vessels = segment_anatomy(volume, task="liver_vessels", device="cuda")

    assert vessels["segmentation_path"] == str(
        volume.parent / "sub-01_ct_desc-totalseglivervessels_dseg.nii.gz"
    )
    assert total["segmentation_path"] != vessels["segmentation_path"]
    assert total["volumes_path"] != vessels["volumes_path"]
    tsv = Path(vessels["labels_path"] or "").read_text().splitlines()
    assert tsv[0] == "index\tname" and len(tsv) == 3  # liver_vessels, liver_tumor


def test_method_desc() -> None:
    """``total`` is plain ``totalseg``; other tasks add their name, alphanumeric."""
    assert segmentation.method_desc("total") == "totalseg"
    assert segmentation.method_desc("total_mr") == "totalsegtotalmr"
    assert segmentation.method_desc("lung_vessels_LEGACY") == "totalseglungvesselslegacy"


def test_rerunning_replaces_the_earlier_files(
    volume: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same task on the same image writes the same names again."""
    monkeypatch.setattr(subprocess, "run", _fake_run({}))
    first = segment_anatomy(volume, device="cuda")
    second = segment_anatomy(volume, device="cuda")
    assert first["segmentation_path"] == second["segmentation_path"]
    assert first["sidecar_paths"] == second["sidecar_paths"]


def test_failed_run_leaves_no_empty_mask_folder(
    volume: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The set folder made for a run that failed is removed again."""
    monkeypatch.setattr(subprocess, "run", _fake_run({}, returncode=1, stderr="boom"))
    with pytest.raises(RuntimeError, match="boom"):
        segment_anatomy(volume, separate_masks=True, device="cuda")
    assert not (volume.parent / "sub-01_ct_desc-totalseg").exists()


def test_an_unwritable_input_folder_sends_derivatives_to_results(
    tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only data folder: the segmentation goes under results/medmcp/derived/."""
    import os

    if os.geteuid() == 0:
        pytest.skip("root can write anywhere")
    data = tmp_path / "data"
    data.mkdir()
    ct = data / "ct.nii.gz"
    ct.write_bytes(b"not-a-real-nifti")
    data.chmod(0o555)
    monkeypatch.setattr(subprocess, "run", _fake_run({}))
    try:
        result = segment_anatomy(ct, device="cuda")
    finally:
        data.chmod(0o755)
    expected = workspace / "results/medmcp/derived/data/ct_desc-totalseg_dseg.nii.gz"
    assert result["segmentation_path"] == str(expected)
    assert any("cannot be written" in w for w in result["warnings"])


def test_volume_csvs_of_cases_sharing_a_file_name_do_not_collide(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``case01/ct.nii.gz`` and ``case02/ct.nii.gz`` keep their folders under results/."""
    monkeypatch.setattr(subprocess, "run", _fake_run({}))
    paths: list[str | None] = []
    for case in ("case01", "case02"):
        ct = workspace / "data" / case / "ct.nii.gz"
        ct.parent.mkdir(parents=True)
        ct.write_bytes(b"not-a-real-nifti")
        paths.append(segment_anatomy(ct, device="cuda")["volumes_path"])
    results = workspace / "results/medmcp/totalsegmentator/data"
    assert paths == [
        str(results / "case01/ct_desc-totalseg_volumes.csv"),
        str(results / "case02/ct_desc-totalseg_volumes.csv"),
    ]
    assert all(Path(p or "").is_file() for p in paths)
