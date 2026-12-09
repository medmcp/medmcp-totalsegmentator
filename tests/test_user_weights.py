"""Licence-gated tissue tasks: the user's own weights, never a licence number in a tool.

Inference is faked at the subprocess boundary, as in test_segmentation. What is tested
is what this package decides: where it looks, what it reports when something is
missing, what it hands the runner, and that a licence number never reaches a result.
"""

import json
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from medmcp_totalsegmentator.tools import _catalog, _run_totalseg, _user_weights, _workspace
from medmcp_totalsegmentator.tools.catalog import find_structures
from medmcp_totalsegmentator.tools.segmentation import segment_anatomy
from tests.test_segmentation import _fake_run  # pyright: ignore[reportPrivateUsage]

FAKE_NUMBER = "aca_ABCDEFGH123456"  # shaped like a licence number; not a real one


@pytest.fixture(autouse=True)
def _pinned_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    """Pin the workspace: CI runners have extra mounts that detection would pick up."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))


@pytest.fixture
def volume(tmp_path: Path) -> Path:
    """A stand-in NIfTI file; inference is faked."""
    path = tmp_path / "ct.nii.gz"
    path.write_bytes(b"not-a-real-nifti")
    return path


@pytest.fixture
def user_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The user-weights folder, pointed to by the override variable."""
    root = tmp_path / "ws" / ".medmcp-workspace" / "models" / "totalsegmentator"
    monkeypatch.setenv(_user_weights.ENV_OVERRIDE, str(root))
    return root


def _install(root: Path, task: str = "tissue_types") -> None:
    fold = (
        root
        / "nnunet"
        / "results"
        / _catalog.user_weights_folder(task)
        / "nnUNetTrainer__nnUNetPlans__3d_fullres"
        / "fold_0"
    )
    fold.mkdir(parents=True)
    (fold / "checkpoint_final.pth").write_bytes(b"x")
    (root / "config.json").write_text("{}")


def _no_run(*_: Any, **__: Any) -> Any:
    raise AssertionError("nothing may be started without the user's weights")


def test_missing_weights_return_instructions(
    volume: Path, user_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing weights return instructions."""
    monkeypatch.setattr(subprocess, "run", _no_run)
    result = segment_anatomy(volume, task="tissue_types")
    assert result["status"] == "weights_required"
    assert result["segmentation_path"] is None
    message = result["message"]
    assert "totalseg_set_license -l <your licence number>" in message
    assert "totalseg_download_weights -t tissue_types" in message
    assert f"TotalSegmentator=={_user_weights.totalseg_version()}" in message
    assert str(user_dir) in message
    assert "Dataset481_tissue_1559subj" in message
    assert "config.json" in message
    assert "Never ask the user for the licence number" in result["_render"]


def test_no_workspace_names_the_default_location(
    volume: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No workspace names the default location."""
    monkeypatch.delenv(_user_weights.ENV_OVERRIDE, raising=False)
    monkeypatch.delenv("MEDMCP_WORKSPACE", raising=False)
    monkeypatch.setattr(_user_weights, "workspace_root", lambda: None)
    result = segment_anatomy(volume, task="tissue_4_types")
    assert result["status"] == "weights_required"
    assert "<workspace>/.medmcp-workspace/models/totalsegmentator" in result["message"]


def test_workspace_default_location(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Workspace default location."""
    monkeypatch.delenv(_user_weights.ENV_OVERRIDE, raising=False)
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    expected = tmp_path / ".medmcp-workspace" / "models" / "totalsegmentator"
    assert _user_weights.user_dir() == expected
    assert not expected.exists()


def test_weights_set_up_before_the_convention_are_still_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder in the old place is read where it is, and never moved."""
    monkeypatch.delenv(_user_weights.ENV_OVERRIDE, raising=False)
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    legacy = tmp_path / ".medmcp" / "models" / "totalsegmentator"
    _install(legacy)
    assert _user_weights.find_user_weights("tissue_types") == legacy
    assert (legacy / "config.json").is_file()
    assert not (tmp_path / ".medmcp-workspace").exists()

    current = tmp_path / ".medmcp-workspace" / "models" / "totalsegmentator"
    _install(current)
    assert _user_weights.find_user_weights("tissue_types") == current


def test_weights_without_config_are_not_enough(user_dir: Path) -> None:
    """Weights without config are not enough."""
    _install(user_dir)
    (user_dir / "config.json").unlink()
    with pytest.raises(_user_weights.UserWeightsMissingError, match=r"config\.json"):
        _user_weights.find_user_weights("tissue_types")


def test_installed_weights_are_handed_to_the_runner(
    volume: Path, user_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Installed weights are handed to the runner."""
    _install(user_dir)
    captured: dict[str, Any] = {}
    monkeypatch.setattr(subprocess, "run", _fake_run(captured, write_statistics=False))
    result = segment_anatomy(volume, task="tissue_types", output_dir=tmp_path / "out")
    assert result["status"] == "ok"
    assert result["num_structures"] == 3
    assert captured["request"]["task"] == "tissue_types"
    assert captured["request"]["totalseg_home"] == str(user_dir)


def test_bundled_tasks_use_the_image_weights(
    volume: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bundled tasks use the image weights."""
    captured: dict[str, Any] = {}
    monkeypatch.setattr(subprocess, "run", _fake_run(captured, write_statistics=False))
    segment_anatomy(volume, task="body", output_dir=tmp_path / "out")
    assert captured["request"]["totalseg_home"] is None


def test_rejected_licence_is_reported_without_the_number(
    volume: Path, user_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rejected licence is reported without the number."""
    _install(user_dir)
    stderr = f"ERROR: Invalid license number ({FAKE_NUMBER}). Please check your license number."
    monkeypatch.setattr(subprocess, "run", _fake_run({}, returncode=1, stderr=stderr))
    result = segment_anatomy(volume, task="tissue_types")
    assert result["status"] == "licence_invalid"
    assert FAKE_NUMBER not in json.dumps(result)
    assert "<licence number removed>" in result["message"]


def test_other_failures_never_quote_a_licence_number(
    volume: Path, user_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Other failures never quote a licence number."""
    _install(user_dir)
    stderr = f"CUDA out of memory while running for {FAKE_NUMBER}"
    monkeypatch.setattr(subprocess, "run", _fake_run({}, returncode=1, stderr=stderr))
    with pytest.raises(RuntimeError) as info:
        segment_anatomy(volume, task="tissue_types")
    assert FAKE_NUMBER not in str(info.value)
    assert "out of memory" in str(info.value)


def test_redaction_keeps_ordinary_text() -> None:
    """Redaction keeps ordinary text."""
    text = (
        "Dataset481_tissue_1559subj in /tmp/medmcp_totalseg_x/ok; "
        "i.pin_memory() for i in item.values(); get_checkpoint_name(); set_license_number"
    )
    assert _user_weights.redact_licence(text) == text


def test_runner_points_upstream_at_the_user_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner uses a per-run copy of the config and the user's weights folder."""
    monkeypatch.setenv("TOTALSEG_HOME_DIR", "/opt/totalsegmentator")
    monkeypatch.delenv("TOTALSEG_WEIGHTS_PATH", raising=False)
    _install(tmp_path)
    with _run_totalseg._totalseg_home(str(tmp_path)):  # pyright: ignore[reportPrivateUsage]
        home = Path(os.environ["TOTALSEG_HOME_DIR"])
        assert home != tmp_path
        assert (home / "config.json").read_text() == "{}"
        assert os.environ["TOTALSEG_WEIGHTS_PATH"] == str(tmp_path / "nnunet" / "results")
    assert not home.exists()
    assert os.environ["TOTALSEG_HOME_DIR"] == "/opt/totalsegmentator"
    assert "TOTALSEG_WEIGHTS_PATH" not in os.environ


def test_a_run_leaves_the_users_config_byte_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upstream's config writes (counter, telemetry switch) never reach the user's file."""
    config: Any = pytest.importorskip("totalsegmentator.config")

    original = json.dumps({"license_number": FAKE_NUMBER, "send_usage_stats": True}).encode()
    _install(tmp_path)
    (tmp_path / "config.json").write_bytes(original)
    monkeypatch.delenv("TOTALSEG_HOME_DIR", raising=False)
    with _run_totalseg._totalseg_home(str(tmp_path)):  # pyright: ignore[reportPrivateUsage]
        _run_totalseg._silence_usage_stats()  # pyright: ignore[reportPrivateUsage]
        config.set_config_key("prediction_counter", 7)
        assert config.get_config_key("send_usage_stats") is False
    assert (tmp_path / "config.json").read_bytes() == original


def test_first_use_records_the_weights_and_later_changes_are_refused(user_dir: Path) -> None:
    """Hashes are recorded on first use; a changed checkpoint is refused afterwards."""
    _install(user_dir)
    note = _user_weights.verify_user_weights("tissue_types", user_dir)
    assert note is not None
    assert "First use" in note
    marker = json.loads((user_dir / _user_weights.MARKER_FILE).read_text())
    folder = _catalog.user_weights_folder("tissue_types")
    files = marker[folder]["files"]
    assert list(files) == ["nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth"]
    assert _user_weights.verify_user_weights("tissue_types", user_dir) is None
    checkpoint = next((user_dir / "nnunet").rglob("checkpoint_final.pth"))
    checkpoint.write_bytes(b"swapped")
    with pytest.raises(_user_weights.UserWeightsChangedError, match=r"checkpoint_final\.pth"):
        _user_weights.verify_user_weights("tissue_types", user_dir)
    (user_dir / _user_weights.MARKER_FILE).unlink()
    assert _user_weights.verify_user_weights("tissue_types", user_dir) is not None


def test_changed_weights_return_weights_changed(
    volume: Path, user_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """segment_anatomy reports changed weights without running anything."""
    _install(user_dir)
    _user_weights.verify_user_weights("tissue_types", user_dir)
    next((user_dir / "nnunet").rglob("checkpoint_final.pth")).write_bytes(b"swapped")
    monkeypatch.setattr(subprocess, "run", _no_run)
    result = segment_anatomy(volume, task="tissue_types")
    assert result["status"] == "weights_changed"
    assert result["segmentation_path"] is None


def test_tissue_tasks_stay_out_of_the_image() -> None:
    """Tissue tasks stay out of the image."""
    for task in _catalog.USER_LICENCE_TASKS:
        assert task in _catalog.EXCLUDED_TASKS
        assert not _catalog.is_bundled(task)
    ids = set(_catalog.weight_dataset_ids())
    assert not ids & {481, 485}


def test_find_structures_says_how_to_get_tissue_types() -> None:
    """Find structures says how to get tissue types."""
    result = find_structures("skeletal_muscle")
    hits = [u for u in result["unavailable"] if u.startswith("tissue_types")]
    assert hits and "own licence" in hits[0]


def test_workspace_mount_detection(tmp_path: Path) -> None:
    """Workspace mount detection."""
    ws = tmp_path / "ws"
    ws.mkdir()
    lines: Sequence[str] = (
        "22 1 0:21 / / rw - overlay overlay rw",
        f"30 22 259:2 /data {ws} rw,relatime - ext4 /dev/nvme0n1p2 rw",
        "31 22 0:5 / /proc rw - proc proc rw",
        "32 22 259:2 /x /opt/src ro - ext4 /dev/nvme0n1p2 rw",
    )
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text("\n".join(lines) + "\n")
    assert _workspace.detect_workspace_mount(mountinfo) == ws
