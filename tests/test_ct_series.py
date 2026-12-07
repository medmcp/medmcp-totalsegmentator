"""check_ct_series: labels from dcm2niix sidecars, on synthetic headers."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
import pytest

from medmcp_totalsegmentator.tools.ct_series import check_ct_series, kernel_class

# nibabel ships no stubs.
_save = cast(Callable[[Any, Any], None], nib.save)  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize(
    ("kernel", "expected"),
    [
        ("B08s", "very_smooth"),
        ("B31f", "soft_tissue"),
        ("Br40d", "soft_tissue"),
        ("B70s", "sharp"),
        ("STANDARD", "soft_tissue"),
        ("SOFT", "soft_tissue"),
        ("LUNG", "sharp"),
        ("BONE", "sharp"),
        ("C", "soft_tissue"),
        ("L", "sharp"),
        ("FC08", "soft_tissue"),
        ("FC51", "sharp"),
        ("", "unknown"),
        (None, "unknown"),
        ("XYZ", "unknown"),
    ],
)
def test_kernel_classes(kernel: str | None, expected: str) -> None:
    """Kernel classes."""
    assert kernel_class(kernel) == expected


def _series(folder: Path, name: str, sidecar: dict[str, Any] | None, slice_mm: float = 2.5) -> Path:
    path = folder / f"{name}.nii.gz"
    _save(nib.Nifti1Image(np.zeros((8, 8, 4), np.int16), np.diag([0.8, 0.8, slice_mm, 1.0])), path)
    if sidecar is not None:
        (folder / f"{name}.json").write_text(json.dumps(sidecar))
    return path


def test_verdicts_and_preferred(tmp_path: Path) -> None:
    """Verdicts and preferred."""
    original = ["ORIGINAL", "PRIMARY", "AXIAL"]
    diag_soft = _series(
        tmp_path,
        "chest",
        {
            "SeriesDescription": "CHEST",
            "StudyDescription": "CT THORAX W/CONTRAST",
            "ConvolutionKernel": "STANDARD",
            "XRayTubeCurrent": 400,
            "ImageType": original,
        },
    )
    diag_lung = _series(
        tmp_path,
        "chest_lung",
        {
            "SeriesDescription": "Recon 2: CHEST",
            "ConvolutionKernel": "LUNG",
            "XRayTubeCurrent": 400,
            "ImageType": original,
        },
        slice_mm=1.25,
    )
    ac = _series(
        tmp_path,
        "atten",
        {
            "SeriesDescription": "CT Atten Cor Head IN",
            "StudyDescription": "PET/CT NSCLC INITIAL",
            "ConvolutionKernel": "SOFT",
            "XRayTubeCurrent": 90,
            "ImageType": original,
        },
        slice_mm=3.27,
    )
    hybrid = _series(
        tmp_path,
        "soft",
        {
            "SeriesDescription": "CT Soft",
            "StudyDescription": "PET/CT NSCLC RESTAGING",
            "ConvolutionKernel": "SOFT",
            "XRayTubeCurrent": 79,
            "ImageType": original,
        },
    )
    smooth = _series(
        tmp_path,
        "thorax",
        {"SeriesDescription": "Thorax 5.0", "ConvolutionKernel": "B08s", "ImageType": original},
        slice_mm=5.0,
    )
    fused = _series(
        tmp_path,
        "fused",
        {"SeriesDescription": "FUSED TRANSAXIALS", "ImageType": ["DERIVED", "SECONDARY", "OTHER"]},
    )
    planning = _series(
        tmp_path,
        "plan",
        {
            "SeriesDescription": "TREATMENT PLANNING CHEST",
            "ConvolutionKernel": "STANDARD",
            "XRayTubeCurrent": 240,
            "ImageType": original,
        },
    )
    bare = _series(tmp_path, "bare", None)

    paths = [diag_lung, ac, hybrid, smooth, fused, planning, bare, diag_soft]
    result = check_ct_series(paths)
    verdicts = {Path(s["path"]).name: s["verdict"] for s in result["series"]}
    assert verdicts == {
        "chest_lung.nii.gz": "diagnostic_candidate",
        "atten.nii.gz": "attenuation_correction_likely",
        "soft.nii.gz": "attenuation_correction_likely",
        "thorax.nii.gz": "attenuation_correction_likely",
        "fused.nii.gz": "derived",
        "plan.nii.gz": "radiotherapy_planning_likely",
        "bare.nii.gz": "unclear",
        "chest.nii.gz": "diagnostic_candidate",
    }
    # The soft-tissue reconstruction wins over the thinner lung one.
    assert result["preferred"] == str(diag_soft)
    assert result["counts"]["attenuation_correction_likely"] == 3
    lung = next(s for s in result["series"] if s["path"] == str(diag_lung))
    assert any("sharp kernel" in n for n in lung["notes"])


def test_missing_file_raises(tmp_path: Path) -> None:
    """Missing file raises."""
    with pytest.raises(FileNotFoundError):
        check_ct_series([tmp_path / "nope.nii.gz"])


def test_dcm2niix_resampled_copy_uses_its_series_sidecar(tmp_path: Path) -> None:
    """An ``_Eq_1`` copy (no sidecar of its own) is read with its series' sidecar."""
    meta = {
        "SeriesDescription": "CT Atten Cor Head IN",
        "ConvolutionKernel": "SOFT",
        "ImageType": ["ORIGINAL", "PRIMARY", "AXIAL"],
    }
    _series(tmp_path, "atten", meta)
    copy = _series(tmp_path, "atten_Eq_1", None)
    result = check_ct_series([copy])
    assert result["series"][0]["verdict"] == "attenuation_correction_likely"
