"""measure_body_composition on synthetic phantoms whose areas and HU are known exactly.

The phantom: a 64 x 64 x 40 CT with 1 x 1 mm pixels and 2 mm slices. A 48 x 48 mm
"body" of fat (-100 HU) holds a 24 x 24 mm block of muscle alternating 40 and 60 HU,
so every area, mean and SD below follows from the geometry. The "vertebrae" are
8 x 64 mm blocks beside the body (L3 over slices 10-20, L1 cut by the top).
"""

import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
import pytest

from medmcp_totalsegmentator.tools._masks import load_image
from medmcp_totalsegmentator.tools.body_composition import measure_body_composition

SHAPE = (64, 64, 40)
AFFINE = np.diag([1.0, 1.0, 2.0, 1.0])
MUSCLE = (slice(20, 44), slice(20, 44))
BODY = (slice(8, 56), slice(8, 56))
L3_SLICES = slice(10, 21)  # 11 slices, centre 15
L1_SLICES = slice(34, 40)  # reaches the last slice: cut off

# nibabel ships no stubs.
_save = cast(Callable[[Any, Any], None], nib.save)  # pyright: ignore[reportUnknownMemberType]


def _ct() -> Any:
    ct = np.full(SHAPE, -1000, dtype=np.int16)
    ct[BODY[0], BODY[1], :] = -100
    muscle = np.full((24, 24), 40, dtype=np.int16)
    muscle[:, 1::2] = 60
    ct[MUSCLE[0], MUSCLE[1], :] = muscle[:, :, None]
    return ct


def _labels() -> dict[str, Any]:
    vertebra_l3 = np.zeros(SHAPE, bool)
    vertebra_l3[56:64, :, L3_SLICES] = True
    vertebra_l1 = np.zeros(SHAPE, bool)
    vertebra_l1[56:64, :, L1_SLICES] = True
    muscle = np.zeros(SHAPE, bool)
    muscle[MUSCLE[0], MUSCLE[1], :] = True
    body = np.zeros(SHAPE, bool)
    body[BODY[0], BODY[1], :] = True
    return {
        "vertebrae_L3": vertebra_l3,
        "vertebrae_L1": vertebra_l1,
        "skeletal_muscle": muscle,
        "subcutaneous_fat": body & ~muscle,
        "body_trunc": body,
    }


def _write_multilabel(folder: Path, masks: dict[str, Any], affine: Any = AFFINE) -> Path:
    """A label map as segment_anatomy writes it: ``_dseg.nii.gz`` and its ``_dseg.tsv``."""
    data = np.zeros(SHAPE, dtype=np.uint8)
    rows = ["index\tname"]
    for label, (name, mask) in enumerate(masks.items(), start=1):
        data[mask & (data == 0)] = label
        rows.append(f"{label}\t{name}")
    path = folder / "ct_desc-totalseg_dseg.nii.gz"
    _save(nib.Nifti1Image(data, affine), path)
    (folder / "ct_desc-totalseg_dseg.tsv").write_text("\n".join(rows) + "\n")
    return path


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The workspace is the test's tmp_path, so results never land on the host."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    return tmp_path


@pytest.fixture
def ct(tmp_path: Path) -> Path:
    """The phantom CT."""
    path = tmp_path / "ct.nii.gz"
    _save(nib.Nifti1Image(_ct(), AFFINE), path)
    return path


def _tissue(result: dict[str, Any], level: str, name: str) -> dict[str, Any]:
    entry = next(e for e in result["levels"] if e["level"] == level)
    return next(t for t in entry["tissues"] if t["tissue"] == name)


def test_tissue_model_areas_and_hu_at_the_centre_slice(ct: Path, tmp_path: Path) -> None:
    """Tissue model areas and hu at the centre slice."""
    labels = _labels()
    labels.pop("body_trunc")
    seg = _write_multilabel(tmp_path, labels)

    result = measure_body_composition(ct, [seg], output_dir=tmp_path / "out")

    assert result["recommended_level"] == "L3"
    l3 = next(e for e in result["levels"] if e["level"] == "L3")
    assert l3["coverage"] == "full"
    assert l3["centre_slice"] == 15
    assert l3["centre_z_mm"] == 30.0
    muscle = _tissue(result, "L3", "skeletal_muscle")
    assert muscle["area_cm2"] == pytest.approx(24 * 24 / 100)
    assert muscle["mean_hu"] == 50.0
    expected_sd = float(np.std(np.tile([40.0, 60.0], 24 * 12), ddof=1))
    assert muscle["sd_hu"] == pytest.approx(round(expected_sd, 1))
    assert muscle["approximation"] is False
    fat = _tissue(result, "L3", "subcutaneous_fat")
    assert fat["area_cm2"] == pytest.approx((48 * 48 - 24 * 24) / 100)
    assert fat["mean_hu"] == -100.0
    assert not [w for w in result["warnings"] if "approximation" in w]


def test_cut_and_missing_levels_are_reported(ct: Path, tmp_path: Path) -> None:
    """Cut and missing levels are reported."""
    seg = _write_multilabel(tmp_path, _labels())
    result = measure_body_composition(ct, [seg], levels=["L1", "T12", "L3"])
    coverage = {e["level"]: e["coverage"] for e in result["levels"]}
    assert coverage == {"L1": "cut", "T12": "not_found", "L3": "full"}
    assert result["recommended_level"] == "L3"
    assert "L1: cut" in result["level_reason"]


def test_hu_window_excludes_out_of_range_voxels(tmp_path: Path) -> None:
    """Hu window excludes out of range voxels."""
    data = _ct()
    data[20:22, 20:44, :] = 300  # 48 muscle pixels outside -29..150 on every slice
    ct = tmp_path / "ct.nii.gz"
    _save(nib.Nifti1Image(data, AFFINE), ct)
    seg = _write_multilabel(tmp_path, _labels())

    windowed = _tissue(measure_body_composition(ct, [seg]), "L3", "skeletal_muscle")
    assert windowed["area_cm2"] == pytest.approx((24 * 24 - 48) / 100)
    assert windowed["mask_area_cm2"] == pytest.approx(24 * 24 / 100)

    raw = measure_body_composition(ct, [seg], apply_hu_window=False)
    assert _tissue(raw, "L3", "skeletal_muscle")["area_cm2"] == pytest.approx(24 * 24 / 100)


def test_slab_averages_area_over_its_slices(ct: Path, tmp_path: Path) -> None:
    """Slab averages area over its slices."""
    seg = _write_multilabel(tmp_path, _labels())
    result = measure_body_composition(ct, [seg], slab_mm=4.0)
    l3 = next(e for e in result["levels"] if e["level"] == "L3")
    assert l3["slices"] == 5
    muscle = _tissue(result, "L3", "skeletal_muscle")
    assert muscle["area_cm2"] == pytest.approx(24 * 24 / 100)
    assert muscle["n_voxels"] == 5 * 24 * 24


def test_body_cut_at_the_image_edge_is_flagged(tmp_path: Path) -> None:
    """Body cut at the image edge is flagged."""
    data = _ct()
    data[0:56, 8:56, :] = -100  # the body now reaches the first row
    data[MUSCLE[0], MUSCLE[1], :] = 50
    ct = tmp_path / "ct.nii.gz"
    _save(nib.Nifti1Image(data, AFFINE), ct)
    labels = _labels()
    labels.pop("body_trunc")
    seg = _write_multilabel(tmp_path, labels)

    result = measure_body_composition(ct, [seg])
    l3 = next(e for e in result["levels"] if e["level"] == "L3")
    assert l3["body_cut_in_plane"] is True
    assert l3["body_edge_contact_mm"] == pytest.approx(48.0)
    assert result["recommended_level"] is None
    assert any("touches the image edge" in w for w in result["warnings"])


def test_licence_free_fallbacks_are_labelled(ct: Path, tmp_path: Path) -> None:
    """Licence free fallbacks are labelled."""
    labels = _labels()
    muscle = labels.pop("skeletal_muscle")
    labels.pop("subcutaneous_fat")
    left = muscle.copy()
    left[32:, :, :] = False
    labels["psoas_major_left"] = left
    labels["psoas_major_right"] = muscle & ~left
    labels["body_trunc"] = labels.pop("body_trunc")  # written last: labels do not overlap
    seg = _write_multilabel(tmp_path, labels)

    result = measure_body_composition(ct, [seg])
    muscle_row = _tissue(result, "L3", "skeletal_muscle")
    assert muscle_row["approximation"] is True
    assert "abdominal_muscles" in muscle_row["source"]
    assert muscle_row["area_cm2"] == pytest.approx(24 * 24 / 100)
    fat = _tissue(result, "L3", "trunk_fat_by_hu")
    assert fat["approximation"] is True
    assert fat["area_cm2"] == pytest.approx((48 * 48 - 24 * 24) / 100)
    assert any("Licence-free approximations" in w for w in result["warnings"])


def test_folder_of_binary_masks_and_outputs(ct: Path, tmp_path: Path) -> None:
    """Folder of binary masks and outputs."""
    folder = tmp_path / "masks"
    folder.mkdir()
    for name, mask in _labels().items():
        _save(nib.Nifti1Image(mask.astype(np.uint8), AFFINE), folder / f"{name}.nii.gz")
    result = measure_body_composition(ct, [folder], output_dir=tmp_path / "out")

    rows = list(csv.DictReader(Path(result["csv_path"]).read_text().splitlines()))
    assert {r["tissue"] for r in rows if r["level"] == "L3"} == {
        "skeletal_muscle",
        "subcutaneous_fat",
    }
    overlay = load_image(result["overlay_path"])
    data: Any = np.asarray(overlay.dataobj)
    assert {int(v) for v in np.unique(data[:, :, 15])} == {0, 1, 2}
    assert not data[:, :, 14].any()  # only the measured slice carries labels
    labels = Path(result["labels_path"]).read_text().splitlines()
    assert labels[0] == "index\tname"


def test_head_foot_axis_need_not_be_the_last(tmp_path: Path) -> None:
    """A volume stored with S along the first axis gives the same answer."""
    perm = (2, 0, 1)
    affine = np.zeros((4, 4))
    affine[0, 1] = 1.0  # voxel axis 1 -> x
    affine[1, 2] = 1.0  # voxel axis 2 -> y
    affine[2, 0] = 2.0  # voxel axis 0 -> z, 2 mm
    affine[3, 3] = 1.0
    ct = tmp_path / "ct.nii.gz"
    _save(nib.Nifti1Image(np.transpose(_ct(), perm), affine), ct)
    data = np.zeros(SHAPE, np.uint8)
    names = ["vertebrae_L3", "skeletal_muscle"]
    labels = _labels()
    for i, name in enumerate(names, start=1):
        data[labels[name] & (data == 0)] = i
    _save(nib.Nifti1Image(np.transpose(data, perm), affine), tmp_path / "ct_dseg.nii.gz")
    (tmp_path / "ct_labels.csv").write_text("label,structure\n1,vertebrae_L3\n2,skeletal_muscle\n")

    result = measure_body_composition(ct, [tmp_path / "ct_dseg.nii.gz"], levels=["L3"])
    assert result["levels"][0]["centre_slice"] == 15
    assert _tissue(result, "L3", "skeletal_muscle")["area_cm2"] == pytest.approx(5.76)


def test_masks_on_another_grid_are_refused(ct: Path, tmp_path: Path) -> None:
    """Masks on another grid are refused."""
    seg = _write_multilabel(tmp_path, _labels(), affine=np.diag([1.0, 1.0, 2.5, 1.0]))
    with pytest.raises(ValueError, match="voxel grid"):
        measure_body_composition(ct, [seg])


def test_multilabel_without_lookup_is_refused(ct: Path, tmp_path: Path) -> None:
    """Multilabel without lookup is refused."""
    seg = _write_multilabel(tmp_path, _labels())
    (tmp_path / "ct_desc-totalseg_dseg.tsv").unlink()
    with pytest.raises(ValueError, match=r"no label table \(ct_desc-totalseg_dseg\.tsv\)"):
        measure_body_composition(ct, [seg])


def test_bad_hu_window_is_refused(ct: Path, tmp_path: Path) -> None:
    """Bad hu window is refused."""
    seg = _write_multilabel(tmp_path, _labels())
    with pytest.raises(ValueError, match="low < high"):
        measure_body_composition(ct, [seg], muscle_hu=[150, -29])


def test_stray_voxels_do_not_move_or_cut_a_vertebra(ct: Path, tmp_path: Path) -> None:
    """Stray labelled voxels far from the vertebra are ignored; fragments alone are absent."""
    labels = _labels()
    labels["vertebrae_L3"][60, 2, 39] = True  # a stray voxel in the last slice
    t12 = np.zeros(SHAPE, bool)
    t12[60, 10:12, 25] = True  # only a fragment
    labels["vertebrae_T12"] = t12
    labels["body_trunc"] = labels.pop("body_trunc")
    seg = _write_multilabel(tmp_path, labels)
    result = measure_body_composition(ct, [seg], levels=["L3", "T12"])
    l3, t12_entry = result["levels"]
    assert l3["coverage"] == "full"
    assert l3["centre_slice"] == 15
    assert l3["extent_mm"] == 22.0
    assert l3["stray_parts_ignored"] == 1
    assert t12_entry["coverage"] == "not_found"
    assert "stray" in t12_entry["note"]


def test_listed_but_empty_muscle_labels_are_not_measured(ct: Path, tmp_path: Path) -> None:
    """Muscle labels in the label table with no voxels: no 0 cm^2 row, a note instead."""
    labels = _labels()
    labels.pop("skeletal_muscle")
    labels.pop("subcutaneous_fat")
    labels["autochthon_left"] = np.zeros(SHAPE, bool)
    labels["autochthon_right"] = np.zeros(SHAPE, bool)
    seg = _write_multilabel(tmp_path, labels)

    result = measure_body_composition(ct, [seg])
    entry = next(e for e in result["levels"] if e["level"] == "L3")
    assert "back_and_psoas_muscle" not in {t["tissue"] for t in entry["tissues"]}
    assert any("labels but they are empty" in w for w in result["warnings"])


def test_fast_is_refused_for_tasks_without_a_fast_model(ct: Path) -> None:
    """A task upstream marks disallow_fast is refused up front with the fix."""
    from medmcp_totalsegmentator.tools import _catalog
    from medmcp_totalsegmentator.tools.segmentation import segment_anatomy

    no_fast = [t for t in _catalog.BUNDLED_TASKS if _catalog.fast_unavailable(t)]
    assert no_fast
    with pytest.raises(ValueError, match="speed='standard'"):
        segment_anatomy(ct, task=no_fast[0], speed="fast")


def test_outputs_follow_the_file_convention(ct: Path, tmp_path: Path, workspace: Path) -> None:
    """Overlay beside the CT with its label table; the CSV under results/; sidecars."""
    data = tmp_path / "data" / "case01"
    data.mkdir(parents=True)
    ct = ct.rename(data / "ct.nii.gz")
    seg = _write_multilabel(data, _labels())

    result = measure_body_composition(ct, [seg], levels=["L3"])

    overlay = data / "ct_desc-bodycomp_dseg.nii.gz"
    table = data / "ct_desc-bodycomp_dseg.tsv"
    csv_path = workspace / "results/medmcp/totalsegmentator/data/case01/ct_bodycomp.csv"
    assert result["overlay_path"] == str(overlay) and overlay.is_file()
    assert result["labels_path"] == str(table)
    assert table.read_text().splitlines() == [
        "index\tname",
        "1\tskeletal_muscle",
        "2\tsubcutaneous_fat",
    ]
    assert result["csv_path"] == str(csv_path) and csv_path.is_file()
    sidecars = [csv_path.with_suffix(".json"), data / "ct_desc-bodycomp_dseg.json"]
    assert result["sidecar_paths"] == [str(p) for p in sidecars]
    record = json.loads(sidecars[1].read_text())
    assert record["Sources"] == [str(ct), str(seg)]
    assert record["GeneratedBy"][0]["Tool"] == "measure_body_composition"
    assert record["Parameters"]["levels"] == ["L3"]


def test_label_tables_from_before_the_convention_are_read(ct: Path, tmp_path: Path) -> None:
    """A ``_dseg.nii.gz`` with the older ``_labels.csv`` beside it still works."""
    seg = _write_multilabel(tmp_path, _labels())
    seg = seg.rename(tmp_path / "ct_dseg.nii.gz")
    (tmp_path / "ct_desc-totalseg_dseg.tsv").unlink()
    names = list(_labels())
    rows = "".join(f"{i},{name}\n" for i, name in enumerate(names, start=1))
    (tmp_path / "ct_labels.csv").write_text("label,structure\n" + rows)
    result = measure_body_composition(ct, [seg], levels=["L3"], output_dir=tmp_path / "out")
    assert _tissue(result, "L3", "skeletal_muscle")["area_cm2"] == pytest.approx(5.76)
    assert result["csv_path"] == str(tmp_path / "out" / "ct_bodycomp.csv")
