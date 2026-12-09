"""Body composition at a vertebral level: muscle and fat area and attenuation on CT.

The measurement is the one opportunistic body-composition studies use: one axial
slice through the centre of a vertebral body (L3 by convention, T12 or L1 when a chest
CT does not reach L3), or a thin slab around it; per tissue the cross-sectional area in
cm^2 and the mean and SD attenuation in HU inside a standard HU window.

Tissues come from TotalSegmentator's ``tissue_types`` model when the user has set it up
(it needs their own licence). Without it, licence-free approximations are used and
labelled as such: skeletal muscle from ``abdominal_muscles`` (or, failing that, the back
and psoas muscles of ``total``), and fat by HU threshold inside the ``body`` task's trunk
mask and the ``trunk_cavities`` abdominal cavity.

Means and SDs are numpy's (``np.mean``, ``np.std`` with ``ddof=1``); areas are voxel
counts times the in-plane voxel area. No statistic is computed by hand.

Outputs follow MedMCP's file convention (``_outputs``): the QC overlay is a label map
derived from the CT and goes beside it (``<stem>_desc-bodycomp_dseg.nii.gz`` with its
``_dseg.tsv`` label table); the measurement table goes to
``results/medmcp/totalsegmentator/<the CT's folders>/<stem>_bodycomp.csv``; each gets a
``.json`` sidecar.
"""

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
from nibabel.affines import (
    obliquity as _raw_obliquity,  # pyright: ignore[reportUnknownVariableType]
)
from nibabel.orientations import (
    aff2axcodes as _raw_aff2axcodes,  # pyright: ignore[reportUnknownVariableType]
)
from scipy import ndimage  # pyright: ignore[reportMissingTypeStubs]

from medmcp_totalsegmentator import _outputs
from medmcp_totalsegmentator.tools._masks import MaskSet, collect_masks, load_image
from medmcp_totalsegmentator.tools.segmentation import STACK

# nibabel ships no stubs; bind the two helpers to explicit signatures once.
_aff2axcodes = cast(Callable[[Any], tuple[str, ...]], _raw_aff2axcodes)
_obliquity = cast(Callable[[Any], Any], _raw_obliquity)

# Standard windows (Alberta protocol; Mitsiopoulos et al., J Appl Physiol 1998).
DEFAULT_MUSCLE_HU: tuple[float, float] = (-29.0, 150.0)
DEFAULT_FAT_HU: tuple[float, float] = (-190.0, -30.0)
DEFAULT_LEVELS: tuple[str, ...] = ("L3", "L1", "T12")

# Body pixels on the image's outer ring above this length mean the body is cut off
# in-plane (a small reconstruction field of view): fat and muscle are lower bounds.
_EDGE_CONTACT_MM: float = 5.0
# Without a body mask, the body is the largest connected region above this HU.
_BODY_HU: float = -500.0
# A vertebra whose largest connected part is smaller than this is only stray labelled
# voxels, not a vertebra in the scan (a lumbar vertebral body alone is about 20-40 cm^3).
_MIN_VERTEBRA_CM3: float = 5.0
# Axes more than this far from the scanner axes make "an axial slice" ambiguous.
_OBLIQUE_DEG: float = 5.0
#: The ``desc-`` value of the QC overlay, and the name of the measurement table.
_DESC: str = "bodycomp"

# The columns of the per-CT CSV (one row per level and tissue); the batch's summary
# table has the same ones.
CSV_COLUMNS: tuple[str, ...] = (
    "level",
    "coverage",
    "centre_slice",
    "centre_z_mm",
    "centre_method",
    "slices",
    "slab_mm",
    "body_edge_contact_mm",
    "body_cut_in_plane",
    "tissue",
    "area_cm2",
    "mask_area_cm2",
    "mean_hu",
    "sd_hu",
    "n_voxels",
    "hu_window",
    "source",
    "approximation",
)

_TISSUE_MODEL_CLASSES: dict[str, str] = {
    # class -> window kind
    "skeletal_muscle": "muscle",
    "subcutaneous_fat": "fat",
    "torso_fat": "fat",
    "intermuscular_fat": "fat",
}
_ABDOMINAL_MUSCLES: tuple[str, ...] = tuple(
    f"{m}_{side}"
    for m in (
        "pectoralis_major",
        "rectus_abdominis",
        "serratus_anterior",
        "latissimus_dorsi",
        "trapezius",
        "external_oblique",
        "internal_oblique",
        "erector_spinae",
        "transversospinalis",
        "psoas_major",
        "quadratus_lumborum",
    )
    for side in ("right", "left")
)
_TOTAL_MUSCLES: tuple[str, ...] = (
    "autochthon_left",
    "autochthon_right",
    "iliopsoas_left",
    "iliopsoas_right",
    "gluteus_maximus_left",
    "gluteus_maximus_right",
    "gluteus_medius_left",
    "gluteus_medius_right",
    "gluteus_minimus_left",
    "gluteus_minimus_right",
)


@dataclass
class _Tissue:
    """One tissue to measure: how its region is made and which HU window applies."""

    name: str
    source: str
    approximation: bool
    window: tuple[float, float] | None  # None: the mask as segmented
    region: Callable[[], Any]  # full-volume boolean region (before the window)


@dataclass
class _Geometry:
    """Which voxel axis runs head-foot, and the voxel sizes that follow from it."""

    si_axis: int
    plane_axes: tuple[int, int]
    slice_mm: float
    pixel_mm: tuple[float, float]
    n_slices: int
    z_of: Callable[[float], float]  # slice index -> position along the S axis (mm)


def _geometry(img: Any) -> _Geometry:
    affine = np.asarray(img.affine, dtype=float)
    codes = _aff2axcodes(affine)
    si_axis = next(i for i, code in enumerate(codes) if code in ("S", "I"))
    plane = cast(tuple[int, int], tuple(i for i in range(3) if i != si_axis))
    zooms = [float(z) for z in img.header.get_zooms()[:3]]
    shape = tuple(int(n) for n in img.shape[:3])
    step = float(affine[2, si_axis])
    origin = float(affine[2, 3])
    return _Geometry(
        si_axis=si_axis,
        plane_axes=plane,
        slice_mm=zooms[si_axis],
        pixel_mm=(zooms[plane[0]], zooms[plane[1]]),
        n_slices=shape[si_axis],
        z_of=lambda k: origin + step * k,
    )


def _obliquity_deg(img: Any) -> float:
    angles: Any = _obliquity(np.asarray(img.affine, dtype=float))
    return float(np.degrees(np.max(np.abs(angles))))


def _take(volume: Any, geo: _Geometry, slices: list[int]) -> Any:
    """The given slices along the head-foot axis, as an array (slice, row, column)."""
    return np.moveaxis(np.take(np.asarray(volume), slices, axis=geo.si_axis), geo.si_axis, 0)


def _ct_slices(ct: Any, geo: _Geometry, slices: list[int]) -> Any:
    index: list[Any] = [slice(None)] * 3
    out: list[Any] = []
    for k in slices:
        index[geo.si_axis] = k
        out.append(np.asarray(ct.dataobj[tuple(index)], dtype=np.float32))
    return np.stack(out)


def level_name(level: str) -> str:
    """A level as the tools name it: ``"vertebrae_l3"`` or ``"l3"`` -> ``"L3"``."""
    name = level.strip()
    if name.lower().startswith("vertebrae_"):
        name = name[len("vertebrae_") :]
    return name.upper()


def _resolve_tissues(
    masks: MaskSet,
    muscle_hu: tuple[float, float],
    fat_hu: tuple[float, float],
    apply_window: bool,
) -> tuple[list[_Tissue], list[str]]:
    """Pick the tissues to measure from the masks that were passed, best source first."""
    tissues: list[_Tissue] = []
    notes: list[str] = []
    windows = {"muscle": muscle_hu, "fat": fat_hu}
    # A label listed in the label table can still have no voxels (e.g. a segmentation
    # run with a 'structures' subset): such masks count as not passed.
    listed_empty = [
        m
        for m in (*_ABDOMINAL_MUSCLES, *_TOTAL_MUSCLES)
        if masks.has(m) and not masks.mask(m).any()
    ]
    for name, kind in _TISSUE_MODEL_CLASSES.items():
        if masks.has(name):
            tissues.append(
                _Tissue(
                    name,
                    "tissue model (tissue_types)",
                    False,
                    windows[kind] if apply_window else None,
                    lambda n=name: masks.mask(n),
                )
            )
    if not masks.has("skeletal_muscle"):
        abdominal = [m for m in _ABDOMINAL_MUSCLES if masks.has(m) and m not in listed_empty]
        partial = [m for m in _TOTAL_MUSCLES if masks.has(m) and m not in listed_empty]
        if abdominal:
            tissues.append(
                _Tissue(
                    "skeletal_muscle",
                    "abdominal_muscles task (licence-free; no separate transversus "
                    "abdominis class; covers T4-L4 only)",
                    True,
                    muscle_hu if apply_window else None,
                    lambda: masks.union(abdominal),
                )
            )
        elif partial:
            tissues.append(
                _Tissue(
                    "back_and_psoas_muscle",
                    "total task (autochthon, iliopsoas, gluteal muscles only; NOT the "
                    "whole skeletal muscle area: no abdominal wall muscles)",
                    True,
                    muscle_hu if apply_window else None,
                    lambda: masks.union(partial),
                )
            )
        else:
            notes.append(
                "No muscle masks were passed (skeletal_muscle from tissue_types, or the "
                "abdominal_muscles task), so muscle was not measured."
                + (
                    " The segmentation lists muscle labels but they are empty (a "
                    "'structures' subset?): segment without a subset to get them."
                    if listed_empty
                    else ""
                )
            )
    if not any(masks.has(n) for n in ("subcutaneous_fat", "torso_fat")):
        if masks.has("body_trunc"):
            tissues.append(
                _Tissue(
                    "trunk_fat_by_hu",
                    "HU threshold inside the body task's body_trunc mask (licence-free; "
                    "all fat in the cross-section: subcutaneous, visceral and "
                    "intermuscular together)",
                    True,
                    fat_hu,
                    lambda: masks.mask("body_trunc"),
                )
            )
        if masks.has("abdominal_cavity"):
            tissues.append(
                _Tissue(
                    "abdominal_cavity_fat_by_hu",
                    "HU threshold inside the trunk_cavities abdominal_cavity mask "
                    "(licence-free approximation of visceral fat)",
                    True,
                    fat_hu,
                    lambda: masks.mask("abdominal_cavity"),
                )
            )
        if not masks.has("body_trunc") and not masks.has("abdominal_cavity"):
            notes.append(
                "No fat masks were passed (tissue_types, or body_trunc from the body task), "
                "so fat was not measured."
            )
    return tissues, notes


def _largest_part(mask: Any) -> tuple[Any, int]:
    """The largest connected part of *mask*, and how many parts were dropped.

    Segmentations, reference ones included, often carry a few stray voxels of a label
    far from the structure; they would stretch its extent and move its centre.
    """
    # Labelling only the bounding box is orders of magnitude faster than the volume.
    corners: Any = np.argwhere(mask)
    low, high = corners.min(axis=0), corners.max(axis=0) + 1
    box = tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True))
    labelled, count = cast(tuple[Any, int], ndimage.label(np.ascontiguousarray(mask[box])))  # pyright: ignore[reportUnknownMemberType]
    if count <= 1:
        return mask, 0
    sizes = np.bincount(labelled.ravel())
    sizes[0] = 0
    largest = np.zeros(mask.shape, dtype=bool)
    largest[box] = labelled == int(np.argmax(sizes))
    return largest, count - 1


def _edge_contact_mm(body: Any, pixel_mm: tuple[float, float]) -> float:
    """Length of the image border the body touches, on one slice (mm)."""
    rows = int(np.count_nonzero(body[0, :])) + int(np.count_nonzero(body[-1, :]))
    cols = int(np.count_nonzero(body[:, 0])) + int(np.count_nonzero(body[:, -1]))
    return rows * pixel_mm[1] + cols * pixel_mm[0]


def _body_region(ct_slice: Any, body_trunc_slice: Any | None) -> Any:
    if body_trunc_slice is not None:
        return body_trunc_slice
    above = ct_slice > _BODY_HU
    labelled, count = cast(tuple[Any, int], ndimage.label(above))  # pyright: ignore[reportUnknownMemberType]
    if count == 0:
        return above
    sizes = np.bincount(labelled.ravel())
    sizes[0] = 0
    return labelled == int(np.argmax(sizes))


def _stats(values: Any) -> tuple[float | None, float | None]:
    if values.size == 0:
        return None, None
    mean = float(cast(Any, np.mean(values)))
    sd = float(cast(Any, np.std(values, ddof=1))) if values.size > 1 else None
    return round(mean, 1), (round(sd, 1) if sd is not None else None)


def _check_grid(ct: Any, masks: MaskSet) -> None:
    shape = tuple(int(n) for n in ct.shape[:3])
    affine = np.asarray(ct.affine, dtype=float)
    for path in masks.files():
        img = load_image(path)
        if tuple(int(n) for n in img.shape[:3]) != shape or not np.allclose(
            np.asarray(img.affine, dtype=float), affine, atol=1e-3
        ):
            raise ValueError(
                f"{path.name} is not on the CT's voxel grid (shape {tuple(img.shape[:3])} vs "
                f"{shape}). Pass masks segmented from this CT (segment_anatomy output keeps "
                "the input's grid)."
            )


def measure_body_composition(
    ct_path: Path,
    segmentations: list[Path],
    levels: list[str] | None = None,
    slab_mm: float = 0.0,
    muscle_hu: list[float] | None = None,
    fat_hu: list[float] | None = None,
    apply_hu_window: bool = True,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Measure muscle and fat area (cm^2) and attenuation (HU) at vertebral levels on a CT.

    For each level the slice through the centre of the vertebral body is used (with
    ``slab_mm`` > 0, every slice within +/- ``slab_mm`` of it, areas averaged per
    slice). Per tissue: area in cm^2, mean and SD HU, voxel count. A level is only
    usable when its vertebra is fully inside the scan (``coverage = "full"``) and the
    body is not cut off at the image edge; the result names the first usable level of
    ``levels`` as ``recommended_level`` and says why.

    Pass the masks from ``segment_anatomy`` (multilabel ``*_dseg.nii.gz`` files, which
    need their ``*_dseg.tsv`` label table next to them, or folders of binary masks):
    vertebrae from task ``total`` (or ``vertebrae_pp``) are required; ``vertebrae_body``
    (task ``vertebrae_body``) places the centre on the body rather than the whole
    vertebra. Tissues come from ``tissue_types`` when given. Without it, licence-free
    approximations are used and flagged: muscle from ``abdominal_muscles``, fat by HU
    threshold in ``body_trunc`` (task ``body``) and ``abdominal_cavity``
    (task ``trunk_cavities``).

    Args:
        ct_path: The CT volume (NIfTI) the masks were segmented from.
        segmentations: Mask files or folders (see above), all on the CT's voxel grid.
        levels: Vertebrae to measure, in order of preference (``"L3"``, ``"T12"``...).
            Default ``["L3", "L1", "T12"]``.
        slab_mm: Half-width of a slab around the centre slice in mm. 0 (default) is the
            single centre slice.
        muscle_hu: Muscle HU window [low, high]. Default [-29, 150].
        fat_hu: Fat HU window [low, high]. Default [-190, -30].
        apply_hu_window: Count only voxels inside the window of their tissue (default,
            the standard). False measures segmented masks as they are; the HU-threshold
            fat approximations always use the window.
        output_dir: A folder the user asked for: the CSV and the overlay go into it
            as is. Leave empty for MedMCP's file convention: the overlay
            ``<stem>_desc-bodycomp_dseg.nii.gz`` (with its ``_dseg.tsv`` label table)
            beside the CT, the CSV ``<stem>_bodycomp.csv`` under
            ``results/medmcp/totalsegmentator/<the CT's folders>/``, a ``.json``
            sidecar beside each.

    Returns:
        ``status``, ``levels`` (per level: ``coverage``, centre slice, the body's
        contact with the image edge, and per tissue ``area_cm2``, ``mean_hu``,
        ``sd_hu``, ``source``, ``approximation``), ``recommended_level`` with
        ``level_reason``, ``csv_path``, ``overlay_path`` (tissue labels on the measured
        slices, for the viewer) with its ``labels_path``, ``sidecar_paths`` and
        ``warnings``.
    """
    ct_path = Path(ct_path).expanduser().resolve()
    if not ct_path.is_file():
        raise FileNotFoundError(f"CT not found: {ct_path}")
    if not segmentations:
        raise ValueError("Pass at least one segmentation (the vertebrae from task 'total').")
    wanted = [level_name(lv) for lv in (levels or list(DEFAULT_LEVELS))]
    if slab_mm < 0:
        raise ValueError("slab_mm must be 0 (single slice) or positive.")
    windows: dict[str, tuple[float, float]] = {}
    for label, given, default in (
        ("muscle_hu", muscle_hu, DEFAULT_MUSCLE_HU),
        ("fat_hu", fat_hu, DEFAULT_FAT_HU),
    ):
        pair = tuple(float(v) for v in given) if given is not None else default
        if len(pair) != 2 or pair[0] >= pair[1]:
            raise ValueError(f"{label} must be [low, high] with low < high, got {given}.")
        windows[label] = (pair[0], pair[1])

    ct = load_image(ct_path)
    if len(ct.shape) != 3:
        raise ValueError(f"{ct_path.name} is not a 3D volume (shape {ct.shape}).")
    masks = collect_masks([Path(p) for p in segmentations])
    _check_grid(ct, masks)
    geo = _geometry(ct)

    warnings: list[str] = []
    oblique = _obliquity_deg(ct)
    if oblique > _OBLIQUE_DEG:
        warnings.append(
            f"The image axes are tilted {oblique:.0f} degrees from the scanner axes (gantry "
            "tilt or a reformat): slices are not truly axial, so areas are slightly larger."
        )
    tissues, notes = _resolve_tissues(
        masks, windows["muscle_hu"], windows["fat_hu"], apply_hu_window
    )
    warnings.extend(notes)
    if any(t.approximation for t in tissues):
        warnings.append(
            "Licence-free approximations were used for "
            + ", ".join(t.name for t in tissues if t.approximation)
            + " (see each tissue's source). They are not the tissue_types model and are "
            "not directly comparable with values from it; say so when reporting them."
        )
    n_half = int(np.floor(slab_mm / geo.slice_mm + 1e-6)) if slab_mm > 0 else 0
    if slab_mm > 0 and n_half == 0:
        warnings.append(
            f"slab_mm={slab_mm:g} is less than the slice spacing ({geo.slice_mm:g} mm): only "
            "the centre slice was used."
        )
    pixel_cm2 = geo.pixel_mm[0] * geo.pixel_mm[1] / 100.0
    has_body_mask = masks.has("body_trunc")
    has_vertebral_body = masks.has("vertebrae_body")

    results: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    overlay_slices: dict[int, Any] = {}
    tissue_ids = {t.name: i for i, t in enumerate(tissues, start=1)}
    region_cache: dict[str, Any] = {}

    for level in wanted:
        entry: dict[str, Any] = {"level": level, "coverage": "not_found", "tissues": []}
        results.append(entry)
        name = f"vertebrae_{level}"
        if not masks.has(name):
            entry["note"] = f"{name} is not among the masks passed."
            continue
        vertebra = masks.mask(name)
        if not vertebra.any():
            entry["note"] = f"{name} is empty: the vertebra is not in this scan."
            continue
        vertebra, dropped = _largest_part(vertebra)
        volume_cm3 = float(np.count_nonzero(vertebra)) * pixel_cm2 * geo.slice_mm / 10.0
        if dropped:
            entry["stray_parts_ignored"] = dropped
        if volume_cm3 < _MIN_VERTEBRA_CM3:
            entry["note"] = (
                f"{name} has only stray labelled voxels ({volume_cm3:.1f} cm^3), not a "
                "vertebra: treated as not in the scan."
            )
            continue
        along = np.moveaxis(vertebra, geo.si_axis, 0)
        present = np.flatnonzero(along.reshape(along.shape[0], -1).any(axis=1))
        k_lo, k_hi = int(present[0]), int(present[-1])
        entry["extent_mm"] = round((k_hi - k_lo + 1) * geo.slice_mm, 1)
        if k_lo == 0 or k_hi == geo.n_slices - 1:
            entry["coverage"] = "cut"
            entry["note"] = (
                f"{name} reaches the first or last slice of the scan: it is cut off, so "
                "its centre is unknown."
            )
            continue
        centre_from = vertebra
        method = "whole vertebra (no vertebrae_body mask passed)"
        if has_vertebral_body:
            body_part = vertebra & masks.mask("vertebrae_body")
            if body_part.any():
                centre_from = body_part
                method = "vertebral body (vertebrae_body mask)"
        coords: Any = np.moveaxis(centre_from, geo.si_axis, 0)
        counts: Any = coords.reshape(geo.n_slices, -1).sum(axis=1)
        weighted: Any = np.average(np.arange(geo.n_slices), weights=counts)
        centre = round(float(weighted))
        slab = list(range(centre - n_half, centre + n_half + 1))
        entry.update(
            {
                "centre_slice": centre,
                "centre_z_mm": round(geo.z_of(centre), 1),
                "centre_method": method,
                "slices": len(slab),
                "slab_mm": slab_mm,
            }
        )
        if slab[0] < 0 or slab[-1] >= geo.n_slices:
            entry["coverage"] = "slab_outside"
            entry["note"] = "The slab reaches past the end of the scan; use a smaller slab_mm."
            continue
        entry["coverage"] = "full"

        hu = _ct_slices(ct, geo, slab)
        centre_hu = hu[len(slab) // 2]
        body_trunc = _take(masks.mask("body_trunc"), geo, [centre])[0] if has_body_mask else None
        contact = _edge_contact_mm(_body_region(centre_hu, body_trunc), geo.pixel_mm)
        entry["body_edge_contact_mm"] = round(contact, 1)
        entry["body_cut_in_plane"] = contact > _EDGE_CONTACT_MM

        for tissue in tissues:
            if tissue.name not in region_cache:
                region_cache[tissue.name] = tissue.region()
            region = _take(region_cache[tissue.name], geo, slab).astype(bool)
            selected = region
            if tissue.window is not None:
                low, high = tissue.window
                selected = region & (hu >= low) & (hu <= high)
            values = hu[selected]
            mean_hu, sd_hu = _stats(values)
            per_slice = cast(Any, np.mean(selected.reshape(len(slab), -1).sum(axis=1)))
            mask_slice = cast(Any, np.mean(region.reshape(len(slab), -1).sum(axis=1)))
            item: dict[str, Any] = {
                "tissue": tissue.name,
                "area_cm2": round(float(per_slice) * pixel_cm2, 2),
                "mask_area_cm2": round(float(mask_slice) * pixel_cm2, 2),
                "mean_hu": mean_hu,
                "sd_hu": sd_hu,
                "n_voxels": int(values.size),
                "hu_window": list(tissue.window) if tissue.window else None,
                "source": tissue.source,
                "approximation": tissue.approximation,
            }
            entry["tissues"].append(item)
            level_info = {k: v for k, v in entry.items() if k != "tissues"}
            rows.append({**level_info, **item})
            for i, k in enumerate(slab):
                plane = overlay_slices.setdefault(k, np.zeros(centre_hu.shape, dtype=np.uint8))
                plane[selected[i] & (plane == 0)] = tissue_ids[tissue.name]

    recommended: str | None = None
    reason = ""
    skipped: list[str] = []
    for entry in results:
        if entry["coverage"] != "full":
            skipped.append(f"{entry['level']}: {entry['coverage']}")
            continue
        if entry.get("body_cut_in_plane"):
            skipped.append(f"{entry['level']}: body cut off at the image edge")
            continue
        recommended = entry["level"]
        break
    if recommended is not None:
        reason = (
            f"{recommended} is the first level of {wanted} that is fully in the scan with "
            "the whole body cross-section inside the image"
            + (f" (not usable: {'; '.join(skipped)})" if skipped else "")
            + "."
        )
    else:
        reason = "No requested level is usable: " + "; ".join(skipped) + "."
        warnings.append(reason)
    for entry in results:
        if entry.get("body_cut_in_plane"):
            warnings.append(
                f"At {entry['level']} the body touches the image edge over "
                f"{entry['body_edge_contact_mm']} mm: the field of view cuts it off, so fat "
                "(and maybe muscle) areas there are lower bounds."
            )

    named_dir = Path(output_dir).expanduser().resolve() if output_dir else None
    csv_path = _outputs.result_path(STACK, _DESC, ".csv", source=ct_path, output_dir=named_dir)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    overlay_path: Path | None = None
    labels_path: Path | None = None
    if overlay_slices:
        volume = np.zeros(tuple(int(n) for n in ct.shape[:3]), dtype=np.uint8)
        moved = np.moveaxis(volume, geo.si_axis, 0)  # a view: writes land in volume
        for k, plane in overlay_slices.items():
            moved[k] = plane
        header = ct.header.copy()
        header.set_data_dtype(np.uint8)
        header.set_slope_inter(1, 0)
        overlay_path = _outputs.derived_path(
            ct_path, desc=_DESC, suffix="dseg", ext=".nii.gz", output_dir=named_dir
        )
        if named_dir is None and overlay_path.parent != ct_path.parent:
            warnings.append(
                f"The CT's folder ({ct_path.parent}) cannot be written, so the QC overlay "
                f"went to {overlay_path.parent} instead."
            )
        nib.save(nib.Nifti1Image(volume, ct.affine, header), str(overlay_path))  # pyright: ignore[reportUnknownMemberType, reportPrivateImportUsage]
        labels_path = _outputs.write_label_table(
            overlay_path, {label: name for name, label in tissue_ids.items()}
        )

    # The label table is described by the overlay's sidecar (``X_dseg.json`` would be
    # its sidecar's name too), so it gets none of its own.
    parameters: dict[str, object] = {
        "levels": wanted,
        "slab_mm": slab_mm,
        "muscle_hu": list(windows["muscle_hu"]),
        "fat_hu": list(windows["fat_hu"]),
        "apply_hu_window": apply_hu_window,
    }
    sources = [ct_path, *(Path(p).expanduser().resolve() for p in segmentations)]
    sidecars = [
        _outputs.write_sidecar(
            path,
            stack=STACK,
            tool="measure_body_composition",
            sources=sources,
            parameters=parameters,
        )
        for path in (csv_path, overlay_path)
        if path is not None
    ]

    return {
        "status": "ok",
        "ct_path": str(ct_path),
        "levels": results,
        "recommended_level": recommended,
        "level_reason": reason,
        "hu_windows": {"muscle": list(windows["muscle_hu"]), "fat": list(windows["fat_hu"])},
        "hu_window_applied": apply_hu_window,
        "slice_mm": geo.slice_mm,
        "csv_path": str(csv_path),
        "overlay_path": str(overlay_path) if overlay_path else None,
        "labels_path": str(labels_path) if labels_path else None,
        "sidecar_paths": [str(path) for path in sidecars],
        "warnings": warnings,
        "_render": (
            "DISPLAY RULES -- follow exactly:\n"
            "1. State the level used: recommended_level and level_reason, in one sentence.\n"
            "2. One table for the recommended level: Tissue | Area (cm^2) | Mean HU | SD HU | "
            "Source. Mark approximation=true rows with '(approx.)'.\n"
            "3. One line per other requested level: level, coverage, and its note if any.\n"
            "4. Relay every entry of 'warnings' verbatim.\n"
            "5. Name the HU windows used and slice_mm; with slab_mm > 0 say areas are per-slice "
            "means over the slab.\n"
            "Do not compute indices (e.g. muscle area / height^2) unless the user gives height "
            "and asks; name the formula when you do.\n"
            "NEXT ACTION: Offer to open overlay_path in the viewer over the CT to check the "
            "level and the tissue masks. For a cohort, use the same level, slab and windows "
            "for every patient, and collect csv_path rows into one table for the statistics "
            "stack."
        ),
    }
