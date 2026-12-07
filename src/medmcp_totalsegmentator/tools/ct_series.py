"""Telling a diagnostic CT from the CT of a PET/CT or SPECT/CT, from its headers.

A body-composition study wants the diagnostic CT. A PET/CT or SPECT/CT study also holds
a CT, made for attenuation correction and anatomical reference: low dose, thick slices,
a very smooth kernel, often arms down and a whole-body range. Its HU and noise differ,
so mixing the two in one cohort biases muscle and fat attenuation.

medmcp-dicom's ``explore_dicom`` lists the series of each study (so it shows whether a
study also holds PT or NM series) and ``convert_dcm_to_nifti`` writes a dcm2niix JSON
sidecar next to each volume. This tool reads those sidecars (kernel, tube current,
image type, descriptions) and the NIfTI header (slice spacing, coverage), and labels
each CT from rules on them. Headers only: no image is looked at.
"""

import json
import re
from pathlib import Path
from typing import Any, cast

from medmcp_totalsegmentator.tools._masks import load_image
from medmcp_totalsegmentator.tools._ts import nii_stem

# Series text that names an attenuation-correction or fused CT.
_AC_SERIES = re.compile(r"\b(CTAC|AC|ATTEN\w*|ATTENUATION|NAC|WB|WHOLE ?BODY|FUSED|PET)\b", re.I)
# Study text of a PET/CT or nuclear-medicine (SPECT/CT) study.
_HYBRID_STUDY = re.compile(r"(?<![A-Z])PET|SPECT|NUC|VENTILATION|PERFUSION SCAN|\bNM\b", re.I)
# A radiotherapy planning CT: a CT acquisition, but not the diagnostic one.
_PLANNING = re.compile(r"PLANNING|\bRT\b|SIMULATION|\bSIM\b", re.I)
_ANGIO = re.compile(r"\bPE PROTOCOL|ANGIO|\bCTA\b", re.I)
_DERIVED_TYPES = frozenset({"SECONDARY", "REFORMATTED", "MPR", "MIP", "FUSED", "PROJECTION"})

_GE_SOFT = frozenset({"STANDARD", "SOFT", "SMOOTH"})
_GE_SHARP = frozenset({"LUNG", "BONE", "BONEPLUS", "EDGE", "DETAIL", "CHST", "CHEST"})
_LOW_MA = 100.0
_THICK_MM = 5.0


def kernel_class(kernel: str | None) -> str:
    """Classify a reconstruction kernel name: very_smooth, soft_tissue, sharp or unknown.

    Siemens ``B08s``/``Br40`` style (number < 20 very smooth, 20-45 soft tissue, >= 50
    sharp), GE names (STANDARD/SOFT vs LUNG/BONE/...), Philips letters (A-C vs D/E/L/Y*)
    and Canon/Toshiba ``FC``/``FL`` numbers. Anything else is ``unknown``.
    """
    if not kernel:
        return "unknown"
    name = kernel.strip().upper()
    if name in _GE_SOFT:
        return "soft_tissue"
    if name in _GE_SHARP:
        return "sharp"
    match = re.match(r"^FC(\d{2})", name)
    if match:
        return "soft_tissue" if int(match[1]) < 30 else "sharp"
    if name.startswith("FL"):
        return "sharp"
    match = re.match(r"^[A-Z]{1,2}(\d{2})", name)
    if match:
        number = int(match[1])
        if number < 20:
            return "very_smooth"
        return "soft_tissue" if number <= 45 else "sharp"
    if name in ("A", "B", "C"):
        return "soft_tissue"
    if name in ("D", "E", "L") or re.match(r"^Y[A-D]$", name):
        return "sharp"
    return "unknown"


# dcm2niix writes resampled copies of an irregular or tilted series next to it
# (``<name>_Eq_1``, ``<name>_Tilt_1``, ``<name>_Tilt_Eq_1``) without their own sidecar.
_DCM2NIIX_COPY = re.compile(r"(_Tilt)?(_Eq)?_\d+$")


def _sidecar(path: Path) -> dict[str, Any] | None:
    stem = nii_stem(path)
    candidates = [stem]
    base = _DCM2NIIX_COPY.sub("", stem)
    if base != stem:
        candidates.append(base)
    for name in candidates:
        try:
            data: object = json.loads(path.with_name(name + ".json").read_text())
        except (OSError, ValueError):
            continue
        return cast(dict[str, Any], data) if isinstance(data, dict) else None
    return None


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _describe(path: Path) -> dict[str, Any]:
    meta = _sidecar(path) or {}
    img = load_image(path)
    zooms = [float(z) for z in img.header.get_zooms()[:3]]
    shape = [int(n) for n in img.shape[:3]]
    extent = [round(n * z, 1) for n, z in zip(shape, zooms, strict=True)]
    image_type = [str(t).upper() for t in cast(list[Any], meta.get("ImageType") or [])]
    kernel = cast(str | None, meta.get("ConvolutionKernel"))
    if isinstance(kernel, list):
        kernel = " ".join(str(k) for k in cast(list[Any], kernel))
    series_text = " ".join(
        str(meta.get(k) or "") for k in ("SeriesDescription", "ProtocolName", "ImageComments")
    )
    study_text = str(meta.get("StudyDescription") or "")
    current = _number(meta.get("XRayTubeCurrent"))
    # dcm2niix keeps the scanner axes order; the thickest axis is the slice spacing.
    slice_mm = max(zooms)
    k_class = kernel_class(kernel)

    ac: list[str] = []
    notes: list[str] = []
    derived = [t for t in image_type if t in _DERIVED_TYPES or "FUSED" in t or "MPR" in t]
    hit = _AC_SERIES.search(series_text)
    if hit:
        ac.append(f"series text names it ('{hit[0]}')")
    study_hit = _HYBRID_STUDY.search(study_text)
    if study_hit:
        ac.append(f"study is a PET/CT or nuclear-medicine study ('{study_text.strip()}')")
    if k_class == "very_smooth":
        ac.append(f"very smooth kernel {kernel} (typical of attenuation-correction CT)")
    if current is not None and current < _LOW_MA:
        notes.append(f"low tube current ({current:g} mA): low-dose CT, noisier HU")
    if slice_mm >= _THICK_MM:
        notes.append(f"thick slices ({slice_mm:g} mm)")
    if k_class == "sharp":
        notes.append(
            f"sharp kernel {kernel} (lung/bone): HU noise is high; prefer a soft-tissue "
            "reconstruction of the same acquisition for HU"
        )
    if _ANGIO.search(series_text + " " + study_text):
        notes.append("CT angiography (arterial contrast): muscle and organ HU are raised")
    if not meta:
        notes.append("no JSON sidecar next to the file: only the NIfTI header was read")

    if derived:
        ac.insert(0, f"image type {'/'.join(derived)} (not an acquisition)")
        verdict = "derived"
    elif ac:
        verdict = "attenuation_correction_likely"
    elif _PLANNING.search(series_text + " " + study_text):
        ac.append("series or study text names a radiotherapy planning CT")
        verdict = "radiotherapy_planning_likely"
    elif meta and "ORIGINAL" in image_type:
        verdict = "diagnostic_candidate"
    else:
        verdict = "unclear"
    return {
        "path": str(path),
        "series_description": meta.get("SeriesDescription"),
        "study_description": meta.get("StudyDescription"),
        "image_type": image_type or None,
        "kernel": kernel,
        "kernel_class": k_class,
        "tube_current_ma": current,
        "slice_mm": round(slice_mm, 2),
        "extent_mm": extent,
        "contrast_agent": meta.get("ContrastBolusAgent"),
        "verdict": verdict,
        "evidence": ac,
        "notes": notes,
    }


def _rank(item: dict[str, Any]) -> tuple[int, int, float]:
    kernel_rank = {"soft_tissue": 0, "unknown": 1, "sharp": 2, "very_smooth": 3}
    current = item["tube_current_ma"]
    return (
        kernel_rank[item["kernel_class"]],
        1 if current is not None and current < _LOW_MA else 0,
        float(item["slice_mm"]),
    )


def check_ct_series(ct_paths: list[Path]) -> dict[str, Any]:
    """Label CT volumes as diagnostic CT or the CT of a PET/CT or SPECT/CT, from headers.

    Reads the dcm2niix JSON sidecar next to each NIfTI (as written by
    ``convert_dcm_to_nifti``): series and study description, image type, kernel and
    tube current, plus slice spacing and coverage from the NIfTI header. Each CT gets
    a ``verdict``: ``diagnostic_candidate``, ``attenuation_correction_likely`` (series
    or study text, or a very smooth kernel, points to PET/CT or SPECT/CT),
    ``radiotherapy_planning_likely``, ``derived``
    (fused, reformatted or secondary images) or ``unclear``, with the ``evidence``.
    ``preferred`` is the diagnostic candidate best suited to HU measurement (soft-tissue
    kernel, normal dose, thinnest slices); pass one study's series at a time, since
    choosing the baseline study by date is not this tool's job. Headers only: confirm
    with the user.

    This tool cannot see other series of the study. Use ``explore_dicom`` (DICOM stack)
    first: a study that also holds PT or NM series is a PET/CT or SPECT/CT study.

    Args:
        ct_paths: CT volumes (NIfTI), ideally with their dcm2niix ``.json`` sidecars.

    Returns:
        ``series`` (one entry per path, ``verdict``, ``evidence``, ``notes``, kernel,
        tube current, slice spacing, extent), ``preferred`` (a path or null) and
        ``counts`` per verdict.
    """
    if not ct_paths:
        raise ValueError("Pass at least one CT volume.")
    items: list[dict[str, Any]] = []
    for raw in ct_paths:
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"CT not found: {path}")
        items.append(_describe(path))
    candidates = sorted((i for i in items if i["verdict"] == "diagnostic_candidate"), key=_rank)
    counts: dict[str, int] = {}
    for item in items:
        counts[item["verdict"]] = counts.get(item["verdict"], 0) + 1
    return {
        "status": "ok",
        "series": items,
        "preferred": candidates[0]["path"] if candidates else None,
        "counts": counts,
        "_render": (
            "DISPLAY RULES -- follow exactly:\n"
            "First line: 'Labels come from the DICOM headers (dcm2niix sidecars) only; no "
            "image was looked at.'\n"
            "One table: File | Description | Kernel | mA | Slice (mm) | Verdict | Evidence. "
            "Evidence: the first entry, or '-'.\n"
            "Then name 'preferred' and why (soft-tissue kernel, dose, slice thickness), "
            "and list the notes of the preferred series.\n"
            "NEXT ACTION: Ask the user to confirm the series before segmenting. If the "
            "studies were not checked yet, run explore_dicom: a study that also has PT or "
            "NM series is a PET/CT or SPECT/CT study, whatever its CT is called."
        ),
    }
