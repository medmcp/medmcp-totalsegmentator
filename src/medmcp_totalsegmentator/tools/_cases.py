"""The cases of a body-composition batch: from a table or a list.

Two ways to name the cases, both ending in the same list of :class:`Case`:

- A **table** (CSV or TSV) with one row per case: a subject column, an optional
  session column and a CT path column, found by their usual names or named with
  ``*_column``. A table with a ``role`` column (a confirmed selection from
  medmcp-cohort's ``confirm_selection``: subject_id, session_id, path, role) keeps the
  rows of one role (``role``; found on its own when the table has only one). Relative
  paths are taken against the table's folder, or against the dataset a selection in
  ``<dataset>/.medmcp/`` belongs to.
- A **list** of ``{"subject_id", "session_id"?, "ct"}`` (absolute paths).

A case that cannot be read (no subject, no CT path, the same subject and session
twice) is kept as a *problem* with the reason; the other cases still run.
"""

from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_SAFE = re.compile(r"[^A-Za-z0-9_.\-]+")
SUBJECT_NAMES = ("subject_id", "subject", "participant_id", "patient_id", "patient", "case_id")
SESSION_NAMES = ("session_id", "session", "timepoint", "visit")
CT_NAMES = ("ct", "ct_path", "ct_file", "path", "image", "image_path", "nifti", "file")
ROLE_COLUMN = "role"


@dataclass
class Case:
    """One case: who it is and its CT."""

    case_id: str
    subject_id: str
    session_id: str = ""
    ct: str = ""

    def as_dict(self) -> dict[str, str]:
        """The case as plain strings (for the job request and the records)."""
        return asdict(self)


@dataclass
class Found:
    """The cases, the ones that cannot run (with why), and where they came from."""

    cases: list[Case] = field(default_factory=lambda: list[Case]())
    problems: list[dict[str, str]] = field(default_factory=lambda: list[dict[str, str]]())
    source: str = ""


def clean_id(text: str) -> str:
    """An id usable as a folder name."""
    return _SAFE.sub("_", text).strip("_.") or "case"


def case_id_for(subject: str, session: str = "") -> str:
    """``subject[_session]``, cleaned for a folder name."""
    return clean_id("_".join(p for p in (subject, session) if p))


def _pick_column(columns: list[str], given: str | None, names: tuple[str, ...]) -> str | None:
    if given:
        if given not in columns:
            raise ValueError(f"no column {given!r}; the table has: {', '.join(columns)}")
        return given
    lower = {c.lower(): c for c in columns}
    return next((lower[n] for n in names if n in lower), None)


def _abs(value: str, base: Path) -> str:
    p = Path(value).expanduser()
    return str(p if p.is_absolute() else (base / p).resolve())


def _text(row: dict[str, Any], key: str | None) -> str:
    if key is None:
        return ""
    value = row.get(key)
    return "" if value is None else str(value).strip()


def read_table(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """The columns and rows of a CSV or TSV file (delimiter from the suffix or sniffed).

    Raises:
        FileNotFoundError: The file does not exist.
        ValueError: The file has no header row.
    """
    if not path.is_file():
        raise FileNotFoundError(f"cases table not found: {path}")
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in (".tsv", ".tab"):
        delimiter = "\t"
    else:
        first = text.splitlines()[0] if text else ""
        delimiter = "\t" if first.count("\t") > first.count(",") else ","
    reader = csv.DictReader(text.splitlines(), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError(f"{path} has no header row")
    columns = [c.strip() for c in reader.fieldnames]
    rows = [{(k or "").strip(): v for k, v in row.items()} for row in reader]
    return columns, rows


def _base_dir(table: Path) -> Path:
    """Where relative paths start: the dataset of a selection, else the table's folder."""
    folder = table.resolve().parent
    return folder.parent if folder.name == ".medmcp" else folder


def _add(found: Found, seen: set[str], subject: str, session: str, ct: str, where: str) -> None:
    if not subject:
        found.problems.append({"case_id": where, "reason": "no subject id"})
        return
    cid = case_id_for(subject, session)
    if cid in seen:
        found.problems.append(
            {"case_id": cid, "reason": f"{where}: the same subject/session is listed twice"}
        )
        return
    seen.add(cid)
    if not ct:
        found.problems.append({"case_id": cid, "reason": f"{where}: no CT path"})
        return
    found.cases.append(Case(case_id=cid, subject_id=subject, session_id=session, ct=ct))


def from_table(
    table: Path,
    *,
    subject_column: str | None = None,
    session_column: str | None = None,
    ct_column: str | None = None,
    role: str | None = None,
) -> Found:
    """The cases of a one-row-per-case table, or of one role of a confirmed selection.

    Raises:
        ValueError: A named column is missing, no subject or CT column can be found, or
            a selection holds several roles and ``role`` does not pick one.
    """
    columns, rows = read_table(table)
    subject_col = _pick_column(columns, subject_column, SUBJECT_NAMES)
    session_col = _pick_column(columns, session_column, SESSION_NAMES)
    ct_col = _pick_column(columns, ct_column, CT_NAMES)
    if subject_col is None:
        raise ValueError(
            f"no subject column in {table.name} (looked for {', '.join(SUBJECT_NAMES)}); "
            f"name it with subject_column. Columns: {', '.join(columns)}"
        )
    if ct_col is None:
        raise ValueError(
            f"no CT path column in {table.name} (looked for {', '.join(CT_NAMES)}); name it "
            f"with ct_column. Columns: {', '.join(columns)}"
        )
    role_col = _pick_column(columns, None, (ROLE_COLUMN,))
    if role_col is not None:
        roles = sorted({_text(r, role_col) for r in rows if _text(r, role_col)})
        if role is None and len(roles) > 1:
            raise ValueError(
                f"{table.name} holds several roles ({', '.join(roles)}); pass role= to say "
                "which one is the CT to measure"
            )
        if role is not None and role not in roles:
            raise ValueError(f"no role {role!r} in {table.name}; roles: {', '.join(roles)}")
        if role is not None:
            rows = [r for r in rows if _text(r, role_col) == role]
    elif role is not None:
        raise ValueError(f"{table.name} has no role column, so role= cannot be used")
    base = _base_dir(table)
    found = Found(source=f"table {table}")
    seen: set[str] = set()
    for n, row in enumerate(rows, start=2):
        ct = _text(row, ct_col)
        _add(
            found,
            seen,
            _text(row, subject_col),
            _text(row, session_col),
            _abs(ct, base) if ct else "",
            f"row {n}",
        )
    return found


def from_list(cases: list[dict[str, Any]]) -> Found:
    """The cases given directly as ``{"subject_id", "session_id"?, "ct"}`` dicts."""
    found = Found(source="list")
    seen: set[str] = set()
    for n, item in enumerate(cases, start=1):
        subject = _text(item, _pick_column(list(item), None, SUBJECT_NAMES))
        session = _text(item, _pick_column(list(item), None, SESSION_NAMES))
        ct = _text(item, _pick_column(list(item), None, CT_NAMES))
        _add(found, seen, subject, session, ct, f"item {n}")
    return found


def find_cases(
    *,
    cases_path: Path | None,
    cases: list[dict[str, Any]] | None,
    subject_column: str | None = None,
    session_column: str | None = None,
    ct_column: str | None = None,
    role: str | None = None,
) -> Found:
    """The cases from a table or a list (exactly one of them).

    Raises:
        ValueError: Neither or both are given, or the table cannot be read as cases.
        FileNotFoundError: The table does not exist.
    """
    if (cases_path is None) == (cases is None):
        raise ValueError("pass either cases_path (a CSV/TSV table) or cases (a list)")
    if cases_path is not None:
        return from_table(
            cases_path,
            subject_column=subject_column,
            session_column=session_column,
            ct_column=ct_column,
            role=role,
        )
    return from_list(cases or [])
