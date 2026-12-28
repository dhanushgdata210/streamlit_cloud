"""
app_helpers.py
--------------
Small helpers used by app.py. They contain no Streamlit code, so they can be
unit-tested on their own.

  * sample_defaults : example rules for the bundled sample files
  * parse_ranges / parse_allowed / parse_patterns :
        turn the rule text boxes of the dashboard into dictionaries
  * export_csv / export_excel / workbook_tables : download files

The full report module (reporter.py: HTML, CSV, Excel) is built later in Step 7.
"""

from __future__ import annotations

import re
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import pandas as pd

from dq_tool.checks import CAT_TIME, CAT_CONSISTENCY, CAT_DUPLICATE, CAT_FORMAT, CAT_OUTLIER

_EMPTY = {"required": [], "unique": [], "near": [], "ranges": "", "allowed": "", "patterns": ""}


def sample_defaults(file_name: str) -> dict:
    """Rule settings pre-filled for the sample files (empty for any other file)."""
    if file_name.startswith("patients_"):
        return {"required": ["patient_id"], "unique": ["patient_id"], "near": ["name"],
                "ranges": "age,0,120\nlatitude,-90,90\nlongitude,-180,180",
                "allowed": "sex,Male,Female\ndisease,Dengue,Malaria,Typhoid,Influenza",
                "patterns": r"patient_id,^P\d{4}$"}
    if file_name.startswith("monthly_cases_"):
        return {**_EMPTY, "ranges": "cases,0,\ndeaths,0,", "allowed": "region,North,South"}
    return dict(_EMPTY)


# ---------------------------------------------------------------------------
# Rule text boxes -> dictionaries (one rule per line, friendly error messages)
# ---------------------------------------------------------------------------
def _lines(text: str) -> List[Tuple[int, str]]:
    """(line number, stripped text) for every non-blank line."""
    return [(n, line.strip()) for n, line in enumerate(text.splitlines(), start=1) if line.strip()]


def _real_column(name: str, columns: List[str], where: str) -> str:
    """Match a typed column name to a real column (ignores case and edge spaces)."""
    wanted = name.strip().lower()
    for col in columns:
        if str(col).strip().lower() == wanted:
            return col
    raise ValueError(f"{where}: column '{name.strip()}' was not found in the file.")


def parse_ranges(text: str, columns: List[str]) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
    """'age,0,120' -> {'age': (0.0, 120.0)}. A blank bound means 'no limit'."""
    limits = {}
    for n, line in _lines(text):
        where = f"Ranges, line {n}"
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            raise ValueError(f"{where}: use the form  column,minimum,maximum")
        col = _real_column(parts[0], columns, where)
        try:
            low = float(parts[1]) if parts[1] else None
            high = float(parts[2]) if parts[2] else None
        except ValueError:
            raise ValueError(f"{where}: minimum and maximum must be numbers (or blank).") from None
        if low is not None and high is not None and low > high:
            raise ValueError(f"{where}: the minimum is larger than the maximum.")
        limits[col] = (low, high)
    return limits


def parse_allowed(text: str, columns: List[str]) -> Dict[str, List[str]]:
    """'sex,Male,Female' -> {'sex': ['Male', 'Female']}"""
    allowed = {}
    for n, line in _lines(text):
        where = f"Allowed values, line {n}"
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not all(parts):
            raise ValueError(f"{where}: use the form  column,value,value,...")
        allowed[_real_column(parts[0], columns, where)] = parts[1:]
    return allowed


def parse_patterns(text: str, columns: List[str]) -> Dict[str, str]:
    r"""'patient_id,^P\d{4}$' -> {'patient_id': '^P\d{4}$'} (the pattern may contain commas)."""
    patterns = {}
    for n, line in _lines(text):
        where = f"ID patterns, line {n}"
        name, _, pattern = line.partition(",")
        pattern = pattern.strip()
        if not pattern:
            raise ValueError(f"{where}: use the form  column,regular-expression")
        col = _real_column(name, columns, where)
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"{where}: not a valid regular expression ({exc}).") from None
        patterns[col] = pattern
    return patterns


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------
def _safe(value):
    """Stop spreadsheet programs from running a cell as a formula (=, +, -, @)."""
    if isinstance(value, str) and value.lstrip()[:1] in ("=", "+", "-", "@"):
        try:
            float(value)                 # a plain number such as -5 is harmless
            return value
        except ValueError:
            return "'" + value
    return value


def export_csv(df: pd.DataFrame) -> bytes:
    """CSV bytes that open correctly in Excel (UTF-8 with BOM)."""
    return df.map(_safe).rename(columns=_safe).to_csv(index=False).encode("utf-8-sig")


def export_excel(tables: Dict[str, pd.DataFrame]) -> bytes:
    """One workbook, one sheet per table (sheet names are cut to Excel's 31 characters)."""
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, table in tables.items():
            sheet_name = name[:31]
            table.map(_safe).rename(columns=_safe).to_excel(writer, sheet_name=sheet_name, index=False)
            sheet = writer.sheets[sheet_name]
            sheet.freeze_panes = "A2"
            for cells in sheet.columns:
                longest = max((len(str(c.value)) for c in cells if c.value is not None), default=8)
                sheet.column_dimensions[cells[0].column_letter].width = min(60, longest + 2)
    return buffer.getvalue()


def workbook_tables(profile, issues: pd.DataFrame, missing_summary: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """The sheets of the Excel workbook named in the project specification."""
    info = {k: v for k, v in profile.file_info.items() if k != "warnings"}
    info["warnings"] = " | ".join(profile.file_info.get("warnings", []))
    info.update(profile.overview)
    summary = pd.DataFrame({"Item": list(info), "Value": [str(v) for v in info.values()]})

    def category(name):
        return issues[issues["category"] == name]

    return {
        "Dataset Summary": summary,
        "Column Profiling": profile.columns,
        "Missing Values": missing_summary,
        "Outliers": category(CAT_OUTLIER),
        "Validation Errors": issues[issues["category"].isin([CAT_FORMAT, CAT_CONSISTENCY])],
        "Duplicates": category(CAT_DUPLICATE),
        **({"Time Series": category(CAT_TIME)} if (issues["category"] == CAT_TIME).any() else {}),
        "All Findings": issues,
    }