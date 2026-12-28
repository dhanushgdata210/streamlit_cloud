"""
loader.py
---------
Loads CSV / XLSX / XLS files into a standardised pandas DataFrame.

Design principles
  * RAW loading: values are kept exactly as stored (no automatic NaN
    conversion), so later modules can detect placeholders such as "N/A".
  * ORIGINAL ROW NUMBERS: the DataFrame index is 1-based ("row"), where
    row 1 is the first record under the header.
  * The source file is only ever opened for reading.
  * Problems raise clear, specific exceptions (all subclass DataLoadError).
"""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

# Tried in order. latin-1 can decode any byte, so it is the last resort.
CSV_ENCODINGS = ["utf-8-sig", "cp1252", "latin-1"]

XLSX_SIGNATURE = b"PK"                              # .xlsx is a zip file
XLS_SIGNATURE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # old OLE2 format

# Something like 2023-05-12, 15/03/2023, 12.5.23
_DATE_LIKE = re.compile(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}$")


# ---------------------------------------------------------------------------
# Custom exceptions (so the UI can show a friendly message for each case)
# ---------------------------------------------------------------------------
class DataLoadError(Exception):
    """Base class for every loading problem."""


class UnsupportedFormatError(DataLoadError):
    """File extension is not .csv, .xlsx or .xls."""


class EmptyFileError(DataLoadError):
    """File (or sheet) contains no data."""


class CorruptedFileError(DataLoadError):
    """File cannot be parsed (corrupted, wrong type, malformed rows)."""


class SheetNotFoundError(DataLoadError):
    """Requested Excel sheet does not exist."""


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class LoadedDataset:
    """The DataFrame plus everything we learned about the file."""

    df: pd.DataFrame
    file_name: str
    file_path: str
    file_format: str                      # "csv" | "xlsx" | "xls"
    file_size_bytes: int
    sheet_name: Optional[str] = None      # Excel only
    available_sheets: List[str] = field(default_factory=list)
    encoding: Optional[str] = None        # CSV only
    delimiter: Optional[str] = None       # CSV only
    has_header: bool = True
    loaded_at: str = ""
    warnings: List[str] = field(default_factory=list)

    @property
    def n_rows(self) -> int:
        return len(self.df)

    @property
    def n_cols(self) -> int:
        return self.df.shape[1]

    @property
    def file_size_readable(self) -> str:
        size = float(self.file_size_bytes)
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024 or unit == "GB":
                return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} GB"

    def to_file_row(self, row: int) -> int:
        """Convert a data row number to the row number seen in Excel/Notepad."""
        return row + (1 if self.has_header else 0)

    def summary(self) -> dict:
        """File metadata for the report (Report Part 1, section A)."""
        return {
            "file_name": self.file_name,
            "file_format": self.file_format,
            "file_size": self.file_size_readable,
            "sheet_name": self.sheet_name,
            "available_sheets": self.available_sheets,
            "encoding": self.encoding,
            "delimiter": self.delimiter,
            "has_header": self.has_header,
            "rows": self.n_rows,
            "columns": self.n_cols,
            "loaded_at": self.loaded_at,
            "warnings": self.warnings,
        }


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _validate_path(file_path: Union[str, Path]) -> Path:
    path = Path(file_path)
    if not path.exists():
        raise DataLoadError(f"File not found: {path}")
    if not path.is_file():
        raise DataLoadError(f"Not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Unsupported file type '{path.suffix}'. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return path


def _is_blank(value) -> bool:
    """True for None, NaN, '' and whitespace-only text."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _looks_like_data(text: str) -> bool:
    """True if a header cell looks like a number or a date (i.e. not a name)."""
    t = str(text).strip().replace(",", "")
    if not t:
        return False
    try:
        float(t)
        return True
    except ValueError:
        return bool(_DATE_LIKE.match(t))


def _header_looks_missing(columns) -> bool:
    """
    Heuristic: if >= 30% of 'column names' are numbers or dates, the first
    row is probably data, not a header.
    """
    names = [str(c) for c in columns]
    if not names:
        return False
    share = sum(_looks_like_data(n) for n in names) / len(names)
    return share >= 0.30


def _looks_binary(path: Path) -> bool:
    """CSV text files never contain NUL bytes; binary files do."""
    with open(path, "rb") as f:
        return b"\x00" in f.read(8192)


def _detect_delimiter(path: Path, encoding: str) -> str:
    with open(path, "r", encoding=encoding, errors="replace", newline="") as f:
        sample = f.read(65536)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _read_with_header_logic(reader, has_header: Optional[bool], warnings: List[str]):
    """
    Calls reader(header) where header is 0 (first row is the header) or
    None (no header). Decides whether a header is present.
    Returns (DataFrame, header_present).
    """
    if has_header is False:
        df, header_present = reader(None), False
        warnings.append("Header row disabled by the user; columns are named column_1, column_2, ...")
    else:
        df, header_present = reader(0), True
        if has_header is None and _header_looks_missing(df.columns):
            df, header_present = reader(None), False
            warnings.append(
                "The first row looks like data, not column names, so the file was "
                "treated as having NO header (columns named column_1, column_2, ...). "
                "If this is wrong, load again with has_header=True."
            )
    if not header_present:
        df.columns = [f"column_{i}" for i in range(1, df.shape[1] + 1)]
    return df, header_present


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def _load_csv(path: Path, has_header, max_rows, warnings):
    if _looks_binary(path):
        raise CorruptedFileError(
            "This file contains binary data and does not look like a text CSV. "
            "It may be corrupted, renamed from another format, or saved as UTF-16 "
            "(re-save it as 'CSV UTF-8')."
        )
    try:
        for encoding in CSV_ENCODINGS:
            delimiter = _detect_delimiter(path, encoding)

            def reader(header, encoding=encoding, delimiter=delimiter):
                return pd.read_csv(
                    path,
                    encoding=encoding,
                    sep=delimiter,
                    dtype=str,               # keep every cell exactly as written
                    na_filter=False,         # do NOT convert 'N/A', '' etc. to NaN
                    skip_blank_lines=False,  # keep blank lines so row numbers stay true
                    header=header,
                    nrows=max_rows,
                )

            attempt_warnings: List[str] = []
            try:
                df, header_present = _read_with_header_logic(reader, has_header, attempt_warnings)
            except UnicodeDecodeError:
                logger.info("Encoding %s failed for %s, trying next", encoding, path.name)
                continue

            warnings.extend(attempt_warnings)
            if encoding != "utf-8-sig":
                warnings.append(
                    f"File is not UTF-8; it was read as '{encoding}'. If accented "
                    "characters look wrong, the file may use a different encoding."
                )
            return df, header_present, encoding, delimiter
        raise CorruptedFileError("Could not decode the file with any supported encoding.")
    except DataLoadError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise EmptyFileError("The file contains no data.") from exc
    except pd.errors.ParserError as exc:
        raise CorruptedFileError(
            f"The CSV is malformed (for example, rows with different numbers of columns): {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------
def _detect_excel_engine(path: Path, warnings: List[str]) -> str:
    """Pick openpyxl or xlrd from the file's real content, not its extension."""
    with open(path, "rb") as f:
        head = f.read(8)
    if head.startswith(XLSX_SIGNATURE):
        actual = "openpyxl"
    elif head.startswith(XLS_SIGNATURE):
        actual = "xlrd"
    else:
        raise CorruptedFileError(
            "This is not a valid Excel file. It may be corrupted, or it may be a "
            "different file type that was renamed to .xlsx/.xls."
        )
    expected = "openpyxl" if path.suffix.lower() == ".xlsx" else "xlrd"
    if actual != expected:
        warnings.append(
            f"File extension is '{path.suffix}' but the content is "
            f"{'.xlsx' if actual == 'openpyxl' else '.xls'} format; it was read accordingly."
        )
    return actual


def _read_sheet_names(path: Path, engine: str) -> List[str]:
    try:
        with pd.ExcelFile(path, engine=engine) as xl:
            return list(xl.sheet_names)
    except PermissionError:
        raise
    except Exception as exc:
        raise CorruptedFileError(
            "Could not open the Excel file. It may be corrupted or password-protected "
            f"({type(exc).__name__}: {exc})"
        ) from exc


def list_excel_sheets(file_path: Union[str, Path]) -> List[str]:
    """Return the sheet names of an Excel file (used by the sheet selector)."""
    path = _validate_path(file_path)
    if path.suffix.lower() not in {".xlsx", ".xls"}:
        raise UnsupportedFormatError("Sheet selection only applies to Excel files.")
    try:
        return _read_sheet_names(path, _detect_excel_engine(path, []))
    except PermissionError as exc:
        raise DataLoadError(f"Permission denied for {path.name}. Close it in Excel and retry.") from exc


def _choose_sheet(sheets: List[str], sheet_name, warnings: List[str]) -> str:
    if not sheets:
        raise EmptyFileError("The workbook contains no sheets.")
    if sheet_name is None:
        if len(sheets) > 1:
            warnings.append(
                f"Workbook has {len(sheets)} sheets ({', '.join(map(repr, sheets))}); "
                f"loaded the first sheet '{sheets[0]}'. Pass sheet_name to choose another."
            )
        return sheets[0]
    if isinstance(sheet_name, int):
        if not 0 <= sheet_name < len(sheets):
            raise SheetNotFoundError(
                f"Sheet index {sheet_name} is out of range. Available sheets: {sheets}"
            )
        return sheets[sheet_name]
    if sheet_name not in sheets:
        raise SheetNotFoundError(f"Sheet '{sheet_name}' not found. Available sheets: {sheets}")
    return sheet_name


def _load_excel(path: Path, sheet_name, has_header, max_rows, warnings):
    engine = _detect_excel_engine(path, warnings)
    sheets = _read_sheet_names(path, engine)
    chosen = _choose_sheet(sheets, sheet_name, warnings)

    def reader(header):
        return pd.read_excel(
            path, sheet_name=chosen, engine=engine, header=header,
            dtype=object, na_filter=False, nrows=max_rows,
        )

    try:
        df, header_present = _read_with_header_logic(reader, has_header, warnings)
    except PermissionError:
        raise
    except Exception as exc:
        raise CorruptedFileError(
            f"Could not read sheet '{chosen}' ({type(exc).__name__}: {exc})"
        ) from exc
    return df, header_present, sheets, chosen


# ---------------------------------------------------------------------------
# Final clean-up shared by CSV and Excel
# ---------------------------------------------------------------------------
def _finalise(df: pd.DataFrame, header_present: bool, warnings: List[str]) -> pd.DataFrame:
    """Name columns, trim trailing blank rows, and set the 1-based row index."""
    df.columns = [str(c) for c in df.columns]

    # Excel/CSV give blank header cells the name 'Unnamed: 3'
    if header_present:
        renamed = []
        new_cols = []
        for i, col in enumerate(df.columns, start=1):
            if col.startswith("Unnamed:"):
                new_cols.append(f"column_{i}")
                renamed.append(i)
            else:
                new_cols.append(col)
        if renamed:
            df.columns = new_cols
            warnings.append(f"Missing column name(s) at position(s) {renamed}; named column_<position>.")

    if len(df) == 0:
        raise EmptyFileError("The file has a header but no data rows.")

    blank = df.apply(lambda s: s.map(_is_blank))
    blank_rows = blank.all(axis=1).to_numpy()
    if blank_rows.all():
        raise EmptyFileError("The file contains only blank rows.")

    # Trailing blank rows (common in Excel) carry no information: drop them.
    last_data = int(np.flatnonzero(~blank_rows)[-1])
    n_trailing = len(df) - 1 - last_data
    if n_trailing:
        df = df.iloc[: last_data + 1].copy()
        blank = blank.iloc[: last_data + 1]
        blank_rows = blank_rows[: last_data + 1]
        warnings.append(f"Ignored {n_trailing} completely blank row(s) at the end of the file.")

    # Blank rows in the MIDDLE are kept (so row numbers stay true) but reported.
    interior = (np.flatnonzero(blank_rows) + 1).tolist()
    if interior:
        shown = interior[:10]
        more = "..." if len(interior) > 10 else ""
        warnings.append(f"{len(interior)} completely blank row(s) inside the data: rows {shown}{more}")

    empty_cols = list(df.columns[blank.all(axis=0).to_numpy()])
    if empty_cols:
        warnings.append(f"Completely empty column(s): {empty_cols}")

    df.index = pd.RangeIndex(start=1, stop=len(df) + 1, name="row")
    return df


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def load_file(
    file_path: Union[str, Path],
    sheet_name: Union[str, int, None] = None,
    has_header: Optional[bool] = None,
    max_rows: Optional[int] = None,
) -> LoadedDataset:
    """
    Load a CSV / XLSX / XLS file.

    Parameters
    ----------
    file_path  : path to the file.
    sheet_name : Excel only. Sheet name or 0-based position (default: first sheet).
    has_header : None = auto-detect, True = force header, False = no header.
    max_rows   : read only the first N data rows (useful for huge files).

    Returns a LoadedDataset. Raises a DataLoadError subclass on failure.
    """
    path = _validate_path(file_path)
    ext = path.suffix.lower()
    size = path.stat().st_size
    if size == 0:
        raise EmptyFileError(f"'{path.name}' is empty (0 bytes).")

    warnings: List[str] = []
    sheets: List[str] = []
    chosen_sheet = None
    encoding = delimiter = None

    try:
        if ext == ".csv":
            df, header_present, encoding, delimiter = _load_csv(path, has_header, max_rows, warnings)
        else:
            df, header_present, sheets, chosen_sheet = _load_excel(
                path, sheet_name, has_header, max_rows, warnings
            )
    except PermissionError as exc:
        raise DataLoadError(
            f"Permission denied for '{path.name}'. If it is open in Excel, close it and try again."
        ) from exc

    df = _finalise(df, header_present, warnings)

    dataset = LoadedDataset(
        df=df,
        file_name=path.name,
        file_path=str(path),
        file_format=ext.lstrip("."),
        file_size_bytes=size,
        sheet_name=chosen_sheet,
        available_sheets=sheets,
        encoding=encoding,
        delimiter=delimiter,
        has_header=header_present,
        loaded_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        warnings=warnings,
    )
    logger.info("Loaded %s: %d rows x %d columns", path.name, dataset.n_rows, dataset.n_cols)
    return dataset