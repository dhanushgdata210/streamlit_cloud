"""
profiler.py
-----------
Dataset understanding / profiling (Report Part 1).

Takes the RAW DataFrame from loader.py and works out:
  * what type each column really is (Integer, Float, Text/String,
    Date/Datetime, Boolean, or Empty),
  * missing-value statistics (null / empty / whitespace / placeholder),
  * numerical, categorical and date summaries,
  * type inconsistencies (e.g. the text "Unknown" inside an age column).

The profiler only DESCRIBES the data. Formal, row-level issue logging with
severities is done later by checks.py. The DataFrame is never modified.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# --- Inferred column types (what the report shows) --------------------------
T_INT = "Integer"
T_FLOAT = "Float"
T_TEXT = "Text/String"
T_DATE = "Date/Datetime"
T_BOOL = "Boolean"
T_EMPTY = "Empty"

# --- Kind of a single value --------------------------------------------------
K_BOOL = "boolean"
K_INT = "integer"
K_FLOAT = "float"
K_DATE = "date"
K_BAD_DATE = "invalid_date"   # looks like a date but is impossible (2023-13-45)
K_TEXT = "text"

# Placeholders treated as "missing". Fully configurable via ProfilerConfig.
DEFAULT_PLACEHOLDERS = ("n/a", "na", "null", "none", "nan", "nil",
                        "#n/a", "-", "--", "?", "-999")

_BOOL_TEXT = {"true", "false", "yes", "no", "y", "n"}
_INT_RE = re.compile(r"^[+-]?\d+$")
_LEADING_ZERO_RE = re.compile(r"^[+-]?0\d+$")           # 007, 00123 -> codes
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
# a / sep / b / sep / c  with optional time part: 2023-05-12, 15/03/2023 ...
_DATE_RE = re.compile(
    r"^(\d{1,4})([-/.])(\d{1,2})\2(\d{1,4})"
    r"(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?$"
)

# Which "family" of value is expected for each inferred column type
_EXPECTED_FAMILY = {T_INT: "numeric", T_FLOAT: "numeric", T_DATE: "date",
                    T_BOOL: "boolean", T_TEXT: "text"}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class ProfilerConfig:
    """All tunable settings in one place (nothing is hard-coded elsewhere)."""

    placeholders: Set[str] = field(default_factory=lambda: set(DEFAULT_PLACEHOLDERS))
    dayfirst: bool = True             # 03/04/2023 means 3 April (not March 4)
    type_threshold: float = 0.80      # share of values needed to decide a type
    top_n: int = 5                    # top categories shown
    sample_size: int = 5              # sample values shown per column
    max_categories: int = 20          # a text column is "categorical" up to this
    max_category_ratio: float = 0.5   # ...and if unique/non-null is at most this
    rare_threshold_pct: float = 5.0   # category rarer than this % is "rare"

    missing_codes: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        self.placeholders.update(self.missing_codes)
        self.placeholders = {str(p).strip().lower() for p in self.placeholders}


# ---------------------------------------------------------------------------
# Value-level helpers
# ---------------------------------------------------------------------------
def _is_null(value: Any) -> bool:
    """True for None, NaN, NaT."""
    if value is None:
        return True
    if isinstance(value, str):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _placeholder_key(value: Any) -> Optional[str]:
    """Normalise a value so it can be compared with the placeholder set.
    -999, -999.0 and '-999.0' all become '-999'."""
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, str):
        s = value.strip().lower()
        if _FLOAT_RE.match(s):
            try:
                f = float(s)
                if f.is_integer():
                    return str(int(f))
            except (ValueError, OverflowError):
                pass
        return s
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return str(int(f)) if f.is_integer() else repr(f)
    return None


def missing_reason(value: Any, placeholders: Set[str]) -> Optional[str]:
    """Return why a value counts as missing, or None if it is a real value.

    Reasons: 'null', 'empty_string', 'whitespace_only', 'placeholder'.
    (In a CSV, a truly empty field arrives as '' so it shows as 'empty_string'.)
    """
    if _is_null(value):
        return "null"
    if isinstance(value, str):
        if value == "":
            return "empty_string"
        if value.strip() == "":
            return "whitespace_only"
    key = _placeholder_key(value)
    if key is not None and key in placeholders:
        return "placeholder"
    return None


def parse_date_string(text: str, dayfirst: bool = True
                      ) -> Tuple[str, Optional[pd.Timestamp], Optional[str]]:
    """
    Try to read text as a date.

    Returns (status, timestamp, format_label) where status is
      'date'     - a valid date was found,
      'invalid'  - it has the SHAPE of a date but is impossible (2023-13-45),
      'not_date' - it does not look like a date at all.
    """
    m = _DATE_RE.match(text.strip())
    if not m:
        return "not_date", None, None
    a, sep, b, c, hh, mm, ss = m.groups()
    hour, minute, second = int(hh or 0), int(mm or 0), int(ss or 0)

    def build(year: int, month: int, day: int) -> Optional[pd.Timestamp]:
        try:
            return pd.Timestamp(datetime(year, month, day, hour, minute, second))
        except (ValueError, OverflowError):   # also covers out-of-bounds years
            return None

    def try_day_month_orders(year: int, year_label: str):
        """Read the two leading numbers as DD/MM or MM/DD."""
        first, second_ = int(a), int(b)
        orders = ["DD", "MM"] if dayfirst else ["MM", "DD"]
        for lead in orders:
            ts = build(year, second_, first) if lead == "DD" else build(year, first, second_)
            if ts is not None:
                other = "MM" if lead == "DD" else "DD"
                return "date", ts, f"{lead}{sep}{other}{sep}{year_label}"
        return "invalid", None, None

    if len(a) == 4:                                   # YYYY-MM-DD
        ts = build(int(a), int(b), int(c))
        if ts is None:
            return "invalid", None, None
        return "date", ts, f"YYYY{sep}MM{sep}DD"
    if len(c) == 4:                                   # DD/MM/YYYY or MM/DD/YYYY
        return try_day_month_orders(int(c), "YYYY")
    if len(c) == 2 and len(a) <= 2 and sep in "/-":   # two-digit year
        yy = int(c)
        return try_day_month_orders(2000 + yy if yy <= 68 else 1900 + yy, "YY")
    return "not_date", None, None


def classify_value(value: Any, config: ProfilerConfig):
    """
    Describe ONE cell. Returns the tuple
        (missing_reason, kind, number, timestamp, date_format, canonical_text)
    Works for CSV text AND for the native Python types Excel gives us
    (int, float, bool, datetime).
    """
    reason = missing_reason(value, config.placeholders)
    if reason:
        return reason, None, np.nan, pd.NaT, None, None

    if isinstance(value, (bool, np.bool_)):
        return None, K_BOOL, np.nan, pd.NaT, None, str(bool(value)).lower()

    if isinstance(value, (datetime, date)):            # Excel real dates
        try:
            ts = pd.Timestamp(value)
            return None, K_DATE, np.nan, ts, "native date", str(ts)
        except (ValueError, OverflowError):
            return None, K_BAD_DATE, np.nan, pd.NaT, None, str(value)

    if isinstance(value, (int, np.integer)):
        return None, K_INT, float(value), pd.NaT, None, str(int(value))

    if isinstance(value, (float, np.floating)):
        f = float(value)
        if not np.isfinite(f):
            return None, K_TEXT, np.nan, pd.NaT, None, str(value)
        if f.is_integer():                 # Excel stores 25 as 25.0
            return None, K_INT, f, pd.NaT, None, str(int(f))
        return None, K_FLOAT, f, pd.NaT, None, repr(f)

    if isinstance(value, str):
        s = value.strip()
        lower = s.lower()
        if lower in _BOOL_TEXT:
            return None, K_BOOL, np.nan, pd.NaT, None, lower
        if _LEADING_ZERO_RE.match(s):      # '007' is a code, not the number 7
            return None, K_TEXT, np.nan, pd.NaT, None, s
        if _INT_RE.match(s):
            return None, K_INT, float(s), pd.NaT, None, str(int(s))
        if _FLOAT_RE.match(s):
            try:
                f = float(s)
                if np.isfinite(f):
                    return None, K_FLOAT, f, pd.NaT, None, s
            except (ValueError, OverflowError):
                pass
        status, ts, label = parse_date_string(s, config.dayfirst)
        if status == "date":
            return None, K_DATE, np.nan, ts, label, s
        if status == "invalid":
            return None, K_BAD_DATE, np.nan, pd.NaT, None, s
        return None, K_TEXT, np.nan, pd.NaT, None, s

    return None, K_TEXT, np.nan, pd.NaT, None, str(value)   # anything else


# ---------------------------------------------------------------------------
# Column-level analysis
# ---------------------------------------------------------------------------
@dataclass
class ColumnAnalysis:
    """Cell-by-cell description of one column. Every Series shares the
    DataFrame's 1-based row index, so row numbers are never lost.
    checks.py will reuse this in Step 4."""

    name: str
    reason: pd.Series        # missing reason, or None for real values
    kind: pd.Series          # K_* kind, or None for missing values
    number: pd.Series        # numeric value (NaN if not numeric)
    timestamp: pd.Series     # parsed date (NaT if not a valid date)
    date_format: pd.Series   # e.g. 'YYYY-MM-DD'
    canon: pd.Series         # cleaned text version of the value


def analyze_column(name: str, series: pd.Series, config: ProfilerConfig) -> ColumnAnalysis:
    idx = series.index
    results = [classify_value(v, config) for v in series.tolist()]
    if results:
        reason, kind, number, ts, fmt, canon = (list(x) for x in zip(*results))
    else:
        reason = kind = number = ts = fmt = canon = []
    return ColumnAnalysis(
        name=name,
        reason=pd.Series(reason, index=idx, dtype=object),
        kind=pd.Series(kind, index=idx, dtype=object),
        number=pd.Series(number, index=idx, dtype=float),
        timestamp=pd.Series(pd.to_datetime(pd.Series(ts, index=idx)), index=idx),
        date_format=pd.Series(fmt, index=idx, dtype=object),
        canon=pd.Series(canon, index=idx, dtype=object),
    )


def infer_type(kind_counts: Dict[str, int], threshold: float = 0.80) -> str:
    """Decide a column's type from the kinds of its non-missing values."""
    n = sum(kind_counts.values())
    if n == 0:
        return T_EMPTY
    n_bool = kind_counts.get(K_BOOL, 0)
    n_int = kind_counts.get(K_INT, 0)
    n_float = kind_counts.get(K_FLOAT, 0)
    n_date = kind_counts.get(K_DATE, 0) + kind_counts.get(K_BAD_DATE, 0)
    if n_bool / n >= threshold:
        return T_BOOL
    if (n_int + n_float) / n >= threshold:
        return T_FLOAT if n_float else T_INT
    if n_date / n >= threshold:
        return T_DATE
    return T_TEXT


def _family(kind: str, inferred: str) -> str:
    """Group kinds into families used for mixed-type detection."""
    if kind == K_BOOL:
        # 'Y'/'N' inside a text column are just text, not a type problem
        return "boolean" if inferred == T_BOOL else "text"
    if kind in (K_INT, K_FLOAT):
        return "numeric"
    if kind in (K_DATE, K_BAD_DATE):
        return "date"
    return "text"


def _short(text: Any, width: int = 30) -> str:
    s = str(text)
    return s if len(s) <= width else s[: width - 3] + "..."


def _type_issues(name, a, inferred, present, fam, family_counts) -> List[dict]:
    """Observations about type inconsistencies in one column."""
    issues: List[dict] = []
    expected = _EXPECTED_FAMILY.get(inferred)
    n_present = int(present.sum())
    if expected and n_present:
        for family, count in family_counts.items():
            if family == expected:
                continue
            rows = fam.index[fam == family].tolist()
            examples = [a.canon.loc[r] for r in rows[:3]]
            desc = ("non-numeric text" if (expected == "numeric" and family == "text")
                    else f"{family} value(s)")
            share = family_counts.get(expected, 0) / n_present * 100
            shown = rows[:5]
            more = ", ..." if len(rows) > 5 else ""
            issues.append({
                "column": name, "issue": "mixed_types", "count": len(rows),
                "rows": rows[:10], "examples": examples,
                "message": (f"Column '{name}' looks like {inferred} ({share:.0f}% of values), "
                            f"but {len(rows)} value(s) are {desc} "
                            f"(e.g. {', '.join(repr(_short(e)) for e in examples)}) "
                            f"at row(s) {shown}{more}."),
            })
    if inferred == T_DATE:
        bad_rows = a.kind.index[(a.kind == K_BAD_DATE)].tolist()
        if bad_rows:
            examples = [a.canon.loc[r] for r in bad_rows[:3]]
            issues.append({
                "column": name, "issue": "unparseable_dates", "count": len(bad_rows),
                "rows": bad_rows[:10], "examples": examples,
                "message": (f"Column '{name}' has {len(bad_rows)} impossible date(s) "
                            f"(e.g. {', '.join(repr(e) for e in examples)}) at row(s) {bad_rows[:5]}."),
            })
        fmts = a.date_format.dropna().value_counts()
        if len(fmts) > 1:
            listing = ", ".join(f"{k} ({v})" for k, v in fmts.items())
            issues.append({
                "column": name, "issue": "inconsistent_date_formats",
                "count": int(fmts.iloc[1:].sum()), "rows": [], "examples": list(fmts.index),
                "message": f"Column '{name}' mixes date formats: {listing}.",
            })
    return issues


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
NUMERIC_COLS = ["column", "count", "min", "max", "mean", "median", "std",
                "q1", "q3", "iqr", "ignored_non_numeric", "note"]
CATEGORICAL_COLS = ["column", "unique_categories", "top_value", "top_count",
                    "top_pct", "rare_categories"]
DATE_COLS = ["column", "earliest", "latest", "unique_dates", "unparseable",
             "formats", "frequency", "missing_periods_count", "missing_periods"]


def _r(x: float, digits: int = 4):
    return None if x is None or pd.isna(x) else round(float(x), digits)


def _numeric_summary(name, a, present) -> dict:
    mask = a.kind.isin([K_INT, K_FLOAT])
    vals = a.number[mask].astype(float)
    n = len(vals)
    row = {"column": name, "count": n,
           "ignored_non_numeric": int(present.sum()) - n, "note": ""}
    if n == 0:
        row.update({k: None for k in ["min", "max", "mean", "median", "std", "q1", "q3", "iqr"]})
        return row
    q1, q3 = np.percentile(vals, [25, 75])
    std = vals.std(ddof=1) if n > 1 else np.nan
    row.update({"min": _r(vals.min()), "max": _r(vals.max()), "mean": _r(vals.mean()),
                "median": _r(vals.median()), "std": _r(std),
                "q1": _r(q1), "q3": _r(q3), "iqr": _r(q3 - q1)})
    if n < 2:
        row["note"] = "fewer than 2 values: std undefined"
    elif vals.nunique() == 1:
        row["note"] = "constant column"
    return row


def _categorical_profile(name, a, present, cfg) -> Tuple[dict, pd.DataFrame]:
    counts = a.canon[present].value_counts()
    total = int(counts.sum())
    pct = counts / total * 100
    dist = pd.DataFrame({"value": counts.index, "count": counts.values,
                         "pct": pct.round(2).values})
    rare = dist[dist["pct"] < cfg.rare_threshold_pct]["value"].tolist()
    row = {"column": name, "unique_categories": len(dist),
           "top_value": dist["value"].iloc[0], "top_count": int(dist["count"].iloc[0]),
           "top_pct": float(dist["pct"].iloc[0]),
           "rare_categories": ", ".join(map(str, rare))}
    return row, dist.head(cfg.top_n).reset_index(drop=True)


def _detect_frequency(unique: pd.DatetimeIndex) -> Optional[str]:
    """Guess the sampling frequency from the gaps between distinct dates."""
    if len(unique) < 3:
        return None
    gaps = pd.Series(unique).diff().dt.days.dropna().astype(int)

    def gap_class(g: int) -> Optional[str]:
        if g == 1: return "Daily"
        if g == 7: return "Weekly"
        if 28 <= g <= 31: return "Monthly"
        if 89 <= g <= 92: return "Quarterly"
        if 365 <= g <= 366: return "Yearly"
        return None

    classes = gaps.map(gap_class).dropna()
    if classes.empty:
        return None
    top = classes.value_counts()
    if top.iloc[0] / len(gaps) < 0.6:       # not regular enough to name
        return None
    label = top.index[0]
    if label == "Daily" and (unique.dayofweek < 5).all() and (gaps == 3).any():
        return "Business days"
    return label


def _missing_periods(unique: pd.DatetimeIndex, freq: str) -> List[str]:
    """Periods between first and last date that have no observation."""
    lo, hi = unique.min(), unique.max()
    if freq in ("Daily", "Business days", "Weekly") and (hi - lo).days > 200_000:
        return []
    present = set(unique)
    if freq == "Daily":
        return [d.strftime("%Y-%m-%d") for d in pd.date_range(lo, hi, freq="D") if d not in present]
    if freq == "Business days":
        return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(lo, hi) if d not in present]
    if freq == "Weekly":
        return [d.strftime("%Y-%m-%d") for d in pd.date_range(lo, hi, freq="7D") if d not in present]
    if freq == "Monthly":
        have = set(unique.to_period("M"))
        return [str(p) for p in pd.period_range(lo, hi, freq="M") if p not in have]
    if freq == "Quarterly":
        have = set(unique.to_period("Q"))
        return [str(p) for p in pd.period_range(lo, hi, freq="Q") if p not in have]
    if freq == "Yearly":
        years = set(unique.year)
        return [str(y) for y in range(lo.year, hi.year + 1) if y not in years]
    return []


def _date_summary(name, a) -> dict:
    valid = a.timestamp.dropna()
    fmts = a.date_format.dropna().value_counts()
    row = {"column": name, "earliest": None, "latest": None, "unique_dates": 0,
           "unparseable": int((a.kind == K_BAD_DATE).sum()),
           "formats": ", ".join(f"{k} ({v})" for k, v in fmts.items()),
           "frequency": None, "missing_periods_count": 0, "missing_periods": ""}
    if valid.empty:
        return row
    has_time = bool((valid != valid.dt.normalize()).any())
    out_fmt = "%Y-%m-%d %H:%M:%S" if has_time else "%Y-%m-%d"
    row["earliest"] = valid.min().strftime(out_fmt)
    row["latest"] = valid.max().strftime(out_fmt)
    unique = pd.DatetimeIndex(valid.dt.normalize().unique()).sort_values()
    row["unique_dates"] = len(unique)
    freq = _detect_frequency(unique)
    row["frequency"] = freq or ("Irregular" if len(unique) >= 3 else "Not enough dates")
    if freq:
        missing = _missing_periods(unique, freq)
        row["missing_periods_count"] = len(missing)
        row["missing_periods"] = ", ".join(missing[:12]) + (" ..." if len(missing) > 12 else "")
    return row


# ---------------------------------------------------------------------------
# Result container + main entry point
# ---------------------------------------------------------------------------
@dataclass
class DatasetProfile:
    file_info: dict
    overview: dict
    columns: pd.DataFrame
    numeric: pd.DataFrame
    categorical: pd.DataFrame
    category_distributions: Dict[str, pd.DataFrame]
    dates: pd.DataFrame
    type_issues: List[dict]
    config: ProfilerConfig


def profile_dataset(data, config: Optional[ProfilerConfig] = None) -> DatasetProfile:
    """
    Profile a LoadedDataset (from loader.py) or a plain DataFrame.
    The input is never modified.
    """
    cfg = config or ProfilerConfig()
    if hasattr(data, "df") and hasattr(data, "summary"):
        df, file_info = data.df, dict(data.summary())
    elif isinstance(data, pd.DataFrame):
        df, file_info = data, {}
    else:
        raise TypeError("profile_dataset expects a LoadedDataset or a pandas DataFrame.")

    # A plain DataFrame has a 0-based index; make the row numbers 1-based.
    if isinstance(df.index, pd.RangeIndex) and df.index.start == 0:
        df = df.copy()
        df.index = pd.RangeIndex(1, len(df) + 1, name="row")

    file_info["analysed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    inventory, numeric_rows, cat_rows, date_rows = [], [], [], []
    distributions: Dict[str, pd.DataFrame] = {}
    type_issues: List[dict] = []
    n_rows = len(df)
    excluded = 0
    code_counts = {}
    for pos, name in enumerate(df.columns):
        series = df.iloc[:, pos]
        a = analyze_column(name, series, cfg)
        present = a.reason.isna()
        n_present = int(present.sum())

        kind_counts = a.kind[present].value_counts().to_dict()
        inferred = infer_type(kind_counts, cfg.type_threshold)
        fam = a.kind[present].map(lambda k: _family(k, inferred))
        family_counts = fam.value_counts().to_dict()
        expected = _EXPECTED_FAMILY.get(inferred)
        mixed = bool(expected) and any(f != expected for f in family_counts)

        reasons = a.reason.value_counts().to_dict()
        n_missing = n_rows - n_present
        exempt = 0
        if cfg.missing_codes:
            for raw in series[a.reason.eq("placeholder")]:
                reason = cfg.missing_codes.get(_placeholder_key(raw))
                if reason:
                    code_counts[reason] = code_counts.get(reason, 0) + 1
                    if reason.casefold() == "not applicable":
                        excluded += 1
                        exempt += 1
        n_missing -= exempt
        applicable = n_rows - exempt
        unique_count = int(a.canon[present].nunique())
        samples = [_short(v) for v in pd.unique(a.canon[present])[: cfg.sample_size]]

        inventory.append({
            "column": name,
            "inferred_type": inferred,
            "pandas_dtype": str(series.dtype),
            "non_null_count": n_present,
            "missing_count": n_missing,
            "not_applicable": exempt,
            "missing_pct": round(n_missing / applicable * 100, 2) if applicable else 0.0,
            "missing_null": reasons.get("null", 0),
            "missing_empty_string": reasons.get("empty_string", 0),
            "missing_whitespace_only": reasons.get("whitespace_only", 0),
            "missing_placeholder": reasons.get("placeholder", 0) - exempt,
            "unique_count": unique_count,
            "sample_values": " | ".join(samples),
            "mixed_types": mixed,
            "type_distribution": ", ".join(f"{k}: {v}" for k, v in family_counts.items()),
        })

        type_issues.extend(_type_issues(name, a, inferred, present, fam, family_counts))

        if inferred in (T_INT, T_FLOAT):
            numeric_rows.append(_numeric_summary(name, a, present))
        elif inferred == T_DATE:
            date_rows.append(_date_summary(name, a))
        if (inferred in (T_TEXT, T_BOOL) and 0 < unique_count <= cfg.max_categories
                and unique_count / n_present <= cfg.max_category_ratio):
            row, dist = _categorical_profile(name, a, present, cfg)
            cat_rows.append(row)
            distributions[name] = dist

    inv = pd.DataFrame(inventory)
    total_cells = n_rows * df.shape[1]
    missing_cells = int(inv["missing_count"].sum()) if len(inv) else 0
    total_cells -= excluded
    overview = {
        "excluded_cells": excluded,
        "coded_reasons": code_counts,
        "rows": n_rows,
        "columns": df.shape[1],
        "total_cells": total_cells,
        "missing_cells": missing_cells,
        "completeness_pct": round(100 * (1 - missing_cells / total_cells), 2) if total_cells else 0.0,
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1024 ** 2, 3),
        "type_counts": inv["inferred_type"].value_counts().to_dict(),
        "columns_with_missing": int((inv["missing_count"] > 0).sum()),
        "empty_columns": inv.loc[inv["inferred_type"] == T_EMPTY, "column"].tolist(),
        "constant_columns": inv.loc[(inv["unique_count"] == 1) & (inv["non_null_count"] > 1),
                                    "column"].tolist(),
    }

    logger.info("Profiled %d rows x %d columns", n_rows, df.shape[1])
    return DatasetProfile(
        file_info=file_info,
        overview=overview,
        columns=inv,
        numeric=pd.DataFrame(numeric_rows, columns=NUMERIC_COLS),
        categorical=pd.DataFrame(cat_rows, columns=CATEGORICAL_COLS),
        category_distributions=distributions,
        dates=pd.DataFrame(date_rows, columns=DATE_COLS),
        type_issues=type_issues,
        config=cfg,
    )