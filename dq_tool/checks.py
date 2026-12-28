"""
checks.py
---------
Data-quality validation checks.

Every check is an independent function:

    @register_check("name")
    def check_something(ctx: CheckContext) -> List[Issue]: ...

It receives a CheckContext (the data + settings) and RETURNS a list of
Issue objects. run_all_checks() calls every registered check and collects
the results in an IssueLog. To add a new validation rule, write one new
function and decorate it. Nothing else needs to change.

Row numbers are the 1-based "data row" numbers set by loader.py.
Datasets are never modified.

Implemented so far (Step 4A): missing / incomplete data.
"""

import difflib
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from rapidfuzz import fuzz, process
from dq_tool.rules import CrossRule
from dq_tool.profiler import (
    K_DATE, _placeholder_key,
    K_BAD_DATE, K_FLOAT, K_INT, T_BOOL, T_DATE, T_EMPTY, T_FLOAT, T_INT, T_TEXT,
    _EXPECTED_FAMILY, _family,
    ColumnAnalysis, ProfilerConfig, analyze_column, infer_type,
)


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants: severities, categories
# ---------------------------------------------------------------------------
CRITICAL, HIGH, MEDIUM, LOW, INFO = "Critical", "High", "Medium", "Low", "Informational"
SEVERITIES = [CRITICAL, HIGH, MEDIUM, LOW, INFO]                  # worst first
SEVERITY_RANK = {name: rank for rank, name in enumerate(SEVERITIES)}

CAT_MISSING = "Missing and Incomplete Data"
CAT_OUTLIER = "Outliers and Anomalies"
CAT_FORMAT = "Format, Type and Constraint"
CAT_DUPLICATE = "Duplicates"
CAT_CONSISTENCY = "Consistency"
CAT_TIME = "Time series"
CAT_SYSTEM = "System"

# profiler's missing reason -> issue_type name used in the log
MISSING_ISSUE_TYPES = {
    "null": "null_value",
    "empty_string": "empty_string",
    "whitespace_only": "whitespace_only",
    "placeholder": "placeholder_value",
}


# ---------------------------------------------------------------------------
# Issue + IssueLog
# ---------------------------------------------------------------------------
def display_value(value: Any) -> str:
    """Readable text for a raw cell value (so blanks are visible in reports)."""
    if value is None:
        return "<null>"
    if not isinstance(value, str):
        try:
            if pd.isna(value):
                return "<null>"
        except (TypeError, ValueError):
            pass
    if isinstance(value, str):
        if value == "":
            return "<empty>"
        if value.strip() == "":
            return "<whitespace>"
    return str(value)


@dataclass
class Issue:
    """One finding. row=None means a dataset-level issue."""

    row: Optional[int]
    column: Optional[str]
    category: str
    issue_type: str
    value: Any
    expected: str
    method: str
    severity: str
    explanation: str
    issue_id: str = ""          # assigned by IssueLog.add()

    def __post_init__(self):
        if self.severity not in SEVERITY_RANK:
            raise ValueError(f"Unknown severity '{self.severity}'. Use one of {SEVERITIES}")

    @property
    def level(self) -> str:
        return "dataset" if self.row is None else "row"


class IssueLog:
    """Ordered collection of Issues."""

    COLUMNS = ["issue_id", "level", "row", "column", "category", "issue_type",
               "value", "expected", "method", "severity", "explanation"]

    def __init__(self):
        self._issues: List[Issue] = []
        self.coverage = {}

    def add(self, issue: Issue) -> Issue:
        issue.issue_id = f"ISS-{len(self._issues) + 1:05d}"
        self._issues.append(issue)
        return issue

    def extend(self, issues) -> None:
        for issue in issues:
            self.add(issue)

    def __len__(self) -> int:
        return len(self._issues)

    def __iter__(self) -> Iterator[Issue]:
        return iter(self._issues)

    def to_dataframe(self) -> pd.DataFrame:
        records = [{
            "issue_id": i.issue_id, "level": i.level, "row": i.row,
            "column": i.column, "category": i.category, "issue_type": i.issue_type,
            "value": display_value(i.value), "expected": i.expected,
            "method": i.method, "severity": i.severity, "explanation": i.explanation,
        } for i in self._issues]
        df = pd.DataFrame(records, columns=self.COLUMNS)
        df["row"] = df["row"].astype("Int64")          # integers, with blanks allowed
        return df

    def count_by(self, field_name: str) -> Dict[str, int]:
        """e.g. count_by('severity') -> {'High': 3, 'Low': 12}"""
        counts: Dict[str, int] = {}
        for issue in self._issues:
            key = getattr(issue, field_name)
            counts[key] = counts.get(key, 0) + 1
        return counts


# ---------------------------------------------------------------------------
# Settings + context
# ---------------------------------------------------------------------------
@dataclass
class CheckConfig:
    """Settings for the checks (rules.py will fill this from JSON in Step 5)."""

    required_columns: List[str] = field(default_factory=list)
    skip_columns: List[str] = field(default_factory=list)
    missing_high_pct: float = 50.0       # >= this % missing -> High
    missing_medium_pct: float = 20.0     # >= this % missing -> Medium, else Low

    # --- outliers (4B) ---
    # {"age": (0, 120), "cases": (0, None)}  ->  None means "no limit on that side"
    numeric_limits: Dict[str, Tuple[Optional[float], Optional[float]]] = field(default_factory=dict)
    domain_severity: str = HIGH          # severity of a domain-limit violation
    iqr_multiplier: float = 1.5          # fences = Q1 - k*IQR, Q3 + k*IQR
    zscore_threshold: float = 3.0        # flag |Z| > this
    outlier_min_samples: int = 10        # skip statistical tests below this many numbers
    outlier_skip_columns: List[str] = field(default_factory=list)
    # --- format / type / constraints (4C) ---
    # {"age": "integer"}  allowed: integer, float, numeric, text, date, boolean
    expected_types: Dict[str, str] = field(default_factory=dict)
    email_columns: List[str] = field(default_factory=list)
    auto_detect_email: bool = True       # also treat columns named *email* as emails
    id_patterns: Dict[str, str] = field(default_factory=dict)      # {"patient_id": r"^P\d{4}$"}
    regex_patterns: Dict[str, str] = field(default_factory=dict)   # any other column
    allowed_values: Dict[str, List[Any]] = field(default_factory=dict)  # {"sex": ["Male", "Female"]}
    type_mismatch_severity: str = MEDIUM
    invalid_date_severity: str = HIGH
    date_format_severity: str = MEDIUM
    category_severity: str = MEDIUM
    pattern_severity: str = MEDIUM
    formatting_severity: str = LOW
    max_invalid_share: float = 0.5       # above this share of invalid values, assume the rule is wrong
    # --- duplicates (4D) ---
    unique_columns: List[str] = field(default_factory=list)          # e.g. ["patient_id"]
    near_duplicate_columns: List[str] = field(default_factory=list)  # e.g. ["name", "address"]
    near_duplicate_threshold: float = 90.0     # similarity (0-100) needed to flag a pair
    near_duplicate_min_length: int = 4         # shorter values are ignored
    near_duplicate_max_values: int = 10000     # more distinct values than this: check skipped
    max_duplicate_share: float = 0.5           # above this share of exact copies, assume no key exists
    exact_duplicate_severity: str = MEDIUM
    duplicate_id_severity: str = HIGH
    near_duplicate_severity: str = LOW
    cross_rules: List[CrossRule] = field(default_factory=list)
    match_on: Optional[str] = None
    match_text: Optional[str] = None
    start_period: Optional[str] = None
    end_period: Optional[str] = None
    seasonal: bool = False
    time_column: Optional[str] = None
    time_group: Optional[str] = None
    time_frequency: str = "Monthly"
    time_values: List[str] = field(default_factory=list)


def _norm(name: str) -> str:
    return str(name).strip().lower()


class CheckContext:
    """Everything a check needs: the data, the settings, cached analyses."""

    def __init__(self, data, profiler_config: Optional[ProfilerConfig] = None,
                 check_config: Optional[CheckConfig] = None):
        if hasattr(data, "df") and hasattr(data, "summary"):    # LoadedDataset
            df = data.df
        elif isinstance(data, pd.DataFrame):
            df = data
        else:
            raise TypeError("Expected a LoadedDataset or a pandas DataFrame.")
        if isinstance(df.index, pd.RangeIndex) and df.index.start == 0:
            df = df.copy()
            df.index = pd.RangeIndex(1, len(df) + 1, name="row")
        self.df = df
        self.coverage = {}
        self.profiler_config = profiler_config or ProfilerConfig()
        self.config = check_config or CheckConfig()
        self.required_norm = {_norm(c) for c in self.config.required_columns}
        self._skip_norm = {_norm(c) for c in self.config.skip_columns}
        self._cache: Dict[str, ColumnAnalysis] = {}

    @property
    def columns(self) -> List[str]:
        """Columns to check (skipped columns removed)."""
        return [c for c in self.df.columns if _norm(c) not in self._skip_norm]

    def analysis(self, column: str) -> ColumnAnalysis:
        """Cell-by-cell description of a column (computed once, then cached)."""
        if column not in self._cache:
            self._cache[column] = analyze_column(column, self.df[column], self.profiler_config)
        return self._cache[column]

    def is_required(self, column: str) -> bool:
        return _norm(column) in self.required_norm


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
CHECKS: Dict[str, Callable[[CheckContext], List[Issue]]] = {}


def register_check(name: str):
    """Decorator: adds a check function to the CHECKS registry."""
    def decorator(func):
        CHECKS[name] = func
        return func
    return decorator


def run_all_checks(data, profiler_config: Optional[ProfilerConfig] = None,
                   check_config: Optional[CheckConfig] = None,
                   only: Optional[List[str]] = None) -> IssueLog:
    """Run every registered check (or only the named ones) and return the IssueLog."""
    ctx = CheckContext(data, profiler_config, check_config)
    log = IssueLog()
    log.coverage = ctx.coverage
    for name, func in list(CHECKS.items()):
        if only is not None and name not in only:
            continue
        try:
            found = func(ctx)
        except Exception as exc:                       # never let one check stop the run
            logger.exception("Check '%s' failed", name)
            log.add(Issue(
                row=None, column=None, category=CAT_SYSTEM, issue_type="check_failed",
                value=None, expected="Check completes without error", method=name,
                severity=INFO,
                explanation=f"The check '{name}' could not run ({type(exc).__name__}: {exc}). "
                            "Its findings are missing from this report."))
            continue
        log.extend(found)
        logger.info("Check '%s' found %d issue(s)", name, len(found))
    return log


# ---------------------------------------------------------------------------
# 4A. Missing and incomplete data
# ---------------------------------------------------------------------------
def missing_severity(missing_pct: float, required: bool, cfg: CheckConfig) -> str:
    """Severity from how much of the column is missing; required columns go up one level."""
    if missing_pct >= cfg.missing_high_pct:
        level = HIGH
    elif missing_pct >= cfg.missing_medium_pct:
        level = MEDIUM
    else:
        level = LOW
    if required:
        level = {LOW: MEDIUM, MEDIUM: HIGH, HIGH: CRITICAL}[level]
    return level


_MISSING_TEXT = {
    "null": "The value is null/NaN (no value stored).",
    "empty_string": "The cell is empty.",
    "whitespace_only": "The cell contains only spaces or tabs.",
    "placeholder": ("'{raw}' is treated as a placeholder meaning 'no data'. If it is a "
                    "legitimate value in this dataset, remove it from the placeholder list."),
}


@register_check("missing_values")
def check_missing_values(ctx: CheckContext) -> List[Issue]:
    """Flag null, empty, whitespace-only and placeholder cells, one issue per cell."""
    issues: List[Issue] = []
    n_rows = len(ctx.df)
    for col in ctx.columns:
        missing = ctx.analysis(col).reason.dropna()
        if missing.empty:
            continue
        reasons = ctx.profiler_config.missing_codes
        excluded = 0
        if reasons:
            skip = ctx.df[col].loc[missing.index].map(
                lambda v: reasons.get(_placeholder_key(v), "").casefold() == "not applicable")
            excluded = int(skip.sum())
            missing = missing[~skip]
            if missing.empty:
                continue
        pct = len(missing) / (n_rows - excluded) * 100
        required = ctx.is_required(col)
        severity = missing_severity(pct, required, ctx.config)
        expected = ("Required column: a value must be present" if required
                    else "A real (non-missing) value")
        raw_values = ctx.df[col].loc[missing.index].tolist()
        for (row, reason), raw in zip(missing.items(), raw_values):
            issues.append(Issue(
                row=int(row), column=col, category=CAT_MISSING,
                issue_type=MISSING_ISSUE_TYPES[reason], value=raw, expected=expected,
                method="Null / empty / whitespace / placeholder scan", severity=severity,
                explanation=(f"Recorded reason: {reasons[_placeholder_key(raw)]}."
                             if _placeholder_key(raw) in reasons else
                             _MISSING_TEXT[reason].format(raw=str(raw).strip()))
                            + f" ({pct:.1f}% of '{col}' is missing.)"))
    return issues


@register_check("required_columns")
def check_required_columns(ctx: CheckContext) -> List[Issue]:
    """Dataset-level issue for every required column that is absent from the file."""
    present = {_norm(c) for c in ctx.df.columns}
    issues: List[Issue] = []
    for required in ctx.config.required_columns:
        if _norm(required) in present:
            continue
        close = difflib.get_close_matches(required, [str(c) for c in ctx.df.columns],
                                          n=1, cutoff=0.6)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        issues.append(Issue(
            row=None, column=required, category=CAT_MISSING,
            issue_type="missing_required_column", value=None,
            expected=f"Column '{required}' present in the file",
            method="Required-column check", severity=CRITICAL,
            explanation=f"The required column '{required}' was not found in the dataset.{hint}"))
    return issues


@register_check("empty_columns")
def check_empty_columns(ctx: CheckContext) -> List[Issue]:
    """Dataset-level issue for columns in which EVERY value is missing."""
    issues: List[Issue] = []
    for col in ctx.columns:
        if ctx.analysis(col).reason.notna().all():
            if ctx.profiler_config.missing_codes and all(
                    ctx.profiler_config.missing_codes.get(_placeholder_key(v), "").casefold() == "not applicable"
                    for v in ctx.df[col]):
                continue
            issues.append(Issue(
                row=None, column=col, category=CAT_MISSING, issue_type="empty_column",
                value=None, expected="At least some non-missing values",
                method="Empty-column check", severity=HIGH,
                explanation=f"Column '{col}' has no usable values in any of its "
                            f"{len(ctx.df)} rows."))
    return issues


def missing_value_summary(ctx: CheckContext, max_rows_listed: int = 15) -> pd.DataFrame:
    """Per-column missing report: count, %, type/reason and affected row numbers."""
    records = []
    n_rows = len(ctx.df)
    for col in ctx.columns:
        reasons = ctx.analysis(col).reason.dropna()
        expected = n_rows
        if ctx.profiler_config.missing_codes:
            codes = ctx.profiler_config.missing_codes
            exempt = ctx.df[col].loc[reasons.index].map(
                lambda v: codes.get(_placeholder_key(v), "").casefold() == "not applicable").astype(bool)
            reasons = reasons[~exempt]
            expected -= int(exempt.sum())
        counts = reasons.value_counts().to_dict()
        rows = [int(r) for r in reasons.index]
        listed = ", ".join(map(str, rows[:max_rows_listed]))
        if len(rows) > max_rows_listed:
            listed += f" ... (+{len(rows) - max_rows_listed} more)"
        if not counts:
            kind = ""
        elif len(counts) == 1:
            kind = next(iter(counts))
        else:
            kind = "mixed: " + ", ".join(f"{k} ({v})" for k, v in counts.items())
        records.append({
            "column": col, "missing_count": len(rows),
            "missing_pct": round(len(rows) / expected * 100, 2) if expected else 0.0,
            "missing_type": kind,
            "null": counts.get("null", 0), "empty_string": counts.get("empty_string", 0),
            "whitespace_only": counts.get("whitespace_only", 0),
            "placeholder": counts.get("placeholder", 0),
            "affected_rows": listed,
        })
    return pd.DataFrame(records)

# ---------------------------------------------------------------------------
# 4B. Outliers and anomalies
# ---------------------------------------------------------------------------
def numeric_series(ctx: CheckContext, col: str) -> pd.Series:
    """The real numbers of a column (missing values and text are excluded).
    The index is the original 1-based row number."""
    a = ctx.analysis(col)
    return a.number[a.kind.isin([K_INT, K_FLOAT])]


def is_numeric_column(ctx: CheckContext, col: str) -> bool:
    """True if the profiler's majority rule says the column is Integer or Float."""
    a = ctx.analysis(col)
    counts = a.kind[a.reason.isna()].value_counts().to_dict()
    return infer_type(counts, ctx.profiler_config.type_threshold) in (T_INT, T_FLOAT)


def iqr_fences(values: np.ndarray, k: float = 1.5) -> Tuple[float, float, float, float]:
    """Return (q1, q3, lower_fence, upper_fence)."""
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    return float(q1), float(q3), float(q1 - k * iqr), float(q3 + k * iqr)


def _limits_for(ctx: CheckContext, col: str):
    """Configured (min, max) for a column, matching names ignoring case/spaces."""
    for name, limits in ctx.config.numeric_limits.items():
        if _norm(name) == _norm(col):
            lo, hi = limits
            return lo, hi
    return None


def _range_text(lo, hi) -> str:
    parts = []
    if lo is not None:
        parts.append(f">= {lo:g}")
    if hi is not None:
        parts.append(f"<= {hi:g}")
    return " and ".join(parts)


@register_check("domain_thresholds")
def check_domain_thresholds(ctx: CheckContext) -> List[Issue]:
    """Flag numbers outside the configured (min, max) for a column."""
    issues: List[Issue] = []
    for col in ctx.columns:
        limits = _limits_for(ctx, col)
        if limits is None:
            continue
        lo, hi = limits
        vals = numeric_series(ctx, col)
        if vals.empty:
            continue
        below = vals < lo if lo is not None else pd.Series(False, index=vals.index)
        above = vals > hi if hi is not None else pd.Series(False, index=vals.index)
        for row in vals.index[below | above]:
            raw = ctx.df.at[row, col]
            side = (f"below the minimum of {lo:g}" if below.loc[row]
                    else f"above the maximum of {hi:g}")
            issues.append(Issue(
                row=int(row), column=col, category=CAT_OUTLIER, issue_type="out_of_range",
                value=raw, expected=f"Value {_range_text(lo, hi)}",
                method="Configured domain threshold", severity=ctx.config.domain_severity,
                explanation=(f"{raw} is {side} configured for '{col}'. Check the source "
                             "record; if the value is genuine for this dataset, widen "
                             "the limit in the rules.")))
    return issues


@register_check("statistical_outliers")
def check_statistical_outliers(ctx: CheckContext) -> List[Issue]:
    """IQR + Z-score outlier detection. These are POTENTIAL anomalies, not errors."""
    cfg = ctx.config
    skip = {_norm(c) for c in cfg.outlier_skip_columns}
    already_flagged = {(i.row, i.column) for i in check_domain_thresholds(ctx)}
    issues: List[Issue] = []

    for col in ctx.columns:
        if _norm(col) in skip or not is_numeric_column(ctx, col):
            continue
        vals = numeric_series(ctx, col)
        if len(vals) < cfg.outlier_min_samples:
            continue
        arr = vals.to_numpy(dtype=float)

        # --- IQR (skipped when IQR = 0: every different value would be flagged) ---
        iqr_rows = {}
        q1, q3, low_f, high_f = iqr_fences(arr, cfg.iqr_multiplier)
        if q3 > q1:
            mask = (arr < low_f) | (arr > high_f)
            iqr_rows = set(vals.index[mask])
        else:
            iqr_rows = set()

        # --- Z-score (skipped for constant columns) ---
        z_by_row = {}
        if arr.std(ddof=0) > 0:
            z = stats.zscore(arr, ddof=0)
            z_by_row = {row: float(zz) for row, zz, flag
                        in zip(vals.index, z, np.abs(z) > cfg.zscore_threshold) if flag}

        for row in sorted(iqr_rows | set(z_by_row)):
            if (int(row), col) in already_flagged:
                continue                      # reported already as out_of_range
            methods, details = [], []
            if row in iqr_rows:
                methods.append("IQR")
                details.append(f"outside the IQR fences [{low_f:.4g}, {high_f:.4g}] "
                               f"(Q1={q1:.4g}, Q3={q3:.4g})")
            if row in z_by_row:
                methods.append("Z-score")
                details.append(f"Z-score {z_by_row[row]:.2f} (limit +/-{cfg.zscore_threshold:g})")
            both = len(methods) == 2
            raw = ctx.df.at[row, col]
            issues.append(Issue(
                row=int(row), column=col, category=CAT_OUTLIER,
                issue_type="statistical_outlier", value=raw,
                expected=(f"Within IQR fences [{low_f:.4g}, {high_f:.4g}] "
                          f"and |Z| <= {cfg.zscore_threshold:g}"),
                method=" + ".join(methods), severity=LOW if both else INFO,
                explanation=(f"{raw} is unusual for '{col}': " + "; ".join(details) + ". "
                             "This is a potential anomaly, NOT necessarily an error. "
                             "Verify it against the source record before changing anything.")))
    return issues


def outlier_summary(ctx: CheckContext) -> pd.DataFrame:
    """Per numeric column: fences, Z limits and how many cells each method flagged."""
    cfg = ctx.config
    records = []
    domain = pd.DataFrame([(i.row, i.column) for i in check_domain_thresholds(ctx)],
                          columns=["row", "column"])
    for col in ctx.columns:
        if not is_numeric_column(ctx, col):
            continue
        vals = numeric_series(ctx, col)
        arr = vals.to_numpy(dtype=float)
        rec = {"column": col, "n_numeric": len(arr), "q1": None, "q3": None,
               "lower_fence": None, "upper_fence": None, "n_iqr": 0, "n_zscore": 0,
               "n_domain": int((domain["column"] == col).sum()), "note": ""}
        if len(arr) < cfg.outlier_min_samples:
            rec["note"] = f"fewer than {cfg.outlier_min_samples} values: statistical tests skipped"
        else:
            q1, q3, lo, hi = iqr_fences(arr, cfg.iqr_multiplier)
            rec.update(q1=round(q1, 4), q3=round(q3, 4),
                       lower_fence=round(lo, 4), upper_fence=round(hi, 4))
            if q3 > q1:
                rec["n_iqr"] = int(((arr < lo) | (arr > hi)).sum())
            else:
                rec["note"] = "IQR is 0: IQR method skipped"
            if arr.std(ddof=0) > 0:
                rec["n_zscore"] = int((np.abs(stats.zscore(arr, ddof=0)) > cfg.zscore_threshold).sum())
            else:
                rec["note"] = "constant column: Z-score skipped"
        records.append(rec)
    return pd.DataFrame(records)

# ---------------------------------------------------------------------------
# 4C. Format, type and constraint validation
# ---------------------------------------------------------------------------
_TYPE_ALIASES = {
    "integer": T_INT, "int": T_INT,
    "float": T_FLOAT, "numeric": T_FLOAT, "number": T_FLOAT,
    "text": T_TEXT, "string": T_TEXT, "str": T_TEXT,
    "date": T_DATE, "datetime": T_DATE,
    "boolean": T_BOOL, "bool": T_BOOL,
}
_TYPE_LABEL = {T_INT: "whole numbers (Integer)", T_FLOAT: "numbers (Float)",
               T_TEXT: "text", T_DATE: "dates", T_BOOL: "Yes/No (Boolean) values"}
_KIND_LABEL = {"integer": "a whole number", "float": "a decimal number", "date": "a date",
               "invalid_date": "an invalid date", "boolean": "a Yes/No value", "text": "text"}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
# control characters, non-breaking space, zero-width characters, BOM, replacement char
_BAD_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00a0\u200b-\u200d\ufeff\ufffd]")


def _find_column(ctx: CheckContext, name: str) -> Optional[str]:
    """The real column matching a configured name (ignores case and spaces)."""
    for col in ctx.columns:
        if _norm(col) == _norm(name):
            return col
    return None


def present_cells(ctx: CheckContext, col: str):
    """Non-missing cells as (row, raw_value, cleaned_text, kind) tuples.
    Missing cells are left out: they belong to the missing-value check."""
    a = ctx.analysis(col)
    frame = pd.DataFrame({"raw": ctx.df[col], "canon": a.canon, "kind": a.kind})
    frame = frame[a.reason.isna()]
    return [(int(r), raw, canon, kind) for r, raw, canon, kind
            in zip(frame.index, frame["raw"], frame["canon"], frame["kind"])]


def effective_type(ctx: CheckContext, col: str) -> Tuple[str, bool]:
    """(type, was_configured). Configured type wins; otherwise the profiler's rule."""
    for name, wanted in ctx.config.expected_types.items():
        if _norm(name) == _norm(col):
            key = str(wanted).strip().lower()
            if key not in _TYPE_ALIASES:
                raise ValueError(f"Unknown expected type '{wanted}' for column '{col}'. "
                                 f"Use one of: {sorted(set(_TYPE_ALIASES))}")
            return _TYPE_ALIASES[key], True
    a = ctx.analysis(col)
    counts = a.kind[a.reason.isna()].value_counts().to_dict()
    return infer_type(counts, ctx.profiler_config.type_threshold), False


@register_check("type_consistency")
def check_type_consistency(ctx: CheckContext) -> List[Issue]:
    """Flag values whose type differs from what the column is expected to hold."""
    issues: List[Issue] = []
    for col in ctx.columns:
        eff, configured = effective_type(ctx, col)
        # Auto-inferred text columns are not checked (free text may contain anything).
        if eff == T_EMPTY or (eff == T_TEXT and not configured):
            continue
        expected_family = _EXPECTED_FAMILY[eff]
        cells = present_cells(ctx, col)
        if not cells:
            continue
        families = [_family(kind, eff) for _, _, _, kind in cells]
        share = sum(f == expected_family for f in families) / len(cells) * 100
        basis = "as configured" if configured else f"{int(share * 10) / 10:.1f}% of its values are"
        for (row, raw, canon, kind), fam in zip(cells, families):
            not_whole = eff == T_INT and configured and kind == K_FLOAT
            if fam == expected_family and not not_whole:
                continue
            hint = (" If it means 'no data', add it to the placeholder list so it "
                    "counts as missing." if kind == "text" else "")
            issues.append(Issue(
                row=row, column=col, category=CAT_FORMAT, issue_type="type_mismatch",
                value=raw, expected=f"{_TYPE_LABEL[eff].capitalize()}",
                method="Type consistency check", severity=ctx.config.type_mismatch_severity,
                explanation=(f"'{str(raw).strip()}' is {_KIND_LABEL.get(kind, kind)}, but column "
                             f"'{col}' is expected to contain {_TYPE_LABEL[eff]} ({basis}). "
                             f"Correct the value.{hint}")))
    return issues


@register_check("date_validation")
def check_dates(ctx: CheckContext) -> List[Issue]:
    """Impossible dates and inconsistent date formats in date columns."""
    cfg = ctx.config
    issues: List[Issue] = []
    for col in ctx.columns:
        eff, _ = effective_type(ctx, col)
        if eff != T_DATE:
            continue
        a = ctx.analysis(col)

        for row in a.kind.index[a.kind == K_BAD_DATE]:
            raw = ctx.df.at[row, col]
            issues.append(Issue(
                row=int(row), column=col, category=CAT_FORMAT, issue_type="invalid_date",
                value=raw, expected="A real calendar date",
                method="Date parsing", severity=cfg.invalid_date_severity,
                explanation=(f"'{str(raw).strip()}' looks like a date but is not a real calendar "
                             "date (for example month 13 or day 45). Check the source record.")))

        fmts = a.date_format.dropna()
        counts = fmts.value_counts()
        if len(counts) < 2:
            continue
        dominant, total = counts.index[0], int(counts.sum())
        for row, fmt in fmts[fmts != dominant].items():
            raw = ctx.df.at[row, col]
            issues.append(Issue(
                row=int(row), column=col, category=CAT_FORMAT,
                issue_type="inconsistent_date_format", value=raw,
                expected=f"Date format {dominant}", method="Date format comparison",
                severity=cfg.date_format_severity,
                explanation=(f"'{str(raw).strip()}' uses the format {fmt}, but most dates in '{col}' "
                             f"use {dominant} ({int(counts.iloc[0])} of {total}). Mixed formats "
                             "can swap day and month when the data is analysed.")))
    return issues


def _pattern_issues(ctx: CheckContext, patterns: Dict[str, str], issue_type: str,
                    what: str, severity: str) -> List[Issue]:
    issues: List[Issue] = []
    for name, pattern in patterns.items():
        col = _find_column(ctx, name)
        if col is None:
            continue                         # a missing column is reported by 4A
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid regular expression for column '{name}': {exc}") from exc
        for row, raw, canon, kind in present_cells(ctx, col):
            if rx.fullmatch(canon):
                continue
            issues.append(Issue(
                row=row, column=col, category=CAT_FORMAT, issue_type=issue_type,
                value=raw, expected=f"{what} matching the pattern {pattern}",
                method="Regular-expression match", severity=severity,
                explanation=f"'{canon}' does not match the expected pattern {pattern} for '{col}'."))
    return issues


@register_check("id_patterns")
def check_id_patterns(ctx: CheckContext) -> List[Issue]:
    return _pattern_issues(ctx, ctx.config.id_patterns, "invalid_id_format",
                           "An ID", ctx.config.pattern_severity)


@register_check("regex_patterns")
def check_regex_patterns(ctx: CheckContext) -> List[Issue]:
    return _pattern_issues(ctx, ctx.config.regex_patterns, "pattern_mismatch",
                           "A value", ctx.config.pattern_severity)


@register_check("email_format")
def check_email_format(ctx: CheckContext) -> List[Issue]:
    """Validate email addresses in configured or auto-detected email columns."""
    configured = {_norm(c) for c in ctx.config.email_columns}
    issues: List[Issue] = []
    for col in ctx.columns:
        n = _norm(col)
        if not (n in configured or (ctx.config.auto_detect_email and re.search(r"e[-_ ]?mail", n))):
            continue
        for row, raw, canon, kind in present_cells(ctx, col):
            if EMAIL_RE.fullmatch(canon):
                continue
            issues.append(Issue(
                row=row, column=col, category=CAT_FORMAT, issue_type="invalid_email",
                value=raw, expected="An address like name@domain.com",
                method="Email regex", severity=ctx.config.pattern_severity,
                explanation=(f"'{canon}' is not a valid email address (check for a missing or "
                             "doubled '@', a missing domain or stray characters).")))
    return issues


def _enum_key(text: str) -> str:
    """Comparison key: ignores case and treats 3 and 3.0 as the same value."""
    s = str(text).strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s.casefold()


@register_check("allowed_values")
def check_allowed_values(ctx: CheckContext) -> List[Issue]:
    """Flag values outside a configured list of valid categories (case-insensitive).
    If most of a column fails, the rule is probably wrong: log ONE dataset-level
    issue showing the values actually found instead of one issue per row."""
    issues: List[Issue] = []
    for name, allowed in ctx.config.allowed_values.items():
        col = _find_column(ctx, name)
        if col is None:
            continue
        if isinstance(allowed, (str, bytes)) or not hasattr(allowed, "__iter__"):
            raise ValueError(f"allowed_values for '{name}' must be a LIST like "
                             f"['A', 'B'], not {allowed!r}.")
        allowed_text = [str(v).strip() for v in allowed]
        lookup = {_enum_key(a): a for a in allowed_text}
        shown = ", ".join(allowed_text[:10]) + (" ..." if len(allowed_text) > 10 else "")

        cells = present_cells(ctx, col)
        bad = [c for c in cells if _enum_key(c[2]) not in lookup]
        if not bad:
            continue

        share = len(bad) / len(cells)
        if share > ctx.config.max_invalid_share:
            top = ", ".join(f"'{v}' ({n})" for v, n in Counter(c[2] for c in cells).most_common(5))
            issues.append(Issue(
                row=None, column=col, category=CAT_FORMAT,
                issue_type="allowed_values_rule_mismatch", value=None,
                expected=f"One of: {shown}", method="Allowed-values (enum) check",
                severity=HIGH,
                explanation=(f"{len(bad)} of {len(cells)} values ({share:.0%}) in '{col}' are not in "
                             f"the allowed list, so the RULE is probably wrong. Most common values "
                             f"actually found: {top}. Row-level issues were not logged for this "
                             "column. Correct the allowed list and run again.")))
            continue

        for row, raw, canon, kind in bad:
            close = difflib.get_close_matches(_enum_key(canon), list(lookup), n=1, cutoff=0.7)
            hint = f" Did you mean '{lookup[close[0]]}'?" if close else ""
            issues.append(Issue(
                row=row, column=col, category=CAT_FORMAT, issue_type="invalid_category",
                value=raw, expected=f"One of: {shown}",
                method="Allowed-values (enum) check", severity=ctx.config.category_severity,
                explanation=f"'{canon}' is not an allowed value for '{col}'.{hint}"))
    return issues


@register_check("formatting")
def check_formatting(ctx: CheckContext) -> List[Issue]:
    """Stray spaces, hidden characters and inconsistent capitalisation."""
    cfg = ctx.config
    issues: List[Issue] = []
    for col in ctx.columns:
        cells = present_cells(ctx, col)

        # 1) whitespace at the edges / unexpected characters (one issue per cell)
        for row, raw, canon, kind in cells:
            if not isinstance(raw, str):
                continue
            bad = _BAD_CHARS.search(raw)
            if bad:
                issues.append(Issue(
                    row=row, column=col, category=CAT_FORMAT, issue_type="unexpected_characters",
                    value=raw, expected="Plain visible characters only",
                    method="Character scan", severity=cfg.formatting_severity,
                    explanation=(f"The value contains an unexpected hidden character "
                                 f"(U+{ord(bad.group()):04X}). It can break matching and "
                                 "grouping. Re-type or clean the value.")))
            elif raw != raw.strip():
                issues.append(Issue(
                    row=row, column=col, category=CAT_FORMAT,
                    issue_type="leading_trailing_whitespace", value=raw,
                    expected="No spaces before or after the value",
                    method="Whitespace scan", severity=cfg.formatting_severity,
                    explanation="The value has spaces before or after it, so it will not match "
                                "an identical value without them."))

        # 2) same word spelled with different capitals (category-like columns only)
        eff, _ = effective_type(ctx, col)
        if eff not in (T_TEXT, T_BOOL):
            continue
        spelled = {row: raw.strip() for row, raw, _, _ in cells if isinstance(raw, str)}
        counts = Counter(spelled.values())
        pc = ctx.profiler_config
        if not counts or len(counts) > pc.max_categories \
                or len(counts) / len(spelled) > pc.max_category_ratio:
            continue
        groups = defaultdict(list)
        for s in counts:
            groups[s.casefold()].append(s)
        dominant = {k: max(v, key=lambda s: counts[s]) for k, v in groups.items() if len(v) > 1}
        for row, s in spelled.items():
            dom = dominant.get(s.casefold())
            if dom is not None and s != dom:
                issues.append(Issue(
                    row=row, column=col, category=CAT_FORMAT, issue_type="inconsistent_case",
                    value=s, expected=f"Consistent spelling, e.g. '{dom}'",
                    method="Case-variant comparison", severity=cfg.formatting_severity,
                    explanation=(f"'{s}' is the same word as '{dom}' but capitalised differently "
                                 f"in '{col}'. Standardise it so groups are not split.")))
    return issues

# ---------------------------------------------------------------------------
# 4D. Duplicates
# ---------------------------------------------------------------------------
_NEAR_DUP_CHUNK = 1000          # rows compared per block (keeps memory small)


def _rows_text(rows: List[int], limit: int = 8) -> str:
    shown = ", ".join(map(str, rows[:limit]))
    return shown + (f", ... (+{len(rows) - limit} more)" if len(rows) > limit else "")


def _row_signatures(ctx: CheckContext) -> Tuple[pd.Series, pd.Series]:
    """
    One text 'signature' per row: its cleaned values joined together.
    Two rows with the same signature are identical.
    Returns (signatures, is_blank_row); both use the 1-based row index.
    """
    cols = ctx.columns
    parts, missing_flags = [], []
    for c in cols:
        a = ctx.analysis(c)
        raw = ctx.df[c].map(lambda v: "" if v is None else str(v).strip())
        # real values -> cleaned text (so 25 and 25.0 match); missing -> raw text
        parts.append(a.canon.where(a.reason.isna(), raw).astype(str).tolist())
        missing_flags.append(a.reason.notna())
    sig = pd.Series(["\x1f".join(t) for t in zip(*parts)], index=ctx.df.index, dtype=object)
    blank = pd.concat(missing_flags, axis=1).all(axis=1)
    return sig, blank


@register_check("exact_duplicates")
def check_exact_duplicates(ctx: CheckContext) -> List[Issue]:
    """Flag rows that exactly repeat an earlier row (the first copy is not flagged)."""
    cfg = ctx.config
    if not ctx.columns:
        return []
    sig, blank = _row_signatures(ctx)
    sig = sig[~blank]
    ctx.coverage["nonempty"] = len(sig)
    repeated = sig.duplicated(keep="first")
    for identifier in ctx.config.unique_columns:
        field = _find_column(ctx, identifier)
        if field:
            a = ctx.analysis(field)
            keys = a.canon[a.reason.isna()]
            repeated.loc[keys.index[keys.duplicated()]] = True
    ctx.coverage["unique"] = (len(sig) - int(repeated.sum()), len(sig))
    if sig.empty:
        return []
    is_dup = sig.duplicated(keep="first")
    n_dup = int(is_dup.sum())
    if n_dup == 0:
        return []

    share = n_dup / len(sig)
    if share > cfg.max_duplicate_share:
        return [Issue(
            row=None, column=None, category=CAT_DUPLICATE,
            issue_type="exact_duplicates_widespread", value=None,
            expected="Each record appears once", method="Full-row comparison",
            severity=MEDIUM,
            explanation=(f"{n_dup} of {len(sig)} rows ({share:.0%}) are exact copies of an earlier "
                         "row. When this many rows repeat, the file usually has no unique "
                         "identifier (for example aggregated counts), so the repeats may be "
                         "legitimate. Row-level issues were not logged. Configure a unique "
                         "column, or raise 'max_duplicate_share', to review them."))]

    first_row: Dict[str, int] = {}
    for row, s in sig.items():
        first_row.setdefault(s, int(row))
    copies = sig.value_counts()

    issues: List[Issue] = []
    for row in sig.index[is_dup]:
        s = sig.loc[row]
        first = first_row[s]
        issues.append(Issue(
            row=int(row), column=None, category=CAT_DUPLICATE,
            issue_type="exact_duplicate_row", value=f"duplicate of row {first}",
            expected="Each record appears once", method="Full-row comparison",
            severity=cfg.exact_duplicate_severity,
            explanation=(f"Row {int(row)} is an exact copy of row {first} (this record appears "
                         f"{int(copies.loc[s])} times). Check whether it was entered twice; if so, "
                         "keep one copy.")))
    return issues


@register_check("duplicate_identifiers")
def check_duplicate_identifiers(ctx: CheckContext) -> List[Issue]:
    """Flag every row that shares an ID with a row that differs elsewhere."""
    cfg = ctx.config
    issues: List[Issue] = []
    signatures = None                          # computed only when needed
    for name in cfg.unique_columns:
        col = _find_column(ctx, name)
        if col is None:
            continue                           # a missing column is reported by 4A
        groups: Dict[str, List[int]] = defaultdict(list)
        for row, raw, canon, kind in present_cells(ctx, col):
            groups[canon].append(row)
        for value, rows in groups.items():
            if len(rows) < 2:
                continue
            if signatures is None:
                signatures = _row_signatures(ctx)[0]
            if signatures.loc[rows].nunique() == 1:
                continue                       # identical rows: reported by exact_duplicates
            for row in rows:
                issues.append(Issue(
                    row=row, column=col, category=CAT_DUPLICATE,
                    issue_type="duplicate_identifier", value=ctx.df.at[row, col],
                    expected=f"Unique values in '{col}'", method="Unique-identifier check",
                    severity=cfg.duplicate_id_severity,
                    explanation=(f"'{value}' appears {len(rows)} times in '{col}' "
                                 f"(rows {_rows_text(rows)}), but the rows differ in other columns. "
                                 "Check whether the ID was re-used, mistyped, or the record "
                                 "was entered twice.")))
    issues.sort(key=lambda i: (i.column, i.row))
    return issues


def _normalise_text(text: str) -> str:
    """Lower-case and collapse repeated spaces, for fair comparison."""
    return " ".join(str(text).split()).casefold()


@register_check("near_duplicates")
def check_near_duplicates(ctx: CheckContext) -> List[Issue]:
    """RapidFuzz similarity on configured columns. Potential duplicates for human review."""
    cfg = ctx.config
    issues: List[Issue] = []
    for name in cfg.near_duplicate_columns:
        col = _find_column(ctx, name)
        if col is None:
            continue

        # group rows by normalised text: {"priya rao": {"rows": [6], "forms": Counter}}
        groups: Dict[str, dict] = {}
        for row, raw, canon, kind in present_cells(ctx, col):
            key = _normalise_text(canon)
            if len(key) < cfg.near_duplicate_min_length:
                continue
            g = groups.setdefault(key, {"rows": [], "forms": Counter()})
            g["rows"].append(row)
            g["forms"][canon] += 1

        keys = list(groups)
        n = len(keys)
        if n < 2:
            continue
        if n > cfg.near_duplicate_max_values:
            issues.append(Issue(
                row=None, column=col, category=CAT_DUPLICATE,
                issue_type="near_duplicate_check_skipped", value=None,
                expected=f"At most {cfg.near_duplicate_max_values} distinct values",
                method="Near-duplicate guard", severity=INFO,
                explanation=(f"'{col}' has {n} distinct values, which is too many for the "
                             "pairwise similarity check, so it was skipped. Raise "
                             "'near_duplicate_max_values' to run it.")))
            continue

        counts = [len(groups[k]["rows"]) for k in keys]
        first = [groups[k]["rows"][0] for k in keys]

        def less_canonical(i: int, j: int) -> bool:
            """i is the 'suspect' side of the pair: rarer, or later if equally common."""
            return counts[i] < counts[j] or (counts[i] == counts[j] and first[i] > first[j])

        best: Dict[int, Tuple[int, int]] = {}          # suspect index -> (score, partner index)
        for start in range(0, n, _NEAR_DUP_CHUNK):
            block = process.cdist(keys[start:start + _NEAR_DUP_CHUNK], keys,
                                  scorer=fuzz.ratio, score_cutoff=cfg.near_duplicate_threshold,
                                  dtype=np.uint8, workers=-1)
            for qi, j in np.argwhere(block > 0):       # 0 means "below the cutoff"
                i, j = start + int(qi), int(j)
                if i == j or not less_canonical(i, j):
                    continue
                score = int(block[qi, j])
                if i not in best or score > best[i][0]:
                    best[i] = (score, j)

        col_issues: List[Issue] = []
        for i, (score, j) in best.items():
            partner = groups[keys[j]]["forms"].most_common(1)[0][0]
            p_rows = groups[keys[j]]["rows"]
            for row in groups[keys[i]]["rows"]:
                shown = ctx.df.at[row, col]
                col_issues.append(Issue(
                    row=row, column=col, category=CAT_DUPLICATE, issue_type="near_duplicate",
                    value=shown,
                    expected=(f"Not a near-copy of another value "
                              f"(similarity below {cfg.near_duplicate_threshold:g}%)"),
                    method=f"RapidFuzz similarity ({score}%)", severity=cfg.near_duplicate_severity,
                    explanation=(f"'{str(shown).strip()}' is {score}% similar to '{partner}' "
                                 f"(row {_rows_text(p_rows, 3)}) in '{col}'. This is a POTENTIAL "
                                 "duplicate or typo for human review, not necessarily an error.")))
        col_issues.sort(key=lambda x: x.row)
        issues.extend(col_issues)
    return issues

# 4E. Cross-column consistency
@register_check("cross_column_consistency")
def check_cross_column_consistency(ctx: CheckContext) -> List[Issue]:
    findings = []
    successes = evaluated = 0
    for rule in ctx.config.cross_rules:
        def notice(message):
            findings.append(Issue(row=None, column=rule.left, category=CAT_CONSISTENCY,
                                  issue_type="comparison_skipped", value=None, expected=rule.expression,
                                  method="Cross-column comparison", severity=INFO,
                                  explanation=f"{rule.expression} - {message}"))

        if any(_norm(c) in ctx._skip_norm for c in rule.columns):
            continue
        try:
            rule.validate(ctx.columns)
        except ValueError as error:
            notice(str(error))
            continue
        analyses = [ctx.analysis(c) for c in rule.columns]
        missing = incompatible = 0
        for pos, row in enumerate(ctx.df.index):
            if any(pd.notna(a.reason.iat[pos]) for a in analyses):
                missing += 1
                continue
            kinds = tuple(a.kind.iat[pos] for a in analyses)
            values = tuple(a.timestamp.iat[pos] if k == K_DATE else a.canon.iat[pos]
                           for a, k in zip(analyses, kinds))
            result = rule.compare(kinds, values)
            if result is None:
                incompatible += 1
                continue
            passed, expectation = result
            evaluated += 1
            successes += int(passed)
            if passed:
                continue
            observed = ", ".join(f"{c} = {display_value(ctx.df[c].iat[pos])}" for c in rule.columns)
            kind = ("arithmetic_mismatch" if rule.arithmetic else
                    "date_inconsistency" if kinds[0] == K_DATE else "comparison_violation")
            findings.append(Issue(row=int(row), column=rule.left, category=CAT_CONSISTENCY,
                                  issue_type=kind, value=observed, expected=rule.expression,
                                  method="Cross-column comparison", severity=MEDIUM,
                                  explanation=f"{expectation} This record has {observed}. Check the original entries."))
        if missing or incompatible:
            notice(f"Skipped {missing + incompatible} records. Missing values in {missing}, "
                   f"incompatible values or undefined calculations in {incompatible}.")
    ctx.coverage["comparisons"] = (successes, evaluated)
    return findings


# 4F. One observation per calendar period, optionally within each group.
PERIODS = {"Daily": "D", "Weekly": "W-SUN", "Monthly": "M", "Quarterly": "Q", "Yearly": "Y"}


@register_check("time_series")
def check_time_series(ctx: CheckContext) -> List[Issue]:
    cfg = ctx.config
    date = cfg.time_column
    if not date:
        return []
    group = cfg.time_group
    measures = list(dict.fromkeys(cfg.time_values))
    fields = [date] + ([group] if group else []) + measures
    issues = []

    def report(kind, message, col=date, row=None, value=None, severity=INFO):
        issues.append(Issue(row=row, column=col, category=CAT_TIME, issue_type=kind,
                            value=value, expected=f"One observation per {cfg.time_frequency.lower()} period",
                            method="Calendar coverage" if col == date else "Previous six periods",
                            severity=severity, explanation=message))

    if (cfg.time_frequency not in PERIODS or len(set(fields)) != len(fields)
            or any(c not in ctx.columns for c in fields)):
        report("time_series_skipped", "Choose separate date, group and measurement fields and a valid interval.")
        return issues

    frame = pd.DataFrame(index=ctx.df.index)
    dates = ctx.analysis(date)
    stamps = dates.timestamp
    # A calendar month or year can be recorded without a specific day.
    if cfg.time_frequency in ("Monthly", "Yearly"):
        pattern, fmt = ((r"[0-9]{4}-[0-9]{2}", "%Y-%m") if cfg.time_frequency == "Monthly"
                        else (r"[0-9]{4}", "%Y"))
        raw = dates.canon.astype("string")
        partial = raw.str.fullmatch(pattern, na=False) & dates.reason.isna()
        if partial.any():
            stamps = stamps.copy()
            stamps.loc[partial] = pd.to_datetime(raw[partial], format=fmt, errors="coerce")
    frame["period"] = stamps.dt.to_period(PERIODS[cfg.time_frequency])
    frame["group"] = ctx.analysis(group).canon.where(ctx.analysis(group).reason.isna()) if group else "All records"
    valid = frame.period.notna() & frame.group.notna()
    if not valid.all():
        rows = ", ".join(str(r) for r in frame.index[~valid][:5])
        reason = "date or group" if group else "date"
        report("time_series_skipped", f"Skipped {int((~valid).sum())} records without a usable {reason}. "
               f"Data rows include {rows}.")
    frame = frame.loc[valid].copy()
    if frame.empty:
        return issues

    for i, col in enumerate(measures):
        lo, hi = _limits_for(ctx, col) or (None, None)
        values = ctx.analysis(col).number
        frame[i] = values.where(np.isfinite(values) & values.between(
            -np.inf if lo is None else lo, np.inf if hi is None else hi))

    freq = PERIODS[cfg.time_frequency]
    start = pd.Period(cfg.start_period, freq=freq) if cfg.start_period else None
    end = pd.Period(cfg.end_period, freq=freq) if cfg.end_period else None
    insufficient = Counter()
    covered = expected = 0
    for name, part in frame.groupby("group", sort=False):
        label = f"{group} = {name}" if group else "The series"
        lo = start if start is not None else part.period.min()
        hi = end if end is not None else part.period.max()
        if hi < lo:
            report("time_series_skipped", f"{label} has no overlap with the chosen dates.")
            continue
        part = part[part.period.between(lo, hi)].sort_values("period", kind="stable")
        repeated = part.period.duplicated(keep=False)
        for row, period in part.period[repeated].items():
            report("duplicate_period", f"{label} has multiple records for {period}. "
                   "Check whether another grouping field is needed.", row=int(row),
                   value=str(period), severity=MEDIUM)
        periods = part.period.unique()
        covered += len(periods)
        expected += hi.ordinal - lo.ordinal + 1
        edges = [lo - 1, *periods, hi + 1]
        for before, after in zip(edges, edges[1:]):
            gap = after.ordinal - before.ordinal - 1
            if gap:
                span = str(before + 1) if gap == 1 else f"{before + 1} through {after - 1}"
                report("missing_period_dataset_level",
                       f"{label} has no record for {span}. Check whether reporting was expected.",
                       value=span, severity=MEDIUM)

        single = part.loc[~repeated]
        for i, col in enumerate(measures):
            if cfg.seasonal:
                from dq_tool.seasonal import seasonal_flags
                flags = seasonal_flags(single, i, cfg.time_frequency, hi.ordinal - lo.ordinal + 1)
                if flags is not None:
                    for row, period, value, typical in flags:
                        direction = "spike" if value > typical else "drop"
                        report(f"time_series_{direction}", f"{label} shows a {direction} in {col} for {period}. "
                               f"Observed {value:g}, seasonal estimate {typical:.2f}. Verify against the source.",
                               col, int(row), value, LOW)
                        issues[-1].method = "Robust seasonal decomposition"
                    continue
                report("seasonal_skipped", f"{label} needs a supported interval and three complete cycles for {col}. "
                       "Used recent values for comparison instead.", col)
            history = []
            evaluated = False
            for row, period, value in single[["period", i]].itertuples(index=True, name=None):
                if pd.isna(value):
                    continue
                history = [(t, v) for t, v in history if period.ordinal - t <= 6]
                if len(history) >= 4:
                    evaluated = True
                    previous = np.array([v for _, v in history])
                    typical = float(np.median(previous))
                    mad = float(np.median(np.abs(previous - typical)))
                    # Require both a large relative change and a large deviation from recent variation.
                    threshold = max(0.60 * abs(typical), 6 * 1.4826 * mad, 1e-10)
                    if abs(value - typical) > threshold:
                        direction = "spike" if value > typical else "drop"
                        report(f"time_series_{direction}",
                               f"{label} shows a {direction} in {col} for {period}. "
                               f"The value is {value:g}, compared with a recent median of {typical:g}. "
                               "Check the source and whether a real event explains the change.",
                               col, int(row), value, LOW)
                history.append((period.ordinal, value))
            if not evaluated:
                insufficient[col] += 1
    ctx.coverage["periods"] = (covered, expected)
    for col, count in insufficient.items():
        report("time_series_skipped", f"Could not check changes in {col} for {count} series. "
               "Each value needs at least four usable observations in the previous six periods.", col)
    return issues
