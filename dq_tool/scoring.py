"""Study assessment. Every percentage has a count and an explicit denominator."""
from dataclasses import dataclass
import pandas as pd

FORMATS = {"inconsistent_date_format", "invalid_email", "invalid_id_format",
           "pattern_mismatch", "unexpected_characters", "leading_trailing_whitespace",
           "inconsistent_case"}
INVALID = {"type_mismatch", "invalid_date", "invalid_category", "out_of_range"}


@dataclass
class Assessment:
    dimensions: pd.DataFrame
    overall: float | None
    status: str
    advice: str

    def narrative(self):
        assessed = self.dimensions.dropna(subset=["Percent"])
        details = ", ".join(f"{r.Dimension} {r.Percent:g}%" for r in assessed.itertuples())
        score = "Score unavailable" if self.overall is None else f"Quality index {self.overall:.1f}%"
        return (f"{score}. {self.status}. {self.advice} {details}. "
                "The index averages applicable percentages equally. Unusual values alone do not lower it.")


def dimension_metrics(profile, issues, coverage):
    rows = []
    kinds = issues.issue_type
    def add(name, good, total, unit):
        rows.append((name, good, total, unit, round(100 * good / total, 2) if total else None))

    o = profile.overview
    add("Completeness", o["total_cells"] - o["missing_cells"], o["total_cells"], "expected cells")
    for name, types in [("Validity", INVALID), ("Conformity", FORMATS)]:
        if name == "Validity" and kinds.eq("allowed_values_rule_mismatch").any():
            add(name, 0, 0, "withheld until the allowed-values rule is reviewed")
            continue
        affected = issues.loc[kinds.isin(types), "row"].nunique()
        n = coverage.get("nonempty", 0)
        add(name, n - affected, n, "nonempty rows without a flagged " + name.lower() + " issue")
    for name, key, unit in [
        ("Uniqueness", "unique", "nonempty rows passing duplicate checks"),
        ("Consistency", "comparisons", "completed field comparisons"),
        ("Calendar coverage", "periods", "expected periods with a report")]:
        good, total = coverage.get(key, (0, 0))
        add(name, good, total, unit)
    return pd.DataFrame(rows, columns=["Dimension", "Passed", "Checked", "Unit", "Percent"])



def assess(profile, issues, coverage):
    """Retain the standalone API for existing Python callers."""
    table = dimension_metrics(profile, issues, coverage)
    kinds = issues.issue_type
    assessed = table.dropna(subset=["Percent"])
    overall = round(float(assessed.Percent.mean()), 1) if len(assessed) else None
    critical = int(issues.severity.eq("Critical").sum())
    if kinds.eq("check_failed").any():
        overall = None
        status, advice = "Incomplete assessment", "Resolve failed checks before interpreting the index."
    elif critical:
        status, advice = "Critical findings", f"Review the {critical} critical findings first, even if the index is high."
    elif overall is None:
        status, advice = "No eligible observations", "Check the study codes and expected fields."
    elif kinds.str.contains("skipped|rule_mismatch", na=False).any():
        status, advice = "Partial coverage", "Review skipped checks and their settings before using the results."
    elif not issues.empty:
        status = "Review recommended"
        order = issues[~issues.issue_type.str.contains("skipped", na=False)]
        first = order.iloc[0]
        field = str(first.column) if pd.notna(first.column) else "the flagged records"
        advice = f"Start with {field}. Check the original records before drawing conclusions."
    else:
        status, advice = "No issues found by the active checks", "Confirm the rules match your study design."
    return Assessment(table, overall, status, advice)

