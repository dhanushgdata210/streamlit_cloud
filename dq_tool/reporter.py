"""Concise, editable research summaries. No raw cell values are exported."""
from io import BytesIO
import re

from docx import Document
from docx.shared import Inches, Pt, RGBColor

from dq_tool.checks import CAT_TIME, CAT_CONSISTENCY, CAT_MISSING, CAT_FORMAT, CAT_DUPLICATE, CAT_OUTLIER, SEVERITY_RANK


def label(value):
    text = re.sub(r"[\x00-\x1f]", " ", str(value)).strip()
    return text if len(text) <= 48 else text[:47] + "…"


def percent(n, total):
    if not n:
        return "0%"
    if n == total:
        return "100%"
    value = 100 * n / total
    return "<0.1%" if value < .1 else ">99.9%" if value > 99.9 else f"{value:.1f}%"


def summary(profile, issues):
    o = profile.overview
    rows = o["rows"]
    notes = issues.issue_type.str.contains("failed|skipped|rule_mismatch", na=False)
    data = issues[~notes]
    affected = data.row.nunique()
    intro = (f"The review covered {rows:,} records and {o['columns']:,} fields. "
             f"{o['missing_cells']:,} of {o['total_cells']:,} entries were missing "
             f"({percent(o['missing_cells'], o['total_cells'])}). ")
    if o["total_cells"] == 0:
        intro = f"The review covered {rows:,} records. All cells were excluded as not applicable. "
    if data.empty:
        intro += ("No findings were reported by the completed checks. "
                  "Confirm that the rules cover your study requirements.")
    else:
        intro += (f"The checks raised {len(data):,} findings. "
                  f"{affected:,} records ({percent(affected, rows)}) were flagged individually. "
                  "One record can have several findings. Some findings apply to the whole file.")
    sections = []
    skipped = issues[issues.issue_type == "comparison_skipped"]
    if not skipped.empty:
        sections.append(("Incomplete comparisons", " ".join(skipped.explanation.head(2)) +
                         " See the findings for all skipped comparisons."))
    time_notes = issues[issues.issue_type == "time_series_skipped"]
    if not time_notes.empty:
        sections.append(("Incomplete time checks", " ".join(time_notes.explanation.head(2))))
    if (notes & ~issues.issue_type.isin(["comparison_skipped", "time_series_skipped"])).any():
        sections.append(("Review the settings first",
                         "Some checks failed, were skipped or used a rule that may not fit this file. "
                         "Review the dashboard warnings and settings before relying on these results."))
    for cat, group in data.sort_values("severity", key=lambda s: s.map(SEVERITY_RANK)).groupby("category", sort=False):
        kinds = set(group.issue_type)
        fields = group.column.value_counts().head(2)
        examples = ", ".join(label(c) for c in fields.index)
        locations = ", ".join(str(r) for r in group.file_row.dropna().unique()[:2])
        detail = f"{group.row.nunique():,} records flagged individually. "
        if examples:
            detail += f"Start with {examples}. "
        if locations:
            detail += f"Example file rows include {locations}. "
        if cat == CAT_MISSING:
            title = "Missing information"
            top = profile.columns.query("missing_count > 0").nlargest(3, "missing_count")
            detail = ""
            if "missing_required_column" in kinds:
                missing = group[group.issue_type == "missing_required_column"].column.head(3)
                detail += "Required fields absent from the file include " + ", ".join(map(label, missing)) + ". "
            if len(top):
                detail += "Most affected fields include " + ", ".join(
                    f"{label(r.column)} ({r.missing_count:,} missing, {percent(r.missing_count, rows)})"
                    for r in top.itertuples()) + ". "
            detail += ("Missing answers can distort comparisons if one group is less represented. "
                       "Check the source records and distinguish unanswered questions from those that did not apply.")
        elif cat == CAT_TIME:
            title = "Reporting gaps and changes over time"
            counts = group.issue_type.value_counts()
            detail = (f"Missing stretches: {counts.get('missing_period_dataset_level', 0)}. "
                      f"Records in repeated periods: {counts.get('duplicate_period', 0)}. "
                      f"Sudden increases: {counts.get('time_series_spike', 0)}. "
                      f"Sudden decreases: {counts.get('time_series_drop', 0)}. "
                      "Check the reporting calendar and source records before correcting values.")
        elif cat == CAT_CONSISTENCY:
            title = "Fields that disagree"
            rules = group.expected.value_counts().head(3)
            detail += "Rules to review include " + ", ".join(
                f"{rule} ({count} records)" for rule, count in rules.items())
            detail += ". Compare the entries in each record with the source before deciding which field to correct."
        elif cat == CAT_FORMAT:
            title = "Inconsistent or invalid entries"
            names = {"invalid_date": "invalid dates", "inconsistent_date_format": "mixed date formats",
                     "invalid_category": "unrecognized categories", "inconsistent_case": "different capitalization",
                     "type_mismatch": "unexpected data types", "leading_trailing_whitespace": "extra spaces"}
            detail += "Common problems include " + ", ".join(
                names.get(k, k.replace("_", " ")) for k in group.issue_type.value_counts().head(3).index)
            detail += ". Confirm the intended meaning before standardizing entries so equivalent answers are counted together."
        elif cat == CAT_DUPLICATE:
            title = "Possible repeated records"
            detail += ("Repeated entries can inflate totals. Compare identifiers and dates to distinguish repeat visits "
                       "from accidental copies before removing anything.")
        elif cat == CAT_OUTLIER:
            title = "Unusual numbers"
            detail += ("Extreme values can shift averages. Check units and decimal places against the original records. "
                       "Keep unusual values when they are confirmed.")
        else:
            title = "Other findings"
            detail += "Check these records against the source."
        sections.append((title, detail))
    return intro, sections


def word_report(name, intro, sections):
    doc = Document()
    page = doc.sections[0]
    page.left_margin = page.right_margin = Inches(.85)
    page.top_margin = page.bottom_margin = Inches(.85)
    teal = RGBColor.from_string("087E80")
    navy = RGBColor.from_string("17354A")
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = navy
    normal.paragraph_format.space_after = Pt(6)
    page.header.paragraphs[0].add_run("RESEARCH   /   DATA QUALITY").font.color.rgb = teal
    page.footer.paragraphs[0].add_run("Review based on the selected checks. No records were changed.").font.size = Pt(9)
    doc.add_heading("Data quality summary", 0)
    doc.add_paragraph(label(name)).runs[0].bold = True
    doc.add_paragraph(intro)
    for i, (title, detail) in enumerate(sections, 1):
        heading = doc.add_heading(f"{i}. {title}", 2)
        heading.runs[0].font.color.rgb = teal
        doc.add_paragraph(detail).paragraph_format.keep_together = True
    output = BytesIO()
    doc.save(output)
    return output.getvalue()

