"""
app.py
------
Streamlit dashboard for the Data Quality & Profiling Tool.

Start it by double-clicking Start Dashboard.cmd, or run:
    python -m streamlit run app.py
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import plotly.express as px
import streamlit as st

from dq_tool.study_ui import study_controls, show_tracking, optional_exports
from dq_tool.scoring import dimension_metrics
from dq_tool.research import code_map, linked_pairs
from dq_tool.dashboard import ACCENT, theme, heading, upload_screen, show_chart, show_overview
from dq_tool.anomaly import AUTO, FOREST, DEEP, screen
from dq_tool.app_helpers import (
    export_csv, export_excel, parse_allowed, parse_patterns, parse_ranges,
    sample_defaults, workbook_tables,
)
from dq_tool.checks import (
    CAT_TIME, PERIODS, SEVERITIES, SEVERITY_RANK, CheckConfig, CheckContext,
    missing_value_summary, outlier_summary, run_all_checks,
)
from dq_tool.rules import CALCULATE, COMPARE, CrossRule
from dq_tool.loader import DataLoadError, list_excel_sheets, load_file
from dq_tool.reporter import summary, word_report
from dq_tool.pdf_report import pdf_report
from dq_tool.profiler import ProfilerConfig, analyze_column, profile_dataset

SAMPLE_DIR = Path(__file__).resolve().parent / "data" / "sample"
SAMPLES = {
    "Patients · with planted errors": "patients_corrupted.csv",
    "Patients · clean": "patients_clean.csv",
    "Monthly cases · with planted errors": "monthly_cases_corrupted.csv",
    "Monthly cases · clean": "monthly_cases_clean.csv",
}
UPLOAD = "Upload my own file"
MIME_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


# ---------------------------------------------------------------------------
# Loading (cached, so a click in the dashboard does not re-read the file)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def read_sample(file_name: str):
    return load_file(SAMPLE_DIR / file_name)


def sheet_names(data: bytes, file_name: str):
    with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / ("upload" + Path(file_name).suffix.lower())
        path.write_bytes(data)
        return list_excel_sheets(path)


def read_upload(data: bytes, file_name: str, sheet, header):
    with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / ("upload" + Path(file_name).suffix.lower())
        path.write_bytes(data)                       # the uploaded bytes are only copied, never edited
        ds = load_file(path, sheet_name=sheet, has_header=header)
    ds.file_name = file_name
    ds.file_path = file_name
    return ds


def _change_source(choice=None):
    if choice is not None:
        st.session_state.source_choice = choice
    st.session_state.pop("current_upload", None)
    st.session_state.pop("analysis", None)
    st.session_state.pop("explore_col", None)
    _reset_filters()


def _accept_upload():
    st.session_state.current_upload = st.session_state.get("new_dataset")


def _reset_filters():
    for key in ("filter_category", "filter_severity", "filter_column", "filter_issue_type",
                "finding_query", "read_finding"):
        st.session_state.pop(key, None)


def choose_source(*, hosted=False):
    """Keep the sample workflow and give file uploads a dedicated screen."""
    st.sidebar.button("Upload dataset", type="primary", icon=":material/upload_file:",
                      on_click=_change_source, args=(UPLOAD,), width="stretch")
    choice = st.sidebar.selectbox("Choose a sample or upload your own", [*SAMPLES, UPLOAD],
                                  key="source_choice", label_visibility="collapsed", on_change=_change_source)
    try:
        if choice != UPLOAD:
            name = SAMPLES[choice]
            return read_sample(name), name, sample_defaults(name)

        upload = st.session_state.get("current_upload")
        if upload is None:
            upload_screen()
            with st.container(key="intake", border=True):
                st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"],
                                 key="new_dataset", label_visibility="collapsed", on_change=_accept_upload)
                if not hosted:
                    st.caption("Your file is analysed locally. The original stays unchanged.")
                st.divider()
                st.subheader("Try a synthetic sample")
                a, b = st.columns(2)
                for slot, index, title in [(a, 0, "Patient records"), (b, 2, "Monthly cases")]:
                    slot.button(title, width="stretch", icon=":material/table_view:",
                                on_click=_change_source, args=(list(SAMPLES)[index],))
            st.stop()
        data = upload.getvalue()
        sheet = None
        if Path(upload.name).suffix.lower() in (".xlsx", ".xls"):
            sheet = st.sidebar.selectbox("Worksheet", sheet_names(data, upload.name), on_change=_reset_filters)
        header = st.sidebar.selectbox("First row contains column names",
                                      ["Detect automatically", "Yes", "No"], on_change=_reset_filters)
        ds = read_upload(data, upload.name, sheet,
                         {"Detect automatically": None, "Yes": True, "No": False}[header])
        token = f"{upload.name}|{sheet}|{header}|{sha256(data).hexdigest()[:12]}"
        return ds, token, sample_defaults("")
    except (DataLoadError, OSError) as error:
        st.error(f"Unable to read this file. {error}")
        st.button("Choose another file", on_click=_change_source, args=(UPLOAD,))
        st.stop()


# ---------------------------------------------------------------------------
# Settings (rules) form
# ---------------------------------------------------------------------------
def sidebar_settings(ds, token, defaults):
    """Rule form in the sidebar. Returns (ProfilerConfig, CheckConfig)."""
    columns = list(ds.df.columns)
    pc, cfg = ProfilerConfig(), CheckConfig()

    def keep(names):                     # defaults must exist in this file
        return [c for c in names if c in columns]

    study_controls(ds, token)
    with st.sidebar.expander("Anomaly detection", icon=":material/scatter_plot:"):
        with st.form(f"model|{token}"):
            mode = st.selectbox(
                "Detection mode", ["Off", AUTO, FOREST, DEEP], key=f"mode|{token}",
                help="Checks for unusual combinations of numeric values. Apply other settings first. "
                     "Automatic chooses a method based on the number of usable rows. "
                     "Review flagged records against the source.")
            selected = st.multiselect("Fields to compare together", columns, key=f"features|{token}",
                                      help="Leave empty to use all eligible numeric fields. Exclude codes and IDs.")
            st.form_submit_button("Run detection", type="primary")

    with st.sidebar.expander("Time series", icon=":material/calendar_month:"):
        st.caption("Check for missing periods, repeated periods and unusual changes over time.")
        monthly = token in ("monthly_cases_clean.csv", "monthly_cases_corrupted.csv")
        with st.form(f"series|{token}"):
            enabled = st.checkbox("Enable time checks", key=f"ts_on|{token}")
            date = st.selectbox("Date field", columns, index=columns.index("month") if monthly else None,
                                key=f"ts_date|{token}")
            interval = st.selectbox("Expected interval", list(PERIODS), index=2, key=f"ts_freq|{token}")
            group = st.selectbox("Group by (optional)", [None, *columns],
                                 index=columns.index("region") + 1 if monthly else 0,
                                 format_func=lambda c: "No category (one continuous timeline)" if c is None else c,
                                 key=f"ts_group_v2|{token}")
            st.caption("Choose No category to check across years. "
                       "Only select a field if each category reports separately, such as a region or station.")
            values = st.multiselect("Numbers to check for sudden changes", columns,
                                    ["cases"] if monthly else [], key=f"ts_values|{token}")
            start = st.text_input("Expected start (optional)", key=f"start|{token}", help="Use YYYY-MM-DD.")
            end = st.text_input("Expected end (optional)", key=f"end|{token}", help="Use YYYY-MM-DD.")
            seasonal = st.checkbox("Account for recurring seasonal patterns", key=f"season|{token}",
                                   help="Requires three complete cycles. Daily uses a week, weekly uses 52 weeks, monthly and quarterly use a year.")
            st.form_submit_button("Run time checks", type="primary")
        st.caption("Choose Daily for missing dates or Monthly for missing months. "
                   "Leave numbers empty to check dates alone.")
        if enabled:
            fields = [date, *values] + ([group] if group else [])
            if not date or len(fields) != len(set(fields)):
                st.error("Choose a date and use different fields for grouping and measurements.")
                st.stop()
            cfg.time_column, cfg.time_frequency = date, interval
            cfg.time_group, cfg.time_values = group, values
            try:
                cfg.start_period, cfg.end_period = start.strip() or None, end.strip() or None
                from datetime import date as calendar_date
                for boundary in (cfg.start_period, cfg.end_period):
                    if boundary:
                        calendar_date.fromisoformat(boundary)
                if cfg.start_period and cfg.end_period and cfg.start_period > cfg.end_period:
                    raise ValueError
            except ValueError:
                st.error("Use YYYY-MM-DD dates with the start before or equal to the end.")
                st.stop()
            cfg.seasonal = seasonal

    with st.sidebar.expander("Analysis settings", icon=":material/tune:"):
        st.markdown("**Cross-column consistency**")
        st.caption("Choose a number, then press Enter. Select both fields and apply the rule. "
                   "For a total, use Total == A + B. Leave calculation at None for a simple comparison.")
        rule_count = st.number_input("Number of comparisons", min_value=0, value=0,
                                     step=1, key=f"count|{token}")
        with st.form(f"settings|{token}"):
            for i in range(rule_count):
                st.markdown(f"**Comparison {i + 1}**")

                def pick(label, options, index=None):
                    return st.selectbox(label, options, index=index, key=f"cross|{token}|{i}|{label}")

                left = pick("Field to check", columns)
                op = pick("Must be", list(COMPARE), 4)
                right = pick("Compared with", columns)
                calc = pick("Calculation (optional)", ["None", *CALCULATE], 0)
                second = pick("Additional field for calculation", columns)
                if left is None or right is None or (calc != "None" and second is None):
                    st.caption(f"Comparison {i + 1} is inactive until all required fields are selected and applied.")
                    continue
                rule = (CrossRule(left, op, right) if calc == "None"
                        else CrossRule(left, op, right, calc, second))
                if rule not in cfg.cross_rules:
                    cfg.cross_rules.append(rule)
            if rule_count:
                st.form_submit_button("Apply comparisons", type="primary")
                st.divider()
                st.markdown("**Other analysis settings**")
            required = st.multiselect("Required columns", columns, keep(defaults["required"]),
                                      key=f"req|{token}")
            extra_required = st.text_input("Other required column names (comma separated)",
                                           key=f"xreq|{token}",
                                           help="Reported as a missing column if absent from the file.")
            unique = st.multiselect("Unique identifier columns", columns, keep(defaults["unique"]),
                                    key=f"uniq|{token}")
            near = st.multiselect("Check similar spellings in", columns, keep(defaults["near"]),
                                  key=f"near|{token}")
            threshold = st.slider("Similarity needed (%)", 50, 100, 90, key=f"thr|{token}")
            dayfirst = st.checkbox("Read ambiguous dates day first (03/04 = 3 April)", True,
                                   key=f"day|{token}")
            extra_codes = st.text_input("Extra missing-value codes (comma separated)",
                                        key=f"codes|{token}")
            iqr = st.number_input("IQR multiplier", 0.5, 10.0, 1.5, key=f"iqr|{token}")
            zscore = st.number_input("Z-score threshold", 1.0, 10.0, 3.0, key=f"z|{token}")
            ranges = st.text_area("Allowed ranges: column, minimum, maximum", defaults["ranges"],
                                  key=f"rng|{token}",
                                  help="One rule per line. Leave a bound blank for no limit.")
            allowed = st.text_area("Allowed values: column, value, value ...", defaults["allowed"],
                                   key=f"alw|{token}", help="Enter one field and its allowed values per line.")
            patterns = st.text_area("ID pattern: column, regular expression", defaults["patterns"],
                                    key=f"pat|{token}", help="Enter one field and its pattern per line.")
            reasons = st.text_area("Study missing codes (code, reason)", key=f"why|{token}",
                                   help="Use one code per line. Only Not applicable is excluded from completeness. Codes apply to every field.")
            st.caption("Optional record matching. Choose both fields to compare similar text within an exact match.")
            cfg.match_on = st.selectbox("Exact match field", columns, index=None, key=f"pair1|{token}")
            cfg.match_text = st.selectbox("Similar text field", columns, index=None, key=f"pair2|{token}")
            st.form_submit_button("Apply and re-run", type="primary")
        for rule in cfg.cross_rules:
            st.code(rule.expression, language=None)

        try:
            pc.missing_codes = code_map(reasons)
            pc.placeholders.update(pc.missing_codes)
            if (cfg.match_on or cfg.match_text) and (not cfg.match_on or not cfg.match_text or cfg.match_on == cfg.match_text):
                raise ValueError("Choose two different fields for record matching, or leave both empty.")
            cfg.numeric_limits = parse_ranges(ranges, columns)
            cfg.allowed_values = parse_allowed(allowed, columns)
            cfg.id_patterns = parse_patterns(patterns, columns)
        except ValueError as error:
            st.error(str(error))
            st.stop()

    cfg.required_columns = required + [c.strip() for c in extra_required.split(",") if c.strip()]
    cfg.unique_columns = unique
    cfg.near_duplicate_columns = near
    cfg.near_duplicate_threshold = float(threshold)
    cfg.iqr_multiplier = float(iqr)
    cfg.zscore_threshold = float(zscore)
    pc.dayfirst = dayfirst
    pc.placeholders.update(c.strip().lower() for c in extra_codes.split(",") if c.strip())
    return pc, cfg, mode, tuple(selected)


# ---------------------------------------------------------------------------
# Analysis (runs again only when the file or the rules change)
# ---------------------------------------------------------------------------
def run_analysis(ds, pc, cfg, token, mode="Off", selected=()):
    signature = (token, pc, cfg, mode, selected)
    cached = st.session_state.get("analysis")
    if cached is not None and "dimensions" in cached and cached["signature"] == signature:
        return cached

    with st.spinner("Profiling columns and running checks..."):
        profile = profile_dataset(ds, pc)
        log = run_all_checks(ds, pc, cfg)
        context = CheckContext(ds, pc, cfg)
        base_count = len(log)
        log.extend(linked_pairs(context, cfg.match_on, cfg.match_text, cfg.near_duplicate_threshold))
        detection = None
        if mode != "Off":
            detection = screen(context, log, mode, selected)
            profile.file_info["Anomaly detection"] = detection.description()
            profile.file_info["Requested mode"] = mode
            profile.file_info["Model fields"] = ", ".join(detection.fields)
            if not detection.scores.empty:
                profile.file_info["Review threshold"] = detection.cutoff
        issues = log.to_dataframe()
        # File row = the row number you see in Excel / a text editor (the header is row 1).
        file_row = issues["row"].map(lambda r: ds.to_file_row(int(r)) if pd.notna(r) else pd.NA)
        issues.insert(3, "file_row", file_row.astype("Int64"))
        issues = issues.sort_values("severity", key=lambda s: s.map(SEVERITY_RANK),
                                    kind="stable").reset_index(drop=True)
        missing = missing_value_summary(context)
        tables = workbook_tables(profile, issues, missing)
        cached = {
            "dimensions": dimension_metrics(profile, issues, log.coverage), "base_count": base_count,
            "detection": detection, "signature": signature, "profile": profile, "issues": issues,
            "missing": missing, "outliers": outlier_summary(context),
            # download files are built once here, not on every click
            "issues_csv": export_csv(issues),
            "columns_csv": export_csv(profile.columns),
            "workbook": export_excel(tables),
        }
    st.session_state["analysis"] = cached
    return cached


# ---------------------------------------------------------------------------
# Screens
# ---------------------------------------------------------------------------
def show_detection(result, ds):
    with st.container(border=True):
        st.subheader("Anomaly detection")
        if result.scores.empty:
            st.write(result.reason)
            return
        flagged = result.flagged
        st.write(f"**{len(flagged):,} of {result.usable:,} records reviewed** had unusual combinations of values.")
        st.caption("Fields checked together: " + ", ".join(result.fields))
        if result.total > result.usable:
            st.caption(f"Skipped {result.total - result.usable:,} records with missing or invalid numbers.")
        if not flagged.empty:
            rows = ", ".join(str(ds.to_file_row(int(i))) for i in flagged.head(5).index)
            st.write(f"**File rows to check first** (up to five): {rows}")
            st.caption("An unusual record can still be correct. Check the original file before editing it. "
                       "For the full list, open Findings and choose Unusual combination under Issue Type.")
        st.caption(f"Method: {result.method}")
        points = pd.DataFrame({"File row": [ds.to_file_row(int(i)) for i in result.scores.index],
                               "Score": result.scores.to_numpy()})
        points["Status"] = (points.Score > result.cutoff).map({True: "Review", False: "Other"})
        st.download_button("Download scores (CSV)", export_csv(points), "anomaly_scores.csv", "text/csv")


def show_profile(ds, profile, pc):
    info = profile.file_info
    labels = [("File name", "file_name"), ("Format", "file_format"), ("Size", "file_size"),
              ("Worksheet", "sheet_name"), ("Encoding", "encoding"), ("Rows", "rows"),
              ("Columns", "columns"), ("Analysed at", "analysed_at")]
    with st.expander("File information", icon=":material/description:"):
        st.dataframe(pd.DataFrame([(label, str(info[key])) for label, key in labels
                                   if info.get(key) not in (None, "")], columns=["Item", "Value"]),
                     hide_index=True)

    st.subheader("Column inventory")
    st.dataframe(profile.columns[["column", "inferred_type", "pandas_dtype", "non_null_count",
                                  "missing_count", "missing_pct", "unique_count",
                                  "mixed_types", "sample_values"]].rename(columns={
        "column": "Field", "inferred_type": "Detected type", "pandas_dtype": "Storage type",
        "non_null_count": "Present", "missing_count": "Missing", "missing_pct": "Missing %",
        "unique_count": "Distinct", "mixed_types": "Mixed types", "sample_values": "Examples"}),
        hide_index=True, width="stretch")
    if profile.type_issues:
        st.subheader("Possible type inconsistencies")
        for issue in profile.type_issues:
            st.markdown(f"- {issue['message']}")

    for title, frame in [("Numerical summary", profile.numeric),
                         ("Categorical summary", profile.categorical),
                         ("Date and time summary", profile.dates)]:
        if not frame.empty:
            with st.expander(title, icon=":material/table_chart:"):
                st.dataframe(frame.rename(columns=lambda c: c.replace("_", " ").capitalize()), hide_index=True)

    st.subheader("Explore one column")
    col = st.selectbox("Column", list(ds.df.columns), key="explore_col")
    a = analyze_column(col, ds.df[col], pc)
    if col in set(profile.numeric["column"]):
        show_chart(px.histogram(x=a.number.dropna(), marginal="box", labels={"x": col},
                                color_discrete_sequence=[ACCENT]), "chart_explore")
    elif col in set(profile.dates["column"]):
        per_day = a.timestamp.dropna().dt.normalize().value_counts().sort_index()
        if len(per_day):
            show_chart(px.line(x=per_day.index, y=per_day.values, markers=True,
                               labels={"x": col, "y": "Records"}), "chart_explore")
    else:
        top = a.canon[a.reason.isna()].value_counts().head(15)
        if len(top):
            show_chart(px.bar(x=top.index.astype(str), y=top.values,
                              labels={"x": col, "y": "Records"},
                              color_discrete_sequence=[ACCENT]), "chart_explore")
        else:
            st.info("This column has no recorded values.")


def show_findings(issues, missing, outliers):
    if issues.empty:
        st.success("No findings under the current rules.")
        return
    title, reset = st.columns([3, 1], vertical_alignment="center")
    title.subheader("Filter findings")
    reset.button("Clear filters", on_click=_reset_filters, icon=":material/filter_alt_off:", width="stretch")
    filtered = issues
    boxes = st.columns(4)
    for box, field in zip(boxes, ["severity", "category", "column", "issue_type"]):
        present = set(issues[field].dropna())
        options = [s for s in SEVERITIES if s in present] if field == "severity" else sorted(present)
        chosen = box.multiselect(field.replace("_", " ").title(), options, key=f"filter_{field}",
                                 format_func=(lambda v: v.replace("_", " ").capitalize()) if field == "issue_type" else str)
        if chosen:
            filtered = filtered[filtered[field].isin(chosen)]
    query = st.text_input("Search findings", help="Search by field, issue type, value or explanation.",
                          key="finding_query", icon=":material/search:")
    if query:
        text = filtered[["issue_type", "column", "value", "explanation"]].astype(str)
        text["label"] = text["issue_type"].str.replace("_", " ")
        hit = text.apply(lambda s: s.str.contains(query, case=False, regex=False)).any(axis=1)
        filtered = filtered[hit]

    st.write(f"**{len(filtered):,} of {len(issues):,} findings** across {filtered.row.nunique():,} distinct data rows")
    if filtered.empty:
        st.info("No findings match these filters. Clear the filters to see all findings.")
    st.caption("Data row 1 is the first record. File row includes any header. "
               "Blank row numbers indicate findings about the dataset as a whole.")
    display = filtered.assign(issue_type=filtered.issue_type.str.replace("_", " ").str.capitalize())
    st.dataframe(display.rename(columns=lambda c: c.replace("_", " ").capitalize()), hide_index=True,
                 column_order=["Severity", "File row", "Column", "Issue type", "Value", "Expected",
                               "Explanation", "Row", "Method", "Category", "Issue id"],
                 column_config={"Row": "Data row", "Issue id": "Finding ID"}, width="stretch")
    if not filtered.empty:
        chosen_id = st.selectbox("Read one finding in full", filtered["issue_id"], key="read_finding")
        item = filtered[filtered["issue_id"] == chosen_id].iloc[0]
        with st.container(border=True, key="review_detail"):
            st.text(f"{item['severity']}  /  {item['issue_type'].replace('_', ' ').capitalize()}")
            st.text(item["explanation"])
        st.download_button("Download these findings (CSV)", export_csv(filtered),
                           "findings_filtered.csv", "text/csv")

    with st.expander("Missing-value summary by column"):
        st.dataframe(missing[missing["missing_count"] > 0], hide_index=True)
    with st.expander("Outlier fences by numeric column"):
        st.dataframe(outliers, hide_index=True)


def report_content(result):
    intro, sections = summary(result["profile"], result["issues"])
    if result["detection"] is not None:
        sections.insert(0, ("Anomaly detection", result["detection"].description()))
    coded = result["profile"].overview["coded_reasons"]
    if coded:
        sections.insert(1, ("Recorded missing reasons", ", ".join(f"{k} ({v:,})" for k,v in coded.items())))
    if result["profile"].overview["excluded_cells"]:
        sections.insert(1, ("Study exclusions", "Entries coded as not applicable are excluded from expected cells."))
    return intro, sections


def show_downloads(result, ds):
    filename = ds.file_name
    intro, sections = report_content(result)
    with st.container(border=True, key="report_options"):
        st.subheader("Research reports")
        hide = st.checkbox("Hide file name, worksheet, field names and row numbers in the PDF",
                           key="pdf_private", help="Counts, time and missing reporting periods remain visible.")
        pdf, word = st.columns(2)
        pdf.download_button("Download PDF report", lambda: pdf_report(result, filename, ds.sheet_name, hide),
                            "data_quality_report.pdf", "application/pdf", type="primary",
                            icon=":material/picture_as_pdf:", width="stretch", on_click="ignore")
        word.download_button("Download Word summary", lambda: word_report(filename, intro, sections),
                             "quality_summary.docx", icon=":material/description:",
                             mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                             width="stretch", on_click="ignore")
        with st.expander("Preview Word summary", icon=":material/visibility:"):
            st.write(intro)
            for title, detail in sections:
                st.markdown(f"**{title}**")
                st.text(detail)
    with st.container(border=True, key="exports"):
        st.subheader("Detailed results")
        st.caption("These files can contain values from your study. Review them before sharing.")
        a, b, c = st.columns(3)
        for slot, label, data, path, mime in [
            (a, "Excel workbook", result["workbook"], "data_quality_report.xlsx", MIME_XLSX),
            (b, "All findings (CSV)", result["issues_csv"], "findings.csv", "text/csv"),
            (c, "Column profiles (CSV)", result["columns_csv"], "column_profile.csv", "text/csv")]:
            slot.download_button(label, data, path, mime, width="stretch", icon=":material/download:", on_click="ignore")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(*, hosted=False):
    st.set_page_config(page_title="Data Quality Checker", page_icon=":material/analytics:", layout="wide")
    theme()
    # Keep the privacy preference while the upload screen has no report controls.
    if "pdf_private" in st.session_state:
        st.session_state.pdf_private = st.session_state.pdf_private
    if hosted:
        st.warning("Online demo · Use synthetic data only. Files and study settings go to the hosting server.")
    ds, token, defaults = choose_source(hosted=hosted)
    name, action = st.columns([3.3, 1], vertical_alignment="center")
    with name:
        heading(ds, token in SAMPLES.values())
    for message in ds.warnings:
        st.warning(message)
    pc, cfg, mode, selected = sidebar_settings(ds, token, defaults)
    result = run_analysis(ds, pc, cfg, token, mode, selected)
    profile, issues = result["profile"], result["issues"]
    hide_labels = st.session_state.get("pdf_private", False)
    action.download_button("Export PDF", lambda: pdf_report(result, ds.file_name, ds.sheet_name, hide_labels),
                           "data_quality_report.pdf", "application/pdf", key="quick_pdf",
                           icon=":material/download:", width="stretch", on_click="ignore",
                           help="Use Downloads to choose whether to hide file and field names.")

    for text in issues.loc[issues["issue_type"].isin(["check_failed", "near_duplicate_check_skipped", "comparison_skipped"]),
                           "explanation"]:
        st.warning(text)

    o = profile.overview
    completion = f"{o['completeness_pct']:.2f}%" if o["total_cells"] else "N/A"
    with st.container(key="summary_metrics"):
        values = [f"{o['rows']:,}", f"{o['columns']:,}", completion,
                  f"{o['missing_cells']:,}", f"{len(issues):,}"]
        icons = ["table_rows", "view_column", "task_alt", "grid_off", "flag"]
        labels = ["Rows", "Columns", "Completeness", "Missing cells", "Findings"]
        for box, label, value, icon in zip(st.columns(5), labels, values, icons):
            box.metric(label, value, icon=f":material/{icon}:")
    if o["excluded_cells"]:
        st.caption(f"{o['excluded_cells']:,} entries marked not applicable were excluded from expected cells.")
    t_overview, t_profile, t_findings, t_downloads = st.tabs(
        ["Overview", "Dataset profile", "Findings", "Downloads"])
    with t_overview:
        if result["detection"] is not None or cfg.time_column or cfg.cross_rules:
            show_selected_checks(result, ds, issues, cfg)
        show_overview(ds, profile, issues)
        show_tracking(ds, result, read_upload, sheet_names)
    with t_profile:
        show_profile(ds, profile, pc)
    with t_findings:
        show_findings(issues, result["missing"], result["outliers"])
    with t_downloads:
        show_downloads(result, ds)
        optional_exports(ds, result)


def show_selected_checks(result, ds, issues, cfg):
    if result["detection"] is not None:
        show_detection(result["detection"], ds)

    if cfg.time_column:
        with st.container(border=True):
            st.subheader("Time series review")
            scope = f"Separate timelines by {cfg.time_group}" if cfg.time_group else "One continuous timeline"
            st.caption(f"{scope} | {cfg.time_column} | {cfg.time_frequency}")
            if cfg.time_group and cfg.time_group.strip().casefold() in {"year", "month", "quarter", "week", "day"}:
                st.warning(f"Grouping by {cfg.time_group} can hide gaps between groups. "
                           "For one timeline, choose No category and click Run time checks again.")
            findings = issues[issues.category == CAT_TIME]
            if ((issues.issue_type == "check_failed") & (issues.method == "time_series")).any():
                st.warning("The time checks could not run.")
            else:
                gaps = findings[findings.issue_type == "missing_period_dataset_level"]
                skipped = findings[(findings.issue_type == "time_series_skipped") &
                                   (findings.column == cfg.time_column)]
                st.markdown("**Missing periods**")
                for message in skipped.explanation:
                    st.warning(message)
                if not gaps.empty:
                    for message in gaps.explanation.head(10):
                        st.text(message)
                    if len(gaps) > 10:
                        st.caption(f"Showing 10 of {len(gaps)} gaps. See Findings for the full list.")
                elif not skipped.empty:
                    st.caption("No gaps found among the usable dates. Check the skipped records.")
                else:
                    st.write("No gaps found between the first and last reported periods.")
                st.caption("The check uses your expected dates where supplied, otherwise the first and last usable dates.")
                other = findings.drop(index=gaps.index.union(skipped.index))
                if not other.empty:
                    st.markdown("**Other time checks**")
                    for message in other.explanation.head(5):
                        st.text(message)
                if not findings.empty:
                    st.caption("For all results, choose Time series under Category in Findings.")
            for note in findings.loc[findings.issue_type == "seasonal_skipped", "explanation"].head(1):
                st.caption(note)
            if cfg.time_values and cfg.seasonal:
                st.caption("Seasonal checks compare with the recurring pattern and trend. Short or incomplete series use recent values.")
            elif cfg.time_values:
                st.caption("Changes are compared with the median of at least four values in the previous "
                           "six periods. Missing, repeated and out-of-range observations are excluded. "
                           "A sudden change can reflect a real event.")

    if cfg.cross_rules:
        with st.container(border=True):
            st.subheader("Comparison results")
            for rule in cfg.cross_rules:
                matches = issues[(issues.category == "Consistency") & (issues.expected == rule.expression)]
                violations = matches[matches.row.notna()]
                st.text(rule.expression)
                if violations.empty:
                    st.caption("No violations found in the records that could be compared.")
                else:
                    rows = ", ".join(str(n) for n in violations.file_row.head(5))
                    st.write(f"**Records to review: {len(violations)}**. File rows (first five): {rows}.")
                    st.text(violations.explanation.iloc[0])
            st.caption("For all results, open Findings and select Consistency under Category.")


if __name__ == "__main__":
    main()
