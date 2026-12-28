"""Researcher-facing controls and read-only results."""
from copy import copy
from datetime import datetime

import pandas as pd
import streamlit as st

from dq_tool.app_helpers import export_csv
from dq_tool.checks import run_all_checks
from dq_tool.research import suggest, compare, cleaned_copy, copy_xlsx
from dq_tool.templates import restore, settings_json
from dq_tool.loader import DataLoadError


def study_controls(ds, token):
    columns = list(ds.df.columns)
    with st.sidebar.expander("Study settings", icon=":material/bookmark_border:"):
        st.caption("Load a template with the same fields, or download your current settings in Downloads.")
        template = st.file_uploader("Saved settings", type=["json"], key=f"template|{token}")
        if template and st.button("Load study settings"):
            try:
                settings = restore(template.getvalue(), token, columns)
                st.session_state.update(settings)
                st.success("Settings loaded. Review them for this study.")
            except (ValueError, TypeError, OverflowError, RecursionError):
                st.error("Check that the template has matching fields and valid settings. "
                         "Complex ID patterns must be entered manually.")
        if st.checkbox("Suggest rules from this file", key=f"suggest|{token}"):
            proposals = suggest(ds.df)
            chosen = st.multiselect("Choose suggestions to use", list(proposals), key=f"choices|{token}")
            st.caption("Observed values may include errors. Confirm each rule against your study protocol.")
            if st.button("Use selected suggestions", disabled=not chosen):
                for choice in chosen:
                    control, value = proposals[choice]
                    key = f"{control}|{token}"
                    if control in ("req", "uniq"):
                        st.session_state[key] = list(dict.fromkeys([*st.session_state.get(key, []), value]))
                    else:
                        lines = st.session_state.get(key, "").splitlines()
                        field = value.partition(",")[0]
                        if not any(x.partition(",")[0].strip() == field for x in lines):
                            st.session_state[key] = "\n".join(lines + [value])
                        else:
                            st.info(f"Kept the existing rule for {field}.")


def show_tracking(ds, result, read_upload, sheet_names):
    token, pc, cfg, *_ = result["signature"]
    with st.expander("Compare against an earlier file", icon=":material/compare_arrows:"):
        st.caption("The earlier file stays separate. A difference can reflect a real change in the study population.")
        upload = st.file_uploader("Earlier data", type=["csv", "xlsx", "xls"], key=f"prior|{token}")
        if upload:
            try:
                data = upload.getvalue()
                sheet = None
                if upload.name.lower().endswith((".xlsx", ".xls")):
                    sheet = st.selectbox("Earlier worksheet", sheet_names(data, upload.name))
                previous = read_upload(data, upload.name, sheet, None)
                table = compare(previous.df, ds.df, pc)
                st.write(f"Earlier records: {previous.n_rows:,}. Current records: {ds.n_rows:,}.")
                missing = table.loc[table.Comparison == "Absent now", "Field"]
                added = table.loc[table.Comparison == "Added", "Field"]
                if len(missing):
                    st.text("Missing from the new file: " + ", ".join(missing))
                if len(added):
                    st.text("New fields: " + ", ".join(added))
                change = table["Current missing %"] - table["Earlier missing %"]
                if change.notna().any() and change.max() > 0:
                    worst = table.loc[change.idxmax()]
                    st.text(f"The largest increase in missing entries was in {worst.Field}, "
                            f"from {worst['Earlier missing %']}% to {worst['Current missing %']}%.")
                st.dataframe(table, hide_index=True)
                st.caption("Distances run from 0 (same distribution) to 1 (no overlap at the extreme). "
                           "KS compares numeric values and JS compares categories. Blanks are assessed separately.")
                st.download_button("Download comparison", export_csv(table), "comparison.csv", "text/csv")
            except (ValueError, OSError, DataLoadError) as exc:
                st.error(f"Could not compare this file. {exc}")
    with st.expander("Assessment history", icon=":material/history:"):
        st.caption("Save aggregate results for this browser session. Compare runs using the same rules. "
                   "No file names or source rows are stored in the history.")
        history = st.session_state.setdefault("study_history", [])
        if st.button("Remember this assessment"):
            dim = result["dimensions"]
            history.append({"Time": datetime.now().isoformat(timespec="seconds"),
                            "Rows": ds.n_rows, "Findings": len(result["issues"]),
                            **dict(zip(dim.Dimension, dim.Percent))})
        if st.button("Clear history"):
            history.clear()
        if history:
            history_frame = pd.DataFrame(history).drop(columns=["Readiness", "Purpose", "Index"], errors="ignore")
            st.dataframe(history_frame, hide_index=True)
            st.download_button("Download history", export_csv(history_frame), "history.csv", "text/csv")


def optional_exports(ds, result):
    token, pc, cfg, *_ = result["signature"]
    st.download_button("Download study settings", settings_json(st.session_state, token, list(ds.df)),
                       "study_settings.json", "application/json")
    st.caption("Settings contain field names, codes and rules. Check before sharing.")
    with st.expander("Optional cleaned copy", icon=":material/file_copy:"):
        st.caption("Only the selected sheet's loaded values are copied. Formatting, formulas and other worksheets "
                   "are not carried over. All records stay in their original order.")
        fields = st.multiselect("Trim surrounding spaces in these fields", list(ds.df), key=f"trim|{token}")
        codes = st.multiselect("Also blank these missing codes in selected fields", sorted(pc.placeholders),
                               key=f"blank|{token}")
        if not fields:
            return
        frame, changes = cleaned_copy(ds.df, fields, set(codes), pc, ds.has_header)
        if changes.empty:
            st.info("No changes found in the selected fields.")
            return
        if not frame.notna().any(axis=1).all():
            st.caption("Blank records can be ignored by spreadsheet readers at the end of a sheet.")
        st.write(f"{len(changes):,} proposed changes. The dashboard continues to assess the original.")
        st.dataframe(changes.head(100), hide_index=True)
        if len(changes) > 100:
            st.caption("Showing the first 100 changes. Review the complete change log before exporting.")
        st.download_button("Download change log", export_csv(changes), "proposed_changes.csv", "text/csv")
        if st.checkbox("Prepare this separate copy", key=f"confirm|{token}|{fields}|{codes}"):
            preview = copy(ds)
            preview.df = frame
            updated = run_all_checks(preview, pc, cfg)
            st.write(f"Standard rule findings before: {result['base_count']:,}. After: {len(updated):,}. "
                     "Optional model and paired matching results are excluded from this comparison.")
            try:
                st.download_button("Download cleaned copy (Excel)", copy_xlsx(frame, ds.has_header),
                                   "cleaned_copy.xlsx",
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            except (ValueError, OverflowError, TypeError) as exc:
                st.error(f"Excel export unavailable. {exc}")
