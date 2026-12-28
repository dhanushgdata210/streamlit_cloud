"""Presentation helpers for the local research dashboard."""
from html import escape
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from dq_tool.checks import SEVERITIES

ACCENT = "#087e80"
COLORS = dict(zip(SEVERITIES, ["#ac3051", "#db623d", "#e7ac3f", "#128d88", "#7586a4"]))


def theme():
    css = Path(__file__).with_name("dashboard.css").read_text(encoding="utf-8-sig")
    st.html(f"<style>{css}</style>")
    st.sidebar.html("""
        <div class="dq-brand">
          <span class="dq-mark" aria-hidden="true"><i></i><i></i><i></i></span>
          <div>Data Quality Checker</div>
        </div>""")


def heading(ds, sample):
    tag = "Synthetic sample" if sample else "Uploaded file"
    sheet = f" &nbsp; / &nbsp; {escape(str(ds.sheet_name))}" if ds.sheet_name else ""
    st.html(f"""<div class="dq-heading">
        <h1>Dataset review</h1>
        <div class="dq-file"><span class="dq-pill">{tag}</span>
        <span>{escape(ds.file_name)}{sheet}</span></div></div>""")


def upload_screen():
    st.html("""<div class="dq-intro">
        <h1>Upload a dataset</h1></div>""")


def show_chart(fig, key, height=300):
    fig.update_layout(height=height, margin=dict(l=8, r=12, t=12, b=8), showlegend=False,
                      font=dict(family="Segoe UI, sans-serif", color="#455d72", size=12),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      hoverlabel=dict(bgcolor="white", font_size=13))
    fig.update_xaxes(gridcolor="#eaf0f3", zeroline=False)
    fig.update_yaxes(gridcolor="#eaf0f3", zeroline=False)
    st.plotly_chart(fig, key=key, theme=None, config={"displaylogo": False, "displayModeBar": False})


def severity_panel(issues):
    st.subheader("Findings by severity")
    if issues.empty:
        st.success("No findings under the current settings.")
        return
    counts = issues.severity.value_counts().reindex(SEVERITIES, fill_value=0)
    donut, legend = st.columns([1.1, 1], vertical_alignment="center")
    with donut:
        fig = go.Figure(go.Pie(labels=SEVERITIES, values=counts, hole=.77, sort=False,
                               direction="clockwise", textinfo="none",
                               marker=dict(colors=list(COLORS.values()), line=dict(width=2, color="white")),
                               hovertemplate="%{label} · %{value} (%{percent})<extra></extra>"))
        fig.add_annotation(x=.5, y=.5, text=f"<b>{len(issues):,}</b><br><span style='font-size:12px'>Findings</span>",
                           font=dict(size=24, color="#19364b"), showarrow=False, xref="paper", yref="paper")
        show_chart(fig, "chart_severity", 212)
    with legend:
        labels = "".join(f'<div><i style="background:{COLORS[name]}"></i>{name}<b>{counts[name]:,}</b></div>'
                         for name in SEVERITIES)
        st.html(f'<div class="dq-key">{labels}</div>')
    priority = next(name for name in SEVERITIES if counts[name])
    number = counts[priority]
    noun = "finding" if number == 1 else "findings"
    st.caption(f"Review the {number:,} {priority.lower()} severity {noun} first.")


def missing_panel(profile):
    st.subheader("Missing values by field")
    missing = profile.columns[profile.columns.missing_count > 0]
    if missing.empty:
        st.success("No missing entries in the expected cells.")
        return
    top = missing.nlargest(8, "missing_pct").iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top.missing_pct, y=list(range(len(top))), orientation="h", width=.5,
        marker_color=ACCENT, marker_cornerradius=5,
        text=[f"{n:,}  ({p:g}%)" for n, p in zip(top.missing_count, top.missing_pct)],
        textposition="outside", textfont=dict(color="#304a5e", size=12), cliponaxis=False,
        customdata=[escape(c) for c in top.column],
        hovertemplate="%{customdata}<br>Missing: %{text}<extra></extra>"))
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(top))),
                     ticktext=[escape(c if len(c) < 22 else c[:20]+"...") for c in top.column],
                     automargin=True, showgrid=False, ticks="outside", ticklen=6, tickcolor="white")
    fig.update_xaxes(visible=False, range=[0, max(.01, top.missing_pct.max()) * 1.55])
    show_chart(fig, "chart_missing", 212)
    st.caption(f"{len(missing):,} of {profile.overview['columns']:,} fields have missing entries. "
               + ("Showing the eight highest rates." if len(missing) > 8 else "Labels show count and percentage."))


def show_overview(ds, profile, issues):
    left, right = st.columns([1, 1.08])
    with left, st.container(border=True, key="severity_panel"):
        severity_panel(issues)
    with right, st.container(border=True, key="missing_panel"):
        missing_panel(profile)
    if not issues.empty:
        with st.container(border=True, key="findings_table"):
            st.subheader("Findings by type")
            grouped = issues.groupby(["category", "issue_type", "severity"], sort=False).size().reset_index(name="Count")
            grouped["issue_type"] = grouped.issue_type.str.replace("_", " ").str.capitalize()
            st.dataframe(grouped, column_order=["severity", "issue_type", "category", "Count"],
                         column_config={"severity": "Severity", "issue_type": "Finding", "category": "Category"},
                         hide_index=True, width="stretch", height=min(315, 36 * (len(grouped)+1)+4))
    with st.expander("Preview the first 50 records", icon=":material/table_view:"):
        st.dataframe(ds.df.head(50).astype(str), width="stretch")
