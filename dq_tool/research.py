"""Local research tools. Input datasets remain read-only."""
from collections import defaultdict
from io import BytesIO
from itertools import combinations
import re

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from rapidfuzz.fuzz import ratio
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from dq_tool.checks import CAT_DUPLICATE, INFO, Issue
from dq_tool.profiler import _placeholder_key, analyze_column


def code_map(text):
    codes = {}
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        raw, _, reason = line.partition(",")
        key = _placeholder_key(raw)
        if not key or not reason.strip() or key in codes:
            raise ValueError(f"Missing code line {i} needs a unique code and a reason separated by a comma.")
        codes[key] = reason.strip()
    return codes


def suggest(df):
    """Only propose constraints, never learn a rule silently."""
    proposals = {}
    for name in df:
        s = df[name].dropna().astype(str).str.strip()
        s = s[s.ne("")]
        if len(s) < 5 or any(ch in name for ch in ",\r\n"):
            continue
        if re.search(r"(^|[_\W])(id|code|identifier)($|[_\W])", name, re.I):
            if s.nunique() / len(s) >= .95:
                proposals[f"Check {name} for repeated identifiers"] = ("uniq", name)
                proposals[f"Require {name} on every record"] = ("req", name)
            common = s.str.extract(r"^([A-Za-z]+)[0-9]+$", expand=False)
            if common.notna().mean() >= .95:
                prefix = common.mode()[0]
                size = int(s.str.len().mode()[0]) - len(prefix)
                if size > 0 and (s.str.startswith(prefix) & s.str.len().eq(size + len(prefix))).mean() >= .95:
                    proposals[f"Expect {name} to start with {prefix} and have {size} digits"] = (
                        "pat", f"{name},^{prefix}[0-9]{{{size}}}$")
        if 2 <= s.nunique() <= min(8, len(s) // 3) and s.str.fullmatch(r"[A-Za-z][A-Za-z _-]{0,25}").all():
            choices = ", ".join(s.unique())
            proposals[f"Allow only these values in {name}: {choices}"] = ("alw", f"{name},{choices}")
    return proposals


def compare(reference, current, pc):
    """Effect sizes, without inferring defective data from statistical significance."""
    rows = []
    for name in dict.fromkeys([*reference.columns, *current.columns]):
        if name not in reference or name not in current:
            rows.append((name, "Added" if name in current else "Absent now", None, None, None))
            continue
        a, b = (analyze_column(name, df[name], pc) for df in (reference, current))
        missing = [round(100 * x.reason.notna().mean(), 2) for x in (a, b)]
        score, method = None, "Insufficient values"
        if all(x.reason.isna().any() for x in (a, b)):
            if all(x.number.count() >= .8 * x.reason.isna().sum() for x in (a, b)):
                score = ks_2samp(a.number.dropna(), b.number.dropna(), method="auto").statistic
                method = "Numeric (KS)"
            elif max(a.canon.nunique(), b.canon.nunique()) <= 100:
                counts = pd.concat([x.canon.value_counts() for x in (a, b)], axis=1).fillna(0)
                score = jensenshannon(*counts.to_numpy(dtype=float).T, base=2)
                method = "Categories (JS)"
            else:
                method = "Many distinct values"
        rows.append((name, method, *missing, round(float(score), 3) if score is not None else None))
    result = pd.DataFrame(rows, columns=["Field", "Comparison", "Earlier missing %", "Current missing %", "Distance"])
    for field in ("Earlier missing %", "Current missing %", "Distance"):
        result[field] = pd.to_numeric(result[field])
    return result


def linked_pairs(ctx, exact, fuzzy, threshold):
    """Block on a shared field, then compare a different field. No record merging."""
    if not exact or not fuzzy or exact == fuzzy:
        return []
    groups = defaultdict(list)
    a, b = ctx.analysis(exact), ctx.analysis(fuzzy)
    for row, x, y in zip(ctx.df.index, a.canon, b.canon):
        if pd.notna(x) and pd.notna(y):
            groups[str(x).casefold()].append((int(row), str(y).casefold()))
    if sum(len(g)*(len(g)-1)//2 for g in groups.values()) > 100000:
        return [Issue(None, exact, CAT_DUPLICATE, "matching_skipped", None, "Smaller groups",
                      "Two-field match", INFO, "Choose a more distinctive exact field to reduce candidate pairs.")]
    hits = []
    for group in groups.values():
        for (r, x), (s, y) in combinations(group, 2):
            similarity = ratio(x, y)
            if similarity >= threshold:
                hits.append(Issue(s, fuzzy, CAT_DUPLICATE, "possible_record_match", None,
                                  "Verify whether both records belong to one entity", "Two-field match", INFO,
                                  f"Data rows {r} and {s} agree on {exact}. The text in {fuzzy} is "
                                  f"{similarity:.1f}% similar. Verify both before counting them separately."))
    return hits


def cleaned_copy(df, fields, blanks, pc, header):
    """Only trim selected text and optionally blank explicitly chosen missing codes."""
    copy = df.copy(deep=True)
    for c in fields:
        copy[c] = copy[c].astype(object)
    changes = []
    for name in fields:
        for row, value in df[name].items():
            if _placeholder_key(value) in blanks and _placeholder_key(value) in pc.placeholders:
                new, action = None, "Blank selected missing code"
            elif isinstance(value, str) and value.strip() != value:
                new, action = value.strip(), "Trim surrounding spaces"
            else:
                continue
            copy.at[row, name] = new
            changes.append((int(row) + int(header), name, action, repr(value), repr(new)))
    return copy, pd.DataFrame(changes, columns=["File row", "Field", "Change", "Before", "After"])


def copy_xlsx(df, header):
    """Write text as literal strings, including any leading formula characters."""
    book = Workbook()
    sheet = book.active
    sheet.title = "Cleaned copy"
    def write(values, row):
        for col, v in enumerate(values, 1):
            if pd.isna(v):
                continue
            if isinstance(v, str) and (len(v) > 32767 or ILLEGAL_CHARACTERS_RE.search(v)):
                raise ValueError("A text cell cannot be represented safely in Excel.")
            cell = sheet.cell(row, col, v)
            if isinstance(v, str):
                cell.data_type = "s"
    if header:
        write(df.columns, 1)
    for row, values in enumerate(df.itertuples(index=False, name=None), 1 + int(header)):
        write(values, row)
    buf = BytesIO()
    book.save(buf)
    return buf.getvalue()

