"""Portable settings. Copy only recognized, typed controls between compatible study files."""
import json
import math
import re

LISTS = {"req", "near", "uniq", "features", "ts_values"}
COLUMNS = {"ts_date", "ts_group_v2", "pair1", "pair2"}
TEXT = {"rng", "alw", "pat", "codes", "xreq", "why", "start", "end"}
BOOL = {"ts_on", "day", "season"}
NUM = {"count": (0, 100), "thr": (50, 100), "z": (1., 10.), "iqr": (.5, 10.)}


def settings_json(state, token, columns):
    values = {k: state[f"{k}|{token}"] for k in LISTS | COLUMNS | TEXT | BOOL | set(NUM) | {"mode", "ts_freq"}
              if f"{k}|{token}" in state}
    for i in range(values.get("count", 0)):
        prefix = f"cross|{token}|{i}|"
        for key in state:
            if key.startswith(prefix):
                values[f"cross|{i}|{key[len(prefix):]}"] = state[key]
    return json.dumps(dict(version=1, fields=columns, controls=values), indent=2, allow_nan=False)


def restore(raw, token, columns):
    from dq_tool.anomaly import AUTO, FOREST, DEEP
    from dq_tool.checks import PERIODS
    from dq_tool.rules import COMPARE, CALCULATE

    if len(raw) > 200000:
        raise ValueError("Settings file is too large.")
    obj = json.loads(raw)
    if not isinstance(obj, dict) or obj.get("version") != 1 or not isinstance(obj.get("controls"), dict):
        raise ValueError("Choose a settings file downloaded from this tool.")
    if sorted(obj.get("fields", [])) != sorted(columns):
        raise ValueError("The saved fields do not match this study file.")
    result = {}
    for key, val in obj["controls"].items():
        # Keep older study templates usable without restoring retired controls.
        if key in {"purpose", "essential", "study_group", "minimum", "tolerance"}:
            continue
        dest = f"{key}|{token}"
        if key in LISTS:
            ok = isinstance(val, list) and all(c in columns for c in val)
        elif key in COLUMNS:
            ok = val is None or val in columns
        elif key in BOOL:
            ok = isinstance(val, bool)
        elif key in TEXT:
            ok = isinstance(val, str)
            if key == "pat" and ok:
                # Only portable, simple ID patterns are accepted from files.
                for line in val.splitlines():
                    pattern = line.partition(",")[2].strip()
                    if line.strip() and not re.fullmatch(r"\^?[A-Za-z0-9_-]*(?:\\d|\[0-9\])\{[0-9]{1,3}\}\$?", pattern):
                        raise ValueError("Enter complex ID patterns directly in Analysis settings.")
        elif key in NUM:
            low, high = NUM[key]
            ok = type(val) is type(low) and math.isfinite(val) and low <= val <= high
        elif key == "mode":
            ok = val in ("Off", AUTO, FOREST, DEEP)
        elif key == "ts_freq":
            ok = val in PERIODS
        elif re.fullmatch(r"cross\|[0-9]{1,2}\|[^|]+", key):
            _, n, label = key.split("|")
            dest = f"cross|{token}|{n}|{label}"
            options = {"Must be": list(COMPARE), "Calculation (optional)": ["None", *CALCULATE],
                       "Field to check": [None, *columns], "Compared with": [None, *columns],
                       "Additional field for calculation": [None, *columns]}
            ok = val in options.get(label, [])
        else:
            ok = False
        if not ok:
            raise ValueError("Invalid setting in the template.")
        result[dest] = val
    return result
