"""Optional, local multivariate screening. Row thresholds are heuristics."""
from dataclasses import dataclass, field
import logging
import re

import numpy as np
import pandas as pd

from dq_tool.checks import CAT_OUTLIER, INFO, Issue, is_numeric_column

AUTO = "Automatic"
FOREST = "Isolation Forest"
DEEP = "Deep learning (autoencoder)"
BASE = "Standard checks only"
MIN_ROWS = 100
DEEP_LIMIT = 1000
MAX_FIELDS = 32
SEED = 42


@dataclass
class Screening:
    requested: str
    total: int
    fields: list = field(default_factory=list)
    usable: int = 0
    method: str = BASE
    reason: str = ""
    scores: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    cutoff: float = 0.0

    @property
    def flagged(self):
        return self.scores[self.scores > self.cutoff].sort_values(ascending=False)

    def description(self):
        details = (f"{self.method}. {self.reason} "
                   f"{self.usable:,} of {self.total:,} rows eligible across {len(self.fields)} fields.")
        if not self.scores.empty:
            details += (f" {len(self.flagged):,} flagged for review. "
                        "An unusual combination may be valid. Check it against the source.")
        return details


def _forest(x):
    from sklearn.ensemble import IsolationForest

    model = IsolationForest(n_estimators=120, random_state=SEED, n_jobs=1)
    model.fit(x)
    return -model.score_samples(x)


def _autoencoder(x):
    """Score each record with a network that never trained on that record."""
    from sklearn.model_selection import KFold
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import RobustScaler

    scores = np.empty(len(x))
    width = x.shape[1]
    hidden = max(8, width * 2)
    # Bound training cost while retaining a score for every eligible record.
    rng = np.random.default_rng(SEED)
    baseline = np.empty(len(x))
    for train, test in KFold(3, shuffle=True, random_state=SEED).split(x):
        if len(train) > 10000:
            train = rng.choice(train, 10000, replace=False)
        scaler = RobustScaler().fit(x[train])
        fit = np.clip(scaler.transform(x[train]), -6, 6)
        held = scaler.transform(x[test])
        net = MLPRegressor(hidden_layer_sizes=(hidden, width // 2, hidden),
                           activation="relu", learning_rate_init=0.005, tol=0.0005,
                           random_state=SEED, max_iter=200,
                           early_stopping=True, n_iter_no_change=10)
        net.fit(fit, fit)
        if net.n_iter_ >= net.max_iter:
            raise ValueError("Network reached its training limit")
        reconstruction = net.predict(np.clip(held, -6, 6))
        scores[test] = np.mean((held - reconstruction) ** 2, axis=1)
        baseline[test] = np.mean(held ** 2, axis=1)
    if not np.isfinite(scores).all() or np.median(scores) >= np.median(baseline):
        raise ValueError("Insufficient reconstruction improvement")
    # Scale to the typical error before compressing the long right tail.
    return np.log1p(scores / max(float(np.median(scores)), 1e-10))


def _matrix(ctx, selected):
    identifiers = {c.casefold() for c in ctx.config.unique_columns}
    features = {}
    for c in ctx.columns:
        if selected and c not in selected:
            continue
        if c.casefold() in identifiers or re.search(r"(^|[\W_])(id|identifier|index)($|[\W_])", c, re.I):
            continue
        if not is_numeric_column(ctx, c):
            continue
        values = ctx.analysis(c).number.replace([np.inf, -np.inf], np.nan)
        if values.nunique() > 1:
            features[c] = values
    complete = pd.DataFrame(features, index=ctx.df.index).dropna()
    return complete.loc[:, complete.nunique() > 1]


def screen(ctx, log, mode=AUTO, selected=()):
    """Append informational findings to the existing issue log without editing data."""
    result = Screening(mode, len(ctx.df))
    frame = _matrix(ctx, selected)
    result.fields = list(frame.columns)
    if frame.shape[1] < 2:
        result.reason = "Choose at least two varying numeric fields with overlapping values. Identifiers are excluded."
        return result
    result.usable = len(frame)
    if frame.shape[1] > MAX_FIELDS:
        result.reason = f"Choose up to {MAX_FIELDS} fields for analysis."
        return result
    if mode not in (AUTO, FOREST, DEEP):
        raise ValueError("Unknown detection mode")
    if len(frame) < MIN_ROWS:
        result.reason = f"Anomaly detection needs at least {MIN_ROWS:,} complete numeric records."
        return result
    x = frame.to_numpy(dtype=float)
    scores = None
    reason = "Isolation Forest was selected manually."
    if mode != FOREST and len(frame) > DEEP_LIMIT:
        try:
            scores = _autoencoder(x)
            result.method = DEEP
            reason = "Over 1,000 usable rows. The network improved on a median baseline for held-out records."
        except (ValueError, ArithmeticError, ImportError, MemoryError):
            reason = "The network could not complete or improve on the baseline. Using Isolation Forest instead."
    elif mode != FOREST:
        reason = f"Deep learning requires more than {DEEP_LIMIT:,} usable rows."
    if scores is None:
        try:
            scores = _forest(x)
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite model output")
            result.method = FOREST
        except (ValueError, ArithmeticError, ImportError, MemoryError):
            logging.warning("Optional model unavailable", exc_info=True)
            result.reason = "Model scoring failed. Check the installation and numeric ranges."
            return result

    result.reason = reason
    result.scores = pd.Series(scores, index=frame.index)
    # A conservative outer fence avoids assigning a fixed quota of anomalies.
    q1, q3 = np.percentile(scores, [25, 75])
    result.cutoff = float(q3 + 3 * max(q3 - q1, 1e-10))
    names = ", ".join(result.fields)
    for row, score in result.flagged.items():
        log.add(Issue(row=int(row), column=None, category=CAT_OUTLIER,
                      issue_type="unusual_combination", severity=INFO,
                      method=result.method, value=f"Score {score:.6g}",
                      expected=f"Score at or below {result.cutoff:.6g}",
                      explanation=f"The combination of {names} is unusual compared with other records. "
                                  "Check the original entries and units. Keep the record if verified."))
    return result

