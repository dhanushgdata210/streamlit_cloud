"""Optional robust seasonal screening on complete, regularly spaced observations."""
import numpy as np


def seasonal_flags(single, field, frequency, expected):
    cycle = {"Monthly": 12, "Quarterly": 4, "Daily": 7, "Weekly": 52}.get(frequency)
    if not cycle or expected < cycle * 3 or len(single) != expected or single[field].isna().any():
        return None
    from statsmodels.tsa.seasonal import STL

    y = single[field].to_numpy(dtype=float)
    fit = STL(y, period=cycle, robust=True).fit()
    residual = fit.resid
    median = np.median(residual)
    deviation = np.abs(residual - median)
    limit = max(6 * 1.4826 * np.median(deviation), 1e-8, .05 * np.median(np.abs(y)))
    return [(single.index[i], single.period.iloc[i], y[i], y[i] - residual[i])
            for i in np.flatnonzero(deviation > limit)]

