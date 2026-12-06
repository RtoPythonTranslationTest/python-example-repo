import math
import numbers

import numpy as np


def summary_stats(x, remove_missing=True):
    """Return dict with n, mean and (sample) variance, mirroring R's summary_stats."""
    if isinstance(x, numbers.Number) or isinstance(x, np.generic):
        x = [x]
    try:
        arr = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=object)
    except TypeError:
        raise TypeError("x must be numeric")
    arr = arr.ravel()
    vals = []
    for v in arr:
        if v is None:
            vals.append(math.nan)  # NA
        elif isinstance(v, (bool, np.bool_)) or not isinstance(v, (numbers.Real, np.number)):
            raise TypeError("x must be numeric")
        else:
            vals.append(float(v))
    a = np.array(vals, dtype=float)
    if remove_missing:
        a = a[~np.isnan(a)]
    if a.size == 0:
        raise ValueError("No observations remaining")
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "variance": float(np.var(a, ddof=1)) if a.size > 1 else math.nan,
    }
