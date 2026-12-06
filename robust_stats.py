import math
import numbers

import numpy as np


def _to_float_array(x):
    if isinstance(x, numbers.Number) or isinstance(x, np.generic):
        x = [x]
    try:
        arr = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=object)
    except TypeError:
        raise TypeError("x must be numeric")
    vals = []
    for v in arr.ravel():
        if v is None:
            vals.append(math.nan)
        elif isinstance(v, (bool, np.bool_)) or not isinstance(v, (numbers.Real, np.number)):
            raise TypeError("x must be numeric")
        else:
            vals.append(float(v))
    return np.array(vals, dtype=float)


def robust_stats(x, trim=0.1, remove_missing=True):
    """Return dict with trimmed_mean, mad and iqr, mirroring R's robust_stats."""
    a = _to_float_array(x)
    if (
        isinstance(trim, (bool, np.bool_))
        or not isinstance(trim, (numbers.Real, np.number))
        or math.isnan(trim)
        or trim < 0
        or trim > 0.5
    ):
        raise ValueError("trim must be a single number between 0 and 0.5")
    if remove_missing:
        a = a[~np.isnan(a)]
    if a.size == 0:
        raise ValueError("No observations remaining")
    if np.isnan(a).any():
        return {"trimmed_mean": math.nan, "mad": math.nan, "iqr": math.nan}

    n = a.size
    if trim >= 0.5:
        tmean = float(np.median(a))
    else:
        lo = int(math.floor(n * trim))
        s = np.sort(a)
        tmean = float(np.mean(s[lo:n - lo]))
    med = np.median(a)
    mad = float(1.4826 * np.median(np.abs(a - med)))
    q1, q3 = np.quantile(a, [0.25, 0.75])
    return {"trimmed_mean": tmean, "mad": mad, "iqr": float(q3 - q1)}
