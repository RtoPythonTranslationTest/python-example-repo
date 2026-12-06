import math
import pytest
from robust_stats import robust_stats

# Reference values produced with real R (source of R/robust_stats.R), %.17g.


def check(r, tm, mad, iqr):
    assert r["trimmed_mean"] == pytest.approx(tm, rel=1e-12, abs=1e-15)
    assert r["mad"] == pytest.approx(mad, rel=1e-12, abs=1e-15)
    assert r["iqr"] == pytest.approx(iqr, rel=1e-12, abs=1e-15)


def test_default_trim_removes_na():
    check(robust_stats([1.5, 2, 10, None, 3.25, 100, 7, 8, 9, 0.5]),
          15.694444444444445, 5.5597499999999993, 7)


def test_trim_quarter():
    check(robust_stats([1.5, 2, 10, 3.25, 100, 7, 8, 9, 0.5, 4, 5], trim=0.25),
          5.4642857142857144, 4.4478, 5.875)


def test_trim_half_is_median():
    check(robust_stats([1, 2, 3, 4, 100], trim=0.5), 3, 1.4825999999999999, 2)


def test_keep_missing():
    r = robust_stats([1, None, 3], remove_missing=False)
    assert all(math.isnan(v) for v in r.values())


def test_single():
    check(robust_stats([5]), 5, 0, 0)


def test_errors():
    with pytest.raises(ValueError, match="No observations"):
        robust_stats([None, float("nan")])
    with pytest.raises(TypeError):
        robust_stats(["a"])
    for bad in (-0.1, 0.6, float("nan"), "a"):
        with pytest.raises(ValueError, match="trim"):
            robust_stats([1, 2], trim=bad)
