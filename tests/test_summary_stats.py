import math
import pytest
from summary_stats import summary_stats


def test_basic_removes_na():
    r = summary_stats([1.5, 2, 10, None, 3.25, float("nan")])
    assert r["n"] == 4
    assert r["mean"] == pytest.approx(4.1875, rel=1e-12)
    assert r["variance"] == pytest.approx(15.557291666666666, rel=1e-12)


def test_keep_missing():
    r = summary_stats([1, float("nan"), 3], remove_missing=False)
    assert r["n"] == 3 and math.isnan(r["mean"]) and math.isnan(r["variance"])


def test_single():
    r = summary_stats([5])
    assert r["n"] == 1 and r["mean"] == 5 and math.isnan(r["variance"])


def test_errors():
    with pytest.raises(ValueError, match="No observations remaining"):
        summary_stats([float("nan")])
    with pytest.raises(ValueError):
        summary_stats([])
    with pytest.raises(TypeError, match="x must be numeric"):
        summary_stats(["a"])
    with pytest.raises(TypeError):
        summary_stats([True, False])
