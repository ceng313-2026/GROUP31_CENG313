"""Tests for the metric per row, the paired bootstrap and the confusion table."""
import numpy as np
import pytest

from src.utils import average_precision, map_at_3, paired_bootstrap, top_confusions


def test_average_precision_gives_the_points_of_each_row():
    truth = ["A", "A", "A", "A"]
    top3 = [["A", "B", "C"], ["B", "A", "C"], ["B", "C", "A"], ["B", "C", "D"]]
    points = average_precision(truth, top3)
    assert points.tolist() == [1, 1 / 2, 1 / 3, 0]
    assert points.mean() == pytest.approx(map_at_3(truth, top3))


def test_paired_bootstrap_is_zero_for_equal_scores():
    ap = np.random.default_rng(0).random(100)
    assert paired_bootstrap(ap, ap) == (0, 0, 0)


def test_paired_bootstrap_interval_contains_the_difference():
    rng = np.random.default_rng(0)
    b = rng.random(500)
    a = b + rng.normal(0.1, 0.05, 500)
    diff, low, high = paired_bootstrap(a, b)
    assert diff == pytest.approx((a - b).mean())
    assert 0 < low < diff < high
    assert paired_bootstrap(a, b) == (diff, low, high)
    assert paired_bootstrap(b, a)[0] == pytest.approx(-diff)


def test_top_confusions_counts_only_wrong_predictions():
    table = top_confusions(["A", "A", "B", "C"], ["B", "B", "B", "A"], n=1)
    assert table.to_dict("records") == [{"true": "A", "predicted": "B", "rows": 2}]
