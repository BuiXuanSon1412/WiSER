import math

import numpy as np
import pytest

from wiser.evaluation import metrics as M

NO = False


def test_run_length_without_censoring():
    r = M.run_length([2, 4, 6], [NO] * 3, horizon=10)
    assert r["status"] == "ok" and r["arl"]["value"] == 4
    half = 4.302652729911275 * 2 / math.sqrt(3)
    assert r["arl"]["interval"] == pytest.approx([4 - half, 4 + half])


def test_censored_paths_are_kept_and_arl_is_withheld():
    r = M.run_length([2, 4, 0], [NO, NO, True], horizon=10)
    assert (r["paths"], r["detected"], r["censored"]) == (3, 2, 1)
    assert r["arl"] is None and r["status"] == "censored"
    assert r["restricted_mean"]["value"] == pytest.approx(16 / 3)
    assert r["constant_hazard"]["value"] == 8  # total exposure / detections
    none = M.run_length([0, 0], [True, True], horizon=5)
    assert none["constant_hazard"]["value"] is None
    assert none["constant_hazard"]["interval"][1] is None


def test_conditional_delay_counts_and_values():
    # tau=5: one pre-change alarm, two detections, one censored survivor
    r = M.conditional_delay([3, 5, 8, 0], [NO, NO, NO, True], 20, 5, min_survivors=2)
    assert (r["paths"], r["survivors"], r["pre_change_alarms"],
            r["detected_after_change"], r["censored"]) == (4, 3, 1, 2, 1)
    assert r["status"] == "censored" and r["delay"] is None
    assert r["restricted_delay"]["value"] == pytest.approx((1 + 4 + 16) / 3)
    assert r["all_paths_restricted"]["value"] == pytest.approx(21 / 4)
    ok = M.conditional_delay([3, 5, 8], [NO] * 3, 20, 5, min_survivors=2)
    assert ok["status"] == "ok" and ok["delay"]["value"] == 2.5


def test_insufficient_and_zero_survivors():
    r = M.conditional_delay([3, 9], [NO, NO], 20, 5)
    assert r["status"] == "insufficient_survivors" and r["delay"] is None
    empty = M.conditional_delay([1, 2], [NO, NO], 20, 5)
    assert empty["survivors"] == 0 and empty["restricted_delay"]["value"] is None
    with pytest.raises(ValueError):
        M.conditional_delay([3], [NO], 20, 21)
    with pytest.raises(ValueError):
        M.conditional_delay([21], [NO], 20, 5)


def test_pollak_is_the_largest_tested_delay_and_flags_gaps():
    data = {1: (np.full(40, 3), np.zeros(40, bool)),
            5: (np.r_[np.full(20, 6), np.full(20, 14)], np.zeros(40, bool))}
    r = M.pollak_delay(data, horizon=50)
    assert r["value"] == 6 and r["attained_at"] == 5
    assert r["interval"][0] <= 6 <= r["interval"][1]
    data[30] = (np.full(40, 3), np.zeros(40, bool))
    gap = M.pollak_delay(data, horizon=50)
    assert gap["value"] is None and gap["unusable"] == [30]


def test_normalised_delay():
    delay = {"value": 50.0, "standard_error": 2.0}
    r = M.normalised_delay(delay, gamma=math.e**10, information=0.2)
    assert r["value"] == pytest.approx(1.0)
    assert r["interval"] == pytest.approx([1 - 1.959964 * 0.04, 1 + 1.959964 * 0.04])
    wider = M.normalised_delay(delay, math.e**10, 0.2, information_error=0.01)
    assert wider["interval"][1] > r["interval"][1]
    assert M.normalised_delay(delay, 10, 0.0)["value"] is None
    assert M.normalised_delay(None, 10, 0.1)["status"] == "no_delay_estimate"
    assert (M.normalised_delay(delay, 10, 0.01, 0.1)["status"]
            == "information_indistinguishable_from_zero")
    with pytest.raises(ValueError):
        M.normalised_delay(delay, 1.0, 0.1)


def test_paired_difference():
    a = ([7, 8, 2], [NO] * 3)
    b = ([6, 6, 9], [NO] * 3)
    r = M.paired_delay_difference(a, b, 20, 5, min_survivors=2)
    assert r["jointly_surviving"] == 2 and r["difference"]["value"] == 1.5


def test_interval_coverage_on_censored_geometric_run_lengths(rng):
    """Repeated sampling: the intervals cover their targets near the nominal rate."""
    p, horizon, n, trials = 0.02, 100, 200, 400
    restricted_truth = (1 - (1 - p) ** horizon) / p
    hits = {"restricted": 0, "hazard": 0}
    for _ in range(trials):
        t = rng.geometric(p, n)
        cens = t > horizon
        r = M.run_length(np.where(cens, 0, t), cens, horizon)
        low, high = r["restricted_mean"]["interval"]
        hits["restricted"] += low <= restricted_truth <= high
        low, high = r["constant_hazard"]["interval"]
        hits["hazard"] += low <= 1 / p <= high
    assert 0.91 <= hits["restricted"] / trials <= 0.99
    assert 0.91 <= hits["hazard"] / trials <= 0.99


def test_false_alarm_probability():
    r = M.false_alarm_probability([3, 7, 0], [NO, NO, True], horizon=10, within=5)
    assert r["successes"] == 1 and r["n"] == 3
