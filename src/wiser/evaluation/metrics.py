"""Estimators for run length and detection delay with right-censored paths.

Every path is observed for the same horizon H, so a censored path means T > H.
Hence E[min(T, H)] is estimable without assumptions and bounds E[T] from below;
E[T] itself is not identified when any path is censored. No estimator drops a
censored path or counts it as having stopped at H.

``stopping_time`` is 1-based; its value is ignored where ``censored`` is true.
All intervals are two-sided at ``level``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

DEFAULT_MIN_SURVIVORS = 30


def mean_interval(values: ArrayLike, level: float = 0.95) -> dict:
    """Sample mean with a Student-t interval (approximate for skewed data)."""
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return {"value": None, "interval": None, "standard_error": None, "n": 0}
    value = float(x.mean())
    if x.size < 2:
        return {"value": value, "interval": None, "standard_error": None, "n": 1}
    se = float(x.std(ddof=1) / math.sqrt(x.size))
    half = float(stats.t.ppf(0.5 + level / 2, x.size - 1)) * se
    return {"value": value, "interval": [value - half, value + half],
            "standard_error": se, "n": int(x.size)}


def proportion_interval(successes: int, n: int, level: float = 0.95) -> dict:
    """Binomial proportion with the exact Clopper-Pearson interval."""
    if n == 0:
        return {"value": None, "interval": None, "successes": 0, "n": 0}
    ci = stats.binomtest(successes, n).proportion_ci(level, method="exact")
    return {"value": successes / n, "interval": [ci.low, ci.high],
            "successes": successes, "n": n}


def _prepare(
    stopping_time: ArrayLike, censored: ArrayLike, horizon: int
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    cens = np.asarray(censored, dtype=bool)
    times = np.where(cens, horizon, np.asarray(stopping_time)).astype(np.int64)
    if times.shape != cens.shape or times.ndim != 1:
        raise ValueError("stopping_time and censored must be 1-D and equally long")
    if np.any((times < 1) | (times > horizon)):
        raise ValueError("detected stopping times must lie in [1, horizon]")
    return times, cens


def run_length(
    stopping_time: ArrayLike, censored: ArrayLike, horizon: int, level: float = 0.95
) -> dict:
    """Run length on null (no-change) paths.

    ``arl`` is filled only when nothing is censored. ``constant_hazard`` assumes
    a geometric run length; that assumption is NOT verified and is not implied
    by any result in the manuscript.
    """
    times, cens = _prepare(stopping_time, censored, horizon)
    n, detected = int(times.size), int(np.sum(~cens))
    restricted = mean_interval(times, level)  # times holds min(T, H)
    total = float(times.sum())
    tail = (1 - level) / 2
    hazard = {
        "assumes": "geometric run length (constant hazard)",
        "value": total / detected if detected else None,
        "interval": None if n == 0 else [
            2 * total / float(stats.chi2.ppf(1 - tail, 2 * detected + 2)),
            2 * total / float(stats.chi2.ppf(tail, 2 * detected)) if detected else None,
        ],
    }
    complete = detected == n and n > 0
    return {
        "paths": n, "detected": detected, "censored": n - detected, "horizon": horizon,
        "status": "no_data" if n == 0 else "ok" if complete else "censored",
        "arl": restricted if complete else None,
        "restricted_mean": restricted,  # E[min(T, H)] <= ARL
        "survival_beyond_horizon": proportion_interval(n - detected, n, level),
        "constant_hazard": hazard,
    }


def false_alarm_probability(
    stopping_time: ArrayLike,
    censored: ArrayLike,
    horizon: int,
    within: int,
    level: float = 0.95,
) -> dict:
    """P(T <= within) on null paths; says nothing about eventual crossing."""
    if not 1 <= within <= horizon:
        raise ValueError("within must lie in [1, horizon]")
    times, cens = _prepare(stopping_time, censored, horizon)
    hits = int(np.sum(~cens & (times <= within)))
    return {"within": within, **proportion_interval(hits, int(times.size), level)}


def conditional_delay(
    stopping_time: ArrayLike,
    censored: ArrayLike,
    horizon: int,
    change_point: int,
    level: float = 0.95,
    min_survivors: int = DEFAULT_MIN_SURVIVORS,
) -> dict:
    """E[T - tau + 1 | T >= tau] from paths with change-point tau.

    ``delay`` is filled only if at least ``min_survivors`` paths survive and none
    of them is censored. ``restricted_delay`` = E[min(D, H-tau+1) | T >= tau] is
    a lower bound for it. ``all_paths_restricted`` is the unconditional mean of
    min((T-tau+1)^+, H-tau+1), a different quantity.
    """
    if not 1 <= change_point <= horizon:
        raise ValueError("change_point must lie in [1, horizon]")
    if min_survivors < 2:
        raise ValueError("min_survivors must be at least 2")
    times, cens = _prepare(stopping_time, censored, horizon)
    alive = cens | (times >= change_point)
    delays = np.maximum(times - change_point + 1, 0)
    delays = np.where(cens, horizon - change_point + 1, delays)
    n, survivors = int(times.size), int(alive.sum())
    still_censored = int(np.sum(cens))
    restricted = mean_interval(delays[alive], level)
    if survivors < min_survivors:
        status = "insufficient_survivors"
    elif still_censored:
        status = "censored"
    else:
        status = "ok"
    return {
        "change_point": change_point, "horizon": horizon, "status": status,
        "paths": n, "survivors": survivors, "pre_change_alarms": n - survivors,
        "detected_after_change": survivors - still_censored,
        "censored": still_censored, "min_survivors": min_survivors,
        "delay": restricted if status == "ok" else None,
        "restricted_delay": restricted,
        "all_paths_restricted": mean_interval(np.where(alive, delays, 0), level),
        "survival_probability": proportion_interval(survivors, n, level),
    }


def pollak_delay(
    stopping_times: Mapping[int, tuple[ArrayLike, ArrayLike]],
    horizon: int,
    level: float = 0.95,
    min_survivors: int = DEFAULT_MIN_SURVIVORS,
) -> dict:
    """max over the TESTED change-points of the conditional delay.

    This underestimates the supremum over all tau in C_Q(T). The interval is
    simultaneous (Bonferroni): [max of lower ends, max of upper ends].
    ``value`` is None unless every tested change-point has a usable estimate.
    """
    if not stopping_times:
        raise ValueError("need at least one change-point")
    adjusted = 1 - (1 - level) / len(stopping_times)
    per_tau = {
        tau: conditional_delay(t, c, horizon, tau, adjusted, min_survivors)
        for tau, (t, c) in stopping_times.items()
    }
    unusable = [tau for tau, r in per_tau.items() if r["status"] != "ok"]
    result: dict = {"change_points": sorted(per_tau), "unusable": sorted(unusable),
                    "status": "incomplete" if unusable else "ok",
                    "value": None, "interval": None, "attained_at": None,
                    "standard_error": None}
    if not unusable:
        worst = max(per_tau, key=lambda tau: per_tau[tau]["delay"]["value"])
        result.update(
            value=per_tau[worst]["delay"]["value"], attained_at=worst,
            standard_error=per_tau[worst]["delay"]["standard_error"],
            interval=[max(r["delay"]["interval"][i] for r in per_tau.values())
                      for i in (0, 1)])
    return result


def normalised_delay(
    delay: Mapping | None,
    gamma: float,
    information: float,
    information_error: float = 0.0,
    level: float = 0.95,
) -> dict:
    """delay / (log(gamma) / I), I = KL_inf^L(Q, m).

    The interval is a delta-method normal approximation combining the standard
    errors of the delay and of I, treated as independent.
    """
    if gamma <= 1:
        raise ValueError("normalised delay needs gamma > 1")
    if information_error < 0:
        raise ValueError("information_error must be nonnegative")
    base = {"gamma": gamma, "information": information,
            "information_error": information_error,
            "value": None, "interval": None}
    if not information > 0:
        return {**base, "status": "information_not_positive"}
    if delay is None or delay.get("value") is None:
        return {**base, "status": "no_delay_estimate"}
    scale = information / math.log(gamma)
    value = delay["value"] * scale
    z = float(stats.norm.ppf(0.5 + level / 2))
    status = "ok"
    if information <= z * information_error:
        status = "information_indistinguishable_from_zero"
    interval = None
    if delay.get("standard_error") is not None:
        se = math.hypot(scale * delay["standard_error"],
                        delay["value"] * information_error / math.log(gamma))
        interval = [value - z * se, value + z * se]
    return {**base, "status": status, "value": value, "interval": interval}


def paired_delay_difference(
    first: tuple[ArrayLike, ArrayLike],
    second: tuple[ArrayLike, ArrayLike],
    horizon: int,
    change_point: int,
    level: float = 0.95,
    min_survivors: int = DEFAULT_MIN_SURVIVORS,
) -> dict:
    """Mean delay difference (first - second) on the same paths.

    Uses paths where BOTH detectors survive to tau. That conditioning differs
    from each detector's own criterion, so this is not C_Q(first) - C_Q(second).
    """
    t1, c1 = _prepare(*first, horizon)
    t2, c2 = _prepare(*second, horizon)
    if t1.shape != t2.shape:
        raise ValueError("paired comparison needs the same paths")
    both = (c1 | (t1 >= change_point)) & (c2 | (t2 >= change_point))
    limit = horizon - change_point + 1
    d1 = np.where(c1, limit, t1 - change_point + 1)[both]
    d2 = np.where(c2, limit, t2 - change_point + 1)[both]
    censored = int(np.sum((c1 | c2)[both]))
    restricted = mean_interval(d1 - d2, level)
    if int(both.sum()) < min_survivors:
        status = "insufficient_survivors"
    elif censored:
        status = "censored"
    else:
        status = "ok"
    return {"change_point": change_point, "status": status,
            "paths": int(t1.size), "jointly_surviving": int(both.sum()),
            "censored": censored,
            "difference": restricted if status == "ok" else None,
            "restricted_difference": restricted}
