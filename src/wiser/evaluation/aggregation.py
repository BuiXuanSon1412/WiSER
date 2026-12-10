"""Turn a run folder's raw stopping times into ``metrics.json``."""

from __future__ import annotations

import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from ..core.information import InformationResult
from . import metrics


def summarize_run(
    folder: str | Path,
    information: InformationResult | None = None,
    level: float = 0.95,
    min_survivors: int = metrics.DEFAULT_MIN_SURVIVORS,
) -> dict:
    """Metrics per detector and threshold. Failed rows are counted, not hidden.

    The threshold is used as gamma in the normalised delay; that is meaningful
    only for detectors calibrated by ARL >= threshold.
    """
    folder = Path(folder)
    config = yaml.safe_load((folder / "config.yaml").read_text())
    state = json.loads((folder / "status.json").read_text())["state"]
    metadata = json.loads((folder / "metadata.json").read_text())
    if information is not None and (information.eta != 0 or not information.converged):
        raise ValueError("the benchmark needs a converged estimate of I_Q (eta=0)")

    cells: dict = defaultdict(list)
    with open(folder / "raw_results.csv") as handle:
        for row in csv.DictReader(handle):
            tau = int(row["change_point"]) if row["change_point"] else None
            cells[row["detector"], float(row["threshold"]), tau].append(row)

    horizon = config["horizon"]
    data: dict = {}  # (detector, threshold, tau) -> (times, censored, path ids)
    failed: dict = defaultdict(int)
    for key, rows in cells.items():
        ok = sorted((r for r in rows if r["status"] == "ok"),
                    key=lambda r: int(r["path"]))
        failed[key] = len(rows) - len(ok)
        censored = np.array([r["censored"] == "1" for r in ok], dtype=bool)
        times = np.array([int(r["stopping_time"] or 0) for r in ok], dtype=np.int64)
        data[key] = (times, censored, [r["path"] for r in ok])

    results = []
    for detector, threshold in sorted({k[:2] for k in data}):
        entry: dict = {"detector": detector, "threshold": threshold,
                       "failed_paths": 0, "null": None, "delays": [], "pollak": None}
        by_tau = {}
        path_steps = 0
        for key in (k for k in data if k[:2] == (detector, threshold)):
            times, censored, _ = data[key]
            entry["failed_paths"] += failed[key]
            path_steps += int(np.where(censored, horizon, times).sum())
            if key[2] is None:
                entry["null"] = metrics.run_length(times, censored, horizon, level)
                entry["null"]["failed_paths"] = failed[key]
            else:
                by_tau[key[2]] = (times, censored)
        for tau, (times, censored) in sorted(by_tau.items()):
            result = metrics.conditional_delay(
                times, censored, horizon, tau, level, min_survivors)
            result["failed_paths"] = failed[detector, threshold, tau]
            if information is not None:
                result["normalised"] = metrics.normalised_delay(
                    result["delay"], threshold, information.value,
                    information.error, level)
            entry["delays"].append(result)
        if by_tau:
            entry["pollak"] = metrics.pollak_delay(
                by_tau, horizon, level, min_survivors)
            if information is not None:
                entry["pollak"]["normalised"] = metrics.normalised_delay(
                    entry["pollak"], threshold, information.value,
                    information.error, level)
        seconds = metadata["detectors"][detector][str(threshold)]["seconds"]
        entry["seconds"] = seconds
        entry["seconds_per_path_step"] = seconds / path_steps if path_steps else None
        results.append(entry)

    paired = []
    for (a, threshold, tau), (b, other, tau_b) in itertools.combinations(sorted(
            k for k in data if k[2] is not None), 2):
        if (threshold, tau) != (other, tau_b) or a == b:
            continue
        t1, c1, p1 = data[a, threshold, tau]
        t2, c2, p2 = data[b, threshold, tau]
        common = sorted(set(p1) & set(p2))
        i1 = [p1.index(p) for p in common]
        i2 = [p2.index(p) for p in common]
        paired.append({
            "first": a, "second": b, "threshold": threshold,
            **metrics.paired_delay_difference(
                (t1[i1], c1[i1]), (t2[i2], c2[i2]), horizon, tau, level,
                min_survivors)})

    return {
        "run_state": state, "level": level, "min_survivors": min_survivors,
        "information": None if information is None else {
            "value": information.value, "error": information.error,
            "method": information.method, "lambda": list(information.lam)},
        "results": results, "paired": paired,
    }


def write_metrics(folder: str | Path, summary: dict) -> Path:
    """Write metrics.json, refusing to overwrite an existing one."""
    path = Path(folder) / "metrics.json"
    with open(path, "x") as handle:
        json.dump(summary, handle, indent=1, allow_nan=False)
    return path
