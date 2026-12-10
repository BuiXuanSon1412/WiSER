"""Replication runner: paired paths, raw stopping times, isolated run folders.

Writes config.yaml, metadata.json, raw_results.csv, status.json and run.log.
Aggregated metrics belong to the evaluation stage.
"""

from __future__ import annotations

import csv
import json
import logging
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import yaml

from ..distributions.registry import ChangeInstance
from ..methods.base import Detector
from ..utils.environment import environment
from .paths import generate_paths

DetectorFactory = Callable[[float], Detector]  # threshold -> detector
COLUMNS = ("detector", "change_point", "threshold", "path", "status",
           "stopping_time", "censored", "horizon")


@dataclass(frozen=True)
class RunConfig:
    name: str
    thresholds: tuple[float, ...]
    change_points: tuple[int | None, ...]  # None = null paths
    replications: int
    horizon: int
    seed: int
    batch_size: int = 100

    def __post_init__(self) -> None:
        if min(self.replications, self.horizon, self.batch_size) < 1:
            raise ValueError("replications, horizon and batch_size must be positive")
        if not self.thresholds or not self.change_points:
            raise ValueError("need at least one threshold and one change-point")


def run(
    config: RunConfig,
    instance: ChangeInstance,
    detectors: Mapping[str, DetectorFactory],
    output: str | Path = "outputs/experiments",
) -> Path:
    """Run every detector on the same paths. Failures are recorded, not dropped.

    A failing batch is written with status "failed" and empty results; the other
    batches and detectors still run.
    """
    membership = instance.check()
    started = datetime.now(UTC)
    run_id = f"{started:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    folder = Path(output) / config.name / run_id
    folder.mkdir(parents=True, exist_ok=False)

    log = logging.getLogger(f"wiser.run.{run_id}")
    log.setLevel(logging.INFO)
    handler = logging.FileHandler(folder / "run.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)

    resolved = {
        "name": config.name, "thresholds": list(config.thresholds),
        "change_points": list(config.change_points),
        "replications": config.replications, "horizon": config.horizon,
        "seed": config.seed, "batch_size": config.batch_size,
        "instance": {"label": instance.label, "m": instance.params.m,
                     "B": instance.params.B, "epsilon": instance.params.epsilon,
                     "pre": instance.pre.spec(), "post": instance.post.spec()},
        "detectors": list(detectors),
    }
    (folder / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    metadata: dict = {"run_id": run_id, "started": started.isoformat(),
                      "environment": environment(), "membership": membership,
                      "detectors": {}}
    failures: list[dict] = []

    def write_status(state: str) -> None:
        (folder / "status.json").write_text(
            json.dumps({"state": state, "failures": failures}, indent=1))

    def write_metadata() -> None:
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=1))

    write_status("running")
    try:
        with open(folder / "raw_results.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, COLUMNS)
            writer.writeheader()
            for name, factory in detectors.items():
                for threshold in config.thresholds:
                    _run_detector(config, instance, name, factory, threshold,
                                  writer, handle, metadata, failures, log)
                    write_metadata()
    except BaseException:
        write_status("aborted")
        raise
    else:
        write_status("completed_with_failures" if failures else "completed")
    finally:
        write_metadata()
        log.removeHandler(handler)
        handler.close()
    return folder


def _run_detector(config, instance, name, factory, threshold, writer, handle,
                  metadata, failures, log) -> None:
    detector, error = None, None
    try:
        detector = factory(threshold)
    except Exception as exc:  # recorded below for every affected row
        error = repr(exc)
        log.exception("could not build %s at threshold %s", name, threshold)
    entry = metadata["detectors"].setdefault(name, {})
    if detector is not None and hasattr(detector, "metadata"):
        entry[str(threshold)] = {**detector.metadata(), "seconds": 0.0}
    else:
        entry[str(threshold)] = {"seconds": 0.0}

    for change_point in config.change_points:
        for start in range(0, config.replications, config.batch_size):
            ids = range(start, min(start + config.batch_size, config.replications))
            result, batch_error = None, error
            if detector is not None:
                paths = generate_paths(instance.pre, instance.post, change_point,
                                       config.horizon, ids, config.seed)
                try:
                    begin = time.perf_counter()
                    result = detector.run(paths, [threshold])
                    entry[str(threshold)]["seconds"] += time.perf_counter() - begin
                except Exception as exc:
                    batch_error = repr(exc)
                    log.exception("%s failed on paths %s", name, ids)
            if result is None:
                failures.append({
                    "detector": name, "threshold": threshold,
                    "change_point": change_point, "paths": [ids.start, ids.stop],
                    "error": batch_error})
            for row, i in enumerate(ids):
                record = {"detector": name, "change_point": change_point,
                          "threshold": threshold, "path": i,
                          "horizon": config.horizon, "status": "failed"}
                if result is not None:
                    censored = bool(result.censored[row, 0])
                    record.update(
                        status="ok", censored=int(censored),
                        stopping_time=None if censored
                        else int(result.stopping_time[row, 0]))
                writer.writerow(record)
            handle.flush()
        log.info("%s threshold=%s change_point=%s done", name, threshold, change_point)
