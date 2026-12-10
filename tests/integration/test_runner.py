import csv
import json

import numpy as np
import pytest
import yaml

from wiser.core.region import Region, RestrictedRegion
from wiser.distributions import load_instances
from wiser.evaluation.aggregation import summarize_run, write_metrics
from wiser.methods.mixture import MixtureDetector
from wiser.methods.wiser_online import OnlineDetector
from wiser.quadrature import grid_rule
from wiser.simulation.runner import RunConfig, run


def read(folder):
    with open(folder / "raw_results.csv") as handle:
        return list(csv.DictReader(handle))


class Broken(MixtureDetector):
    def step(self, x, active=None):
        raise FloatingPointError("deliberate")


def test_all_detectors_on_paired_paths(tmp_path):
    instance = load_instances("configs/distributions/example.yaml")[0]
    rule = grid_rule(instance.params, 12)
    edge = grid_rule(instance.params, 12, (0.5, 0.2))
    region = Region(instance.params)
    inner = RestrictedRegion(region, 0.05 * region.inradius)
    detectors = {
        "unif": lambda gamma: MixtureDetector(rule),
        "edge": lambda gamma: MixtureDetector(edge),
        "online": lambda gamma: OnlineDetector.for_threshold(inner, gamma),
        "broken": lambda gamma: Broken(rule),
    }
    config = RunConfig("smoke", (50.0,), (None, 20), replications=6, horizon=200,
                       seed=3, batch_size=4)
    folder = run(config, instance, detectors, tmp_path)
    rows = read(folder)
    assert len(rows) == 4 * 2 * 6  # nothing dropped, including failures
    assert all(r["status"] == "failed" and r["stopping_time"] == ""
               for r in rows if r["detector"] == "broken")
    assert all((r["censored"] == "1") == (r["stopping_time"] == "")
               for r in rows if r["status"] == "ok")
    status = json.loads((folder / "status.json").read_text())
    assert status["state"] == "completed_with_failures"
    def reject(token):
        raise ValueError(f"non-standard JSON constant {token}")

    metadata = json.loads((folder / "metadata.json").read_text(),
                          parse_constant=reject)
    assert metadata["detectors"]["online"]["50.0"]["gamma0_source"] == "manuscript"
    assert metadata["membership"]["pre"]["satisfies_assumptions"]
    saved = yaml.safe_load((folder / "config.yaml").read_text())
    assert saved["seed"] == 3 and saved["change_points"] == [None, 20]

    # batching does not change results, and runs never overwrite one another
    again = run(RunConfig("smoke", (50.0,), (None, 20), 6, 200, 3, batch_size=6),
                instance, {"unif": detectors["unif"]}, tmp_path)
    assert again != folder
    np.testing.assert_array_equal(
        [r["stopping_time"] for r in read(again)],
        [r["stopping_time"] for r in rows if r["detector"] == "unif"])

    summary = summarize_run(folder, min_survivors=2)
    assert summary["run_state"] == "completed_with_failures"
    by_name = {r["detector"]: r for r in summary["results"]}
    assert by_name["broken"]["failed_paths"] == 12
    assert by_name["broken"]["null"]["status"] == "no_data"
    unif = by_name["unif"]
    assert unif["null"]["paths"] == 6 and unif["delays"][0]["paths"] == 6
    assert unif["seconds_per_path_step"] > 0
    assert any(p["first"] == "edge" and p["second"] == "unif" for p in summary["paired"])
    write_metrics(folder, summary)
    with pytest.raises(FileExistsError):
        write_metrics(folder, summary)
