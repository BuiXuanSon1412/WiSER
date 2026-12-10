"""Small convergence study of the quadrature rules (not a benchmark).

Compares the statistic path and stopping times at several resolutions against a
fine boundary-fitted reference, on paired Gaussian change-point paths.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy

from wiser.core.information import SampleExpectation, information
from wiser.core.parameters import ModelParams
from wiser.methods.mixture import MixtureDetector
from wiser.quadrature import boundary_fitted_rule, grid_rule
from wiser.quadrature.diagnostics import node_rate, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--paths", type=int, default=400)
    parser.add_argument("--output", type=Path, default=Path("outputs/experiments"))
    args = parser.parse_args()

    config = {
        "seed": args.seed, "paths": args.paths, "m": 0.0, "B": 4.0, "epsilon": 0.5,
        "pre": ["normal", -0.2, 0.7], "post": ["normal", 0.8, 0.7],
        "change_point": 50, "horizon": 1500, "thresholds": [100.0, 1000.0, 10000.0],
        "resolutions": [10, 20, 40, 80], "reference_resolution": 48,
        "edge": [0.5, 0.2],
    }
    params = ModelParams(config["m"], config["B"], config["epsilon"])
    rng = np.random.default_rng(args.seed)
    tau, horizon = config["change_point"], config["horizon"]
    paths = np.concatenate(
        [rng.normal(*config["pre"][1:], (args.paths, tau - 1)),
         rng.normal(*config["post"][1:], (args.paths, horizon - tau + 1))], axis=1)

    post = SampleExpectation(rng.normal(*config["post"][1:], 100_000))
    benchmark = information(params, post)
    rows = []
    for name, edge in (("unif", None), ("edge", tuple(config["edge"]))):
        reference = boundary_fitted_rule(params, config["reference_resolution"], edge)
        rules = [("reference", reference)]
        for k in config["resolutions"]:
            rules.append((f"grid{k}", grid_rule(params, k, edge)))
            if k <= 20:
                rules.append((f"fitted{k}", boundary_fitted_rule(params, k, edge)))
        reference_log = reference_delay = None
        for label, rule in rules:
            detector = MixtureDetector(rule)
            start = time.perf_counter()
            result = detector.run(paths, config["thresholds"])
            seconds = time.perf_counter() - start
            # statistic on one post-change window, compared on the log scale
            detector.reset(args.paths)
            for n in range(tau + 99):
                statistic = detector.step(paths[:, n])
            log_statistic = np.log(statistic)
            survived = (result.stopping_time >= tau) | result.censored
            delay = np.where(result.censored, np.nan, result.stopping_time - tau + 1)
            if reference_log is None:
                reference_log, reference_delay = log_statistic, delay
            rows.append({
                "measure": name, "rule": label, **summarize(rule),
                "node_rate": node_rate(rule, post),
                "mean_abs_log_statistic_error":
                    float(np.mean(np.abs(log_statistic - reference_log))),
                "mean_conditional_delay": [
                    float(delay[survived[:, j], j].mean())
                    for j in range(delay.shape[1])],
                "survivors": survived.sum(axis=0).tolist(),
                "censored": result.censored.sum(axis=0).tolist(),
                "mean_paired_delay_difference": [
                    float(np.mean((delay - reference_delay)[survived[:, j], j]))
                    for j in range(delay.shape[1])],
                "run_seconds": seconds,
            })
            print(name, label, len(rule),
                  round(rows[-1]["mean_abs_log_statistic_error"], 4),
                  np.round(rows[-1]["mean_conditional_delay"], 2),
                  round(rows[-1]["node_rate"], 5), flush=True)

    run_dir = args.output / "quadrature_convergence" / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "results.json").write_text(json.dumps({
        "config": config,
        "information": {"value": benchmark.value, "standard_error": benchmark.error,
                        "converged": benchmark.converged},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "system": platform.platform()},
        "rows": rows,
    }, indent=1))
    print("I_Q", benchmark.value, "->", run_dir)


if __name__ == "__main__":
    main()
