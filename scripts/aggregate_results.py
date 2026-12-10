"""Compute metrics.json for one run folder.

    python scripts/aggregate_results.py RUN_FOLDER [--information]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from wiser.core.information import DensityExpectation, information
from wiser.core.parameters import ModelParams
from wiser.distributions import Distribution
from wiser.evaluation.aggregation import summarize_run, write_metrics
from wiser.evaluation.metrics import DEFAULT_MIN_SURVIVORS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--information", action="store_true",
                        help="estimate KL_inf of the post-change law (slow)")
    parser.add_argument("--level", type=float, default=0.95)
    parser.add_argument("--min-survivors", type=int, default=DEFAULT_MIN_SURVIVORS)
    args = parser.parse_args()

    benchmark = None
    if args.information:
        instance = yaml.safe_load((args.run / "config.yaml").read_text())["instance"]
        post = Distribution(**instance["post"])
        params = ModelParams(instance["m"], instance["B"], instance["epsilon"])
        benchmark = information(params, DensityExpectation(
            post.pdf, post.support, points=(post.loc, post.loc + post.scale)))
    summary = summarize_run(args.run, benchmark, args.level, args.min_survivors)
    print(write_metrics(args.run, summary))


if __name__ == "__main__":
    main()
