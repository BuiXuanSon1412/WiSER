"""WiSER-Online after a late change-point, for one eta (not a benchmark).

Pre-change N(-0.2, 0.7^2), post-change N(0.8, 0.7^2). Delay is over paths with no
false alarm before tau. All tau share the post-change draws and a pre-change
prefix. "fixed" holds the multiplier at the optimum over R_eta for the post law.
"""

import argparse

import numpy as np

from wiser.core.dual import dual_factor
from wiser.core.information import SampleExpectation, information
from wiser.core.parameters import ModelParams
from wiser.core.region import Region, RestrictedRegion
from wiser.evaluation.metrics import conditional_delay
from wiser.methods.wiser_online import OnlineDetector

PATHS, AFTER, GAMMA = 2000, 3000, 500.0
TAUS = (1, 100, 500, 1000, 1500, 2000, 4000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eta-fraction", type=float, default=0.01, help="x inradius")
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()

    params = ModelParams(0.0, 4.0, 0.5)
    region = Region(params)
    inner = RestrictedRegion(region, args.eta_fraction * region.inradius)
    pre_seed, post_seed, info_seed = np.random.SeedSequence(args.seed).spawn(3)
    pre = np.random.default_rng(pre_seed).normal(-0.2, 0.7, (PATHS, max(TAUS) - 1))
    post = np.random.default_rng(post_seed).normal(0.8, 0.7, (PATHS, AFTER))
    sample = np.random.default_rng(info_seed).normal(0.8, 0.7, 200_000)
    best = information(params, SampleExpectation(sample), eta=inner.eta)
    fixed = inner.project(np.asarray(best.lam))
    probe = OnlineDetector(inner, 2 / 3)
    print(f"eta={inner.eta:.3g} I_eta={best.value:.4f} optimum={np.round(fixed, 4)} "
          f"delta(beta=0.667)={probe.delta:.3g}", flush=True)

    for tau in TAUS:
        x = np.concatenate([pre[:, : tau - 1], post], axis=1)
        horizon = x.shape[1]
        for name, beta in (("beta=0.667", 2 / 3), ("beta=0.999", 0.999), ("fixed", None)):
            if beta is not None:
                detector = OnlineDetector(inner, beta)
                detector.reset(PATHS)
            time = np.zeros(PATHS, dtype=int)
            statistic = np.zeros(PATHS)
            at_tau = np.tile(fixed if beta is None else detector.initial, (PATHS, 1))
            for n in range(horizon):
                active = time == 0
                if not active.any():
                    break
                if beta is None:
                    h = dual_factor(x[active, n], fixed, params)
                    statistic[active] = (1 + statistic[active]) * h
                    current = statistic
                else:
                    if n == tau - 1:
                        at_tau = detector.lam.copy()
                    current = detector.step(x[:, n], active)
                time[active & (current >= GAMMA)] = n + 1
            censored = time == 0
            result = conditional_delay(
                np.where(censored, horizon, time), censored, horizon, tau, 0.95)
            survivors = censored | (time >= tau)
            estimate = result["delay"] or result["restricted_delay"]
            if estimate is None:
                print(f"tau={tau:<5d} {name:<11s} survivors={survivors.sum()} "
                      f"status={result['status']}", flush=True)
                continue
            lam = np.median(at_tau[survivors], axis=0)
            print(f"tau={tau:<5d} {name:<11s} survivors={survivors.sum():<5d} "
                  f"censored={censored.sum():<4d} status={result['status']} "
                  f"delay={estimate['value']:.1f} se={estimate['standard_error']:.2f} "
                  f"median_lambda_at_tau={np.round(lam, 5)}", flush=True)


if __name__ == "__main__":
    main()
