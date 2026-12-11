"""Does WiSER-Online learn on one Gaussian instance? (implementation notes, I-25)

Mechanics check on a single post-change law, not a benchmark. tau = 1.
"rate" is the mean of log h of the multiplier in use over steps 1000-3000.
"""

import numpy as np

from wiser.core.dual import dual_log_factor
from wiser.core.information import SampleExpectation, information
from wiser.core.parameters import ModelParams
from wiser.core.region import Region, RestrictedRegion
from wiser.methods.wiser_online import OnlineDetector

SEED, PATHS, STEPS, GAMMA = 20261210, 100, 3000, 500.0


def main() -> None:
    params = ModelParams(0.0, 4.0, 0.5)
    region = Region(params)
    inner = RestrictedRegion(region, 0.01 * region.inradius)
    rng = np.random.default_rng(SEED)
    x = rng.normal(0.8, 0.7, (PATHS, STEPS))
    sample = SampleExpectation(rng.normal(0.8, 0.7, 200_000))
    benchmark = information(params, sample, eta=inner.eta).value
    print(f"eta={inner.eta:.3g} G={inner.gradient_bound:.3g} "
          f"D={inner.diameter_bound:.3g} gamma0={inner.gamma0:.3g} I_eta={benchmark:.4f}")
    print("gamma0     beta    delta      rate     censored median_T  moved")
    for gamma0 in (None, 0.1, 0.5):
        for beta in (2 / 3, 0.99, 0.999):
            for delta in (0.0, None):
                detector = OnlineDetector(inner, beta, gamma0=gamma0, delta=delta)
                detector.reset(PATHS)
                statistic_time = np.full(PATHS, np.inf)
                total = 0.0
                for n in range(STEPS):
                    used = detector.lam.copy()
                    statistic = detector.step(x[:, n])
                    hit = (statistic >= GAMMA) & np.isinf(statistic_time)
                    statistic_time[hit] = n + 1
                    if n >= 1000:
                        total += float(dual_log_factor(
                            x[:, n, None], used[:, None, :], params).mean())
                moved = np.linalg.norm(detector.lam - detector.initial, axis=1).mean()
                censored = int(np.isinf(statistic_time).sum())
                print(f"{detector.gamma0:<10.3g} {beta:<7.4g} {detector.delta:<10.3g} "
                      f"{total / (STEPS - 1000):<8.4f} {censored:<8d} "
                      f"{np.median(statistic_time):<9.0f} {moved:.2g}")


if __name__ == "__main__":
    main()
