"""WiSER-Online (beta = 2/3) on pre-change data only: multiplier, statistic, alarms."""

import numpy as np

from wiser.core.parameters import ModelParams
from wiser.core.region import Region, RestrictedRegion
from wiser.methods.wiser_online import OnlineDetector


def main() -> None:
    region = Region(ModelParams(0.0, 4.0, 0.5))
    x = np.random.default_rng(20261212).normal(-0.2, 0.7, (500, 4000))
    for fraction in (0.003, 0.01, 0.03):
        inner = RestrictedRegion(region, fraction * region.inradius)
        detector = OnlineDetector(inner, 2 / 3)
        detector.reset(len(x))
        alarmed = np.zeros(len(x), dtype=bool)
        for n in range(x.shape[1]):
            statistic = detector.step(x[:, n])
            alarmed |= statistic >= 500.0
            if n + 1 in (500, 1000, 1500, 2000, 3000, 4000):
                print(f"eta_fraction={fraction} n={n + 1} "
                      f"median_R={np.median(statistic):.1f} alarmed={alarmed.mean():.3f} "
                      f"median_lambda={np.round(np.median(detector.lam, axis=0), 5)}",
                      flush=True)


if __name__ == "__main__":
    main()
