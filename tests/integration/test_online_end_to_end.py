import json

import numpy as np

from wiser.core.parameters import ModelParams
from wiser.core.region import Region, RestrictedRegion
from wiser.methods.wiser_online import OnlineDetector


def test_change_point_run_and_record(tmp_path, rng):
    region = Region(ModelParams(0.0, 4.0, 0.5))
    detector = OnlineDetector.for_threshold(
        RestrictedRegion(region, 0.05 * region.inradius), 500.0)
    tau = 40
    x = np.concatenate([rng.normal(-0.2, 0.7, (40, tau - 1)),
                        rng.normal(0.8, 0.7, (40, 1500))], axis=1)
    result = detector.run(x, 500.0)
    # With the manuscript's gamma0 some paths may not cross; they stay marked.
    assert (~result.censored).any()
    assert np.all((result.stopping_time == 0) == result.censored)
    record = {"detector": detector.metadata(), "change_point": tau,
              "stopping_times": result.stopping_time[:, 0].tolist()}
    path = tmp_path / "result.json"
    path.write_text(json.dumps(record))
    assert json.loads(path.read_text())["detector"]["metric"] == "curvature"
