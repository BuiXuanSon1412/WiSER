import json

import numpy as np

from wiser.core.parameters import ModelParams
from wiser.methods.mixture import MixtureDetector
from wiser.quadrature import grid_rule
from wiser.quadrature.diagnostics import summarize


def test_change_point_run_and_record(tmp_path, rng):
    params = ModelParams(0.0, 4.0, 0.5)
    rule = grid_rule(params, 20)
    tau = 40
    x = np.concatenate([rng.normal(-0.2, 0.7, (50, tau - 1)),
                        rng.normal(0.8, 0.7, (50, 600))], axis=1)
    result = MixtureDetector(rule).run(x, [500.0])
    assert not result.censored.any()
    times = result.stopping_time[:, 0]
    assert 0 < np.mean(times[times >= tau] - tau + 1) < 600

    record = {"rule": summarize(rule), "thresholds": result.thresholds.tolist(),
              "stopping_times": times.tolist(), "change_point": tau}
    path = tmp_path / "result.json"
    path.write_text(json.dumps(record))
    assert json.loads(path.read_text()) == json.loads(json.dumps(record))
