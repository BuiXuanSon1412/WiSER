"""Pre/post-change instances loaded from YAML and checked against the classes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..core.parameters import ModelParams
from .families import Distribution


def check_membership(
    dist: Distribution, params: ModelParams, role: str
) -> dict[str, object]:
    """Properties of ``dist`` and whether it lies in P_m ("pre") or Q_m ("post")."""
    if role not in ("pre", "post"):
        raise ValueError("role must be 'pre' or 'post'")
    mean, moment = dist.mean(), dist.abs_moment(params.p)
    in_L = math.isfinite(moment) and moment <= params.B
    mean_ok = math.isfinite(mean) and (
        mean <= params.m if role == "pre" else mean > params.m)
    low, high = dist.support
    return {
        "name": dist.name,
        **dist.spec(),
        "role": role,
        # None marks an unbounded side (keeps the record valid JSON)
        "support": [v if math.isfinite(v) else None for v in (low, high)],
        "mean": mean,
        "abs_moment": moment,
        "infinite_variance": math.isinf(dist.variance()),
        "bounded_density": dist.bounded_density,
        # mass outside [-M, m] makes false alarms certain eventually (I-4)
        "escape_mass": low < -params.M or high > params.m,
        "satisfies_assumptions": bool(in_L and mean_ok),
    }


@dataclass(frozen=True)
class ChangeInstance:
    label: str
    params: ModelParams
    pre: Distribution
    post: Distribution

    def check(self) -> dict[str, dict]:
        """Raise unless pre is in P_m and post is in Q_m."""
        report = {
            "pre": check_membership(self.pre, self.params, "pre"),
            "post": check_membership(self.post, self.params, "post"),
        }
        for role, entry in report.items():
            if not entry["satisfies_assumptions"]:
                raise ValueError(
                    f"{self.label}: {role}-change law {entry['name']} violates the "
                    f"class (mean={entry['mean']:.4g}, "
                    f"moment={entry['abs_moment']:.4g}, m={self.params.m}, "
                    f"B={self.params.B})")
        return report


def load_instances(path: str | Path) -> list[ChangeInstance]:
    """Load and verify every instance of a registry file."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    instances, labels = [], set()
    for entry in data.get("instances") or []:
        if entry["label"] in labels:
            raise ValueError(f"duplicate label {entry['label']!r}")
        labels.add(entry["label"])
        instance = ChangeInstance(
            entry["label"], ModelParams(**entry["params"]),
            Distribution(**entry["pre"]), Distribution(**entry["post"]))
        instance.check()
        instances.append(instance)
    return instances
