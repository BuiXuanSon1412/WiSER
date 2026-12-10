"""Finite quadrature rules for the mixing measure q on R^L(m, B).

A finite rule is an approximation of the continuous mixture: it keeps ARL
calibration but does not by itself inherit the sharp delay constant.
"""

from .rules import QuadratureRule, boundary_fitted_rule, grid_rule

__all__ = ["QuadratureRule", "boundary_fitted_rule", "grid_rule"]
