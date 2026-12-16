"""C16 raw population distortion for the exact finite-D block marginal.

The source is X = R V for four coordinates of sqrt(D) times a uniform unit vector in R^D:
V is uniform on S^3, independent of R, and R^2/D ~ Beta(2, (D-4)/2). Only the radial law
differs from the Gaussian case (R ~ chi_4), so the angular folding, the mixing-angle
breakpoints and the per-ray score intervals of population.py apply unchanged. This module
reuses population.ray and population.Population._chunk verbatim, rebinding only the
module-level radial tail function they call (and _chunk's reference to ray). D=None gives
the Gaussian tails of population.py.

For s = R^2/D, x = min(t^2/D, 1) and m = (D-4)/2:
    Pr(R >= t)         = I^c_x(2, m),
    E[R 1{R >= t}]     = sqrt(D) B(5/2, m)/B(2, m) I^c_x(5/2, m),
where I^c is the regularized upper incomplete beta function (scipy.special.betaincc).
"""
import types
import numpy as np
from scipy.special import betaincc, gammaln
import population


def beta_tails(D):
    m = (D - 4) / 2.0
    scale = np.sqrt(D) * np.exp(gammaln(2.5) + gammaln(m + 2.0) - gammaln(2.0) - gammaln(m + 2.5))

    def tails(t):
        x = np.minimum(t * t / D, 1.0)  # t = inf gives x = 1 and zero tails
        return betaincc(2.0, m, x), scale * betaincc(2.5, m, x)
    return tails


def _rebind(func, **names):
    return types.FunctionType(func.__code__, {**func.__globals__, **names}, func.__name__,
                              func.__defaults__, func.__closure__)


class PopulationD(population.Population):
    """population.Population with the radial law of the exact D-dimensional marginal."""

    def __init__(self, n, D=None, panels=1):
        super().__init__(n, panels)
        self.D = D
        if D is not None:
            if D <= 4:
                raise ValueError('need D > 4')
            ray = _rebind(population.ray, tails=beta_tails(D))
            self._chunk = types.MethodType(_rebind(population.Population._chunk, ray=ray), self)
