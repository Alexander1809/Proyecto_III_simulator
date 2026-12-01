"""
gaussian_channel.py
===================
Canal aditivo gaussiano (AWGN):   Zn ~ N(0, σ²)

    f_Z(z) = 1/√(2πσ²) · exp(−z²/(2σ²))        F_Z(z) = ½·[1 + erf(z/(σ√2))]

Parámetro propio: la desviación estándar σ = √σ².
"""

import math

import numpy as np
from scipy.special import erf as _erf

from channels.base_channel import AdditiveChannel


class GaussianChannel(AdditiveChannel):
    name = "Gaussiano"
    param_name = "σ"

    def _setup(self) -> None:
        self._sigma = math.sqrt(self._sigma2)

    def _draw(self, size) -> np.ndarray:
        return self._rng.normal(loc=0.0, scale=self._sigma, size=size)

    def pdf(self, z) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        return np.exp(-0.5 * (z / self._sigma) ** 2) / (self._sigma * math.sqrt(2.0 * math.pi))

    def cdf(self, z) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        return 0.5 * (1.0 + _erf(z / (self._sigma * math.sqrt(2.0))))

    @property
    def param_value(self) -> float:
        return self._sigma
