"""
laplacian_channel.py
====================
Canal aditivo laplaciano (doble exponencial):   Zn ~ Laplace(0, b)

    f_Z(z) = 1/(2b) · exp(−|z|/b)
    F_Z(z) = ½·exp(z/b)            si z < 0
             1 − ½·exp(−z/b)       si z ≥ 0
    Var[Z] = 2b²   →   b = σ/√2
"""

import math

import numpy as np

from channels.base_channel import AdditiveChannel


class LaplacianChannel(AdditiveChannel):
    name = "Laplaciano"
    param_name = "b"

    def _setup(self) -> None:
        self._b = math.sqrt(self._sigma2 / 2.0)

    def _draw(self, size) -> np.ndarray:
        return self._rng.laplace(loc=0.0, scale=self._b, size=size)

    def pdf(self, z) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        return np.exp(-np.abs(z) / self._b) / (2.0 * self._b)

    def cdf(self, z) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        return np.where(z < 0.0,
                        0.5 * np.exp(np.minimum(z, 0.0) / self._b),
                        1.0 - 0.5 * np.exp(-np.maximum(z, 0.0) / self._b))

    @property
    def param_value(self) -> float:
        return self._b

    @property
    def b(self) -> float:
        """Parámetro de escala b de Laplace(0, b)."""
        return self._b
