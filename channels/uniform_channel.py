"""
uniform_channel.py
==================
Canal aditivo uniforme:   Zn ~ U(−a, a)

    f_Z(z) = 1/(2a)  para |z| ≤ a, 0 en otro caso
    F_Z(z) = (z + a)/(2a)  para −a ≤ z ≤ a
    Var[Z] = a²/3   →   a = √(3σ²) = σ√3
"""

import math

import numpy as np

from channels.base_channel import AdditiveChannel


class UniformChannel(AdditiveChannel):
    name = "Uniforme"
    param_name = "a"

    def _setup(self) -> None:
        self._a = math.sqrt(3.0 * self._sigma2)

    def _draw(self, size) -> np.ndarray:
        return self._rng.uniform(low=-self._a, high=self._a, size=size)

    def pdf(self, z) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        return np.where(np.abs(z) <= self._a, 1.0 / (2.0 * self._a), 0.0)

    def cdf(self, z) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        return np.clip((z + self._a) / (2.0 * self._a), 0.0, 1.0)

    @property
    def param_value(self) -> float:
        return self._a

    @property
    def a(self) -> float:
        """Semiancho a de U(−a, a)."""
        return self._a
