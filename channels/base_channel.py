"""
base_channel.py
===============
Clase base de los canales aditivos de media cero:

    Yn = Xn + Zn,   Zn independiente de Xn,   E[Zn] = 0,   Var[Zn] = σ²

Cada canal concreto fija SU forma de distribución a partir de la MISMA
varianza σ² (igualdad de varianza ≠ igualdad de distribución).

El generador pseudoaleatorio se crea UNA vez en el constructor y se consume
de forma continua: llamadas sucesivas a transmit() producen ruido distinto
(necesario para simular por lotes) y, aun así, todo es reproducible dado
el parámetro `seed` (int o numpy.random.SeedSequence).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class AdditiveChannel(ABC):
    name: str = ""
    param_name: str = ""          # nombre del parámetro propio de la distribución

    def __init__(self, sigma2: float, seed=42):
        if not np.isfinite(sigma2) or sigma2 <= 0:
            raise ValueError(f"La varianza debe ser positiva, recibido: {sigma2}")
        self._sigma2 = float(sigma2)
        self._rng = np.random.default_rng(seed)
        self._setup()

    # ── a implementar por cada canal ─────────────────────────────────────────
    @abstractmethod
    def _setup(self) -> None:
        """Calcula el parámetro propio (σ, a o b) a partir de σ²."""

    @abstractmethod
    def _draw(self, size) -> np.ndarray:
        """Genera muestras de ruido Z con la forma de la distribución."""

    @abstractmethod
    def pdf(self, z) -> np.ndarray:
        """Densidad teórica f_Z(z)."""

    @abstractmethod
    def cdf(self, z) -> np.ndarray:
        """Función de distribución acumulada teórica F_Z(z)."""

    @property
    @abstractmethod
    def param_value(self) -> float:
        """Valor del parámetro propio (σ, a o b)."""

    # ── API pública común ────────────────────────────────────────────────────
    def transmit(self, symbols: np.ndarray) -> np.ndarray:
        """Yn = Xn + Zn."""
        symbols = np.asarray(symbols, dtype=float)
        return symbols + self._draw(symbols.shape)

    def get_noise_samples(self, n: int) -> np.ndarray:
        """n muestras de ruido puro Zn (para validar el generador)."""
        return self._draw(n)

    @property
    def sigma2(self) -> float:
        return self._sigma2

    @property
    def sigma(self) -> float:
        """Desviación estándar √σ² (NO es el parámetro de escala a o b)."""
        return float(np.sqrt(self._sigma2))
