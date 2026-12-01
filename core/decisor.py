"""
decisor.py
==========
Decisor binario por DISTANCIA MÍNIMA:

    ŝ = argmin_{s ∈ {s1, s2}} |Yn − s|

Se calculan explícitamente las dos distancias |Yn − s1| y |Yn − s2| y se
elige el símbolo más cercano.  Para dos símbolos reales equiprobables esto
equivale a comparar Yn con el umbral γ = (s1 + s2)/2 = 0, que es además el
decisor ML/MAP cuando f_Z es simétrica y unimodal (gaussiano, laplaciano) y
también lo es (óptimo, aunque no único) en el canal uniforme.

Empate (Yn exactamente en el umbral, probabilidad 0 con ruido continuo):
se decide s2 (bit 1) por convención.
"""

import numpy as np
from utils.constants import SYMBOL_0, SYMBOL_1


class Decisor:
    """
    Parámetros
    ----------
    symbols : (s1, s2) — símbolos del sistema; el umbral se DERIVA de ellos.
    """

    def __init__(self, symbols: tuple = (SYMBOL_0, SYMBOL_1)):
        self._s0, self._s1 = float(symbols[0]), float(symbols[1])

    def _closer_to_s1(self, received: np.ndarray) -> np.ndarray:
        received = np.asarray(received, dtype=float)
        d0 = np.abs(received - self._s0)
        d1 = np.abs(received - self._s1)
        return d1 <= d0          # empate → s2

    def decide(self, received: np.ndarray) -> np.ndarray:
        """Símbolo decidido {s1, s2} (float)."""
        return np.where(self._closer_to_s1(received), self._s1, self._s0)

    def decide_to_bits(self, received: np.ndarray) -> np.ndarray:
        """Bit decidido {0, 1} (int8)."""
        return self._closer_to_s1(received).astype(np.int8)

    @property
    def threshold(self) -> float:
        """Umbral de distancia mínima (s1 + s2)/2."""
        return (self._s0 + self._s1) / 2.0
