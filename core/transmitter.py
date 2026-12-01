"""
transmitter.py
==============
Transmisor binario: genera bits equiprobables y los mapea a símbolos reales.

Mapeo:  bit 0 → s1 = −1,   bit 1 → s2 = +1,   P(0) = P(1) = 1/2.

El generador se crea una sola vez (semilla → reproducible) y se consume
de forma continua, de modo que llamadas sucesivas dan bits distintos.
"""

from __future__ import annotations

import numpy as np
from utils.constants import SYMBOL_0, SYMBOL_1, RANDOM_SEED


class Transmitter:
    """
    Parámetros
    ----------
    seed : int | numpy.random.SeedSequence — semilla del generador de bits
    """

    def __init__(self, seed=RANDOM_SEED):
        self._rng = np.random.default_rng(seed)

    def generate_bits(self, n: int) -> np.ndarray:
        """n bits independientes y equiprobables {0, 1} (dtype int8)."""
        return self._rng.integers(low=0, high=2, size=n, dtype=np.int8)

    def map_to_symbols(self, bits: np.ndarray) -> np.ndarray:
        """0 → SYMBOL_0 (−1.0),  1 → SYMBOL_1 (+1.0)."""
        return np.where(np.asarray(bits) == 0, SYMBOL_0, SYMBOL_1).astype(float)

    def generate_symbols(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Genera n bits y sus símbolos: (bits, symbols)."""
        bits = self.generate_bits(n)
        return bits, self.map_to_symbols(bits)
