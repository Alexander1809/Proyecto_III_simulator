"""
ber_gaussian.py
===============
Probabilidad de error de bit teórica, canal gaussiano (RF1).

Modelo:  Yn = Xn + Zn,  Zn ~ N(0, σ²),  s1 = −d, s2 = +d (d = 1),  P(s1) = P(s2) = 1/2.

Decisor de distancia mínima:  decide s2 si Y > γ = (s1+s2)/2 = 0, si no s1.
(Con símbolos equiprobables coincide con el decisor ML/MAP.)

    P(error | s2) = P(s2 + Z < 0) = P(Z < −d) = Φ(−d/σ) = Q(d/σ)
    P(error | s1) = P(s1 + Z > 0) = P(Z >  d) = Q(d/σ)        (simetría de f_Z)

    Pe = ½·P(error|s1) + ½·P(error|s2) = Q(d/σ)

BER = Pe de símbolo porque cada símbolo transporta exactamente 1 bit.

En función de la SNR = Es/σ² con Es = d²:      Pe = Q(√SNR)
(equivale a Q(√(2·Eb/N0)) porque σ² = N0/2 y Eb = Es.)
"""

import math

import numpy as np
from scipy.special import erfc as _erfc

from utils.constants import SEMIDISTANCE, SYMBOL_ENERGY
from utils.snr import sigma2_from_snr_db


def q_function(x) -> np.ndarray:
    """Q(x) = ½·erfc(x/√2), vectorizada."""
    return 0.5 * _erfc(np.asarray(x, dtype=float) / math.sqrt(2.0))


def ber_gaussian_theoretical(sigma2_array, d: float = SEMIDISTANCE) -> np.ndarray:
    """Pe = Q(d/σ) para un array de varianzas σ² > 0."""
    sigma = np.sqrt(np.asarray(sigma2_array, dtype=float))
    return q_function(d / sigma)


def ber_gaussian_vs_snr_db(snr_db_array, es: float = SYMBOL_ENERGY,
                           d: float = SEMIDISTANCE) -> np.ndarray:
    """Pe en función de la SNR (dB) con σ² = Es/SNR."""
    return ber_gaussian_theoretical(sigma2_from_snr_db(snr_db_array, es), d)
