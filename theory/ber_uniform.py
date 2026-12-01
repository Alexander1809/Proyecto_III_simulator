"""
ber_uniform.py
==============
Probabilidad de error de bit teórica, canal uniforme (RF1).

Modelo:  Yn = Xn + Zn,  Zn ~ U(−a, a),  a = σ√3,  s1 = −d, s2 = +d (d = 1).

    P(error | s2) = P(Z < −d) = F_Z(−d)
        F_Z(z) = (z + a)/(2a)    para −a ≤ z ≤ a
        a > d :  F_Z(−d) = (a − d)/(2a)
        a ≤ d :  F_Z(−d) = 0        (el ruido nunca alcanza el umbral)

    Por simetría P(error|s1) = P(error|s2), y con símbolos equiprobables:

        Pe = max(0, (a − d)/(2a)) = max(0, ½ − d/(2a))

En función de la SNR = Es/σ² (Es = d²):  d/a = √(SNR/3),
        Pe = ½·(1 − √(SNR/3))   si SNR < 3  (≈ 4.77 dB),    Pe = 0 si SNR ≥ 3.

Pe = 0 es un resultado TEÓRICO exacto (soporte acotado del ruido), no un
artefacto de la simulación.
"""

import numpy as np

from utils.constants import SEMIDISTANCE, SYMBOL_ENERGY
from utils.snr import sigma2_from_snr_db


def ber_uniform_theoretical(sigma2_array, d: float = SEMIDISTANCE) -> np.ndarray:
    """Pe = max(0, (a − d)/(2a)) con a = √(3σ²)."""
    a = np.sqrt(3.0 * np.asarray(sigma2_array, dtype=float))
    return np.where(a > d, (a - d) / (2.0 * a), 0.0)


def ber_uniform_vs_snr_db(snr_db_array, es: float = SYMBOL_ENERGY,
                          d: float = SEMIDISTANCE) -> np.ndarray:
    """Pe en función de la SNR (dB) con σ² = Es/SNR."""
    return ber_uniform_theoretical(sigma2_from_snr_db(snr_db_array, es), d)
