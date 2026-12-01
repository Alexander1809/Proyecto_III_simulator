"""
ber_laplacian.py
================
Probabilidad de error de bit teórica, canal laplaciano (RF1).

Modelo:  Yn = Xn + Zn,  Zn ~ Laplace(0, b),  b = σ/√2,  s1 = −d, s2 = +d (d = 1).

    f_Z(z) = 1/(2b)·exp(−|z|/b)

    P(error | s2) = P(Z < −d) = ∫_{−∞}^{−d} 1/(2b)·exp(z/b) dz = ½·exp(−d/b)

    Por simetría P(error|s1) = P(error|s2), y con símbolos equiprobables:

        Pe = ½·exp(−d/b) = ½·exp(−√2·d/σ)

En función de la SNR = Es/σ² (Es = d²):   Pe = ½·exp(−√(2·SNR)).
"""

import numpy as np

from utils.constants import SEMIDISTANCE, SYMBOL_ENERGY
from utils.snr import sigma2_from_snr_db


def ber_laplacian_theoretical(sigma2_array, d: float = SEMIDISTANCE) -> np.ndarray:
    """Pe = ½·exp(−√2·d/σ)."""
    sigma = np.sqrt(np.asarray(sigma2_array, dtype=float))
    return 0.5 * np.exp(-np.sqrt(2.0) * d / sigma)


def ber_laplacian_vs_snr_db(snr_db_array, es: float = SYMBOL_ENERGY,
                            d: float = SEMIDISTANCE) -> np.ndarray:
    """Pe en función de la SNR (dB) con σ² = Es/SNR."""
    return ber_laplacian_theoretical(sigma2_from_snr_db(snr_db_array, es), d)
