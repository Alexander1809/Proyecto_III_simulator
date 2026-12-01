"""
snr.py
======
Conversión entre SNR y varianza del ruido.  ÚNICO lugar donde se define la
relación, usada tanto por la simulación como por la teoría:

    SNR      = Es / σ²                 (lineal)
    SNR_dB   = 10·log10(SNR)
    σ²       = Es / 10^(SNR_dB/10)

con Es = E[X²] la energía media por símbolo (utils.constants.SYMBOL_ENERGY).
"""

import numpy as np
from utils.constants import SYMBOL_ENERGY


def db_to_linear(x_db):
    """dB → escala lineal (de potencia)."""
    return 10.0 ** (np.asarray(x_db, dtype=float) / 10.0)


def linear_to_db(x_lin):
    """Escala lineal (de potencia) → dB."""
    return 10.0 * np.log10(np.asarray(x_lin, dtype=float))


def sigma2_from_snr_db(snr_db, es: float = SYMBOL_ENERGY):
    """Varianza del ruido σ² = Es / SNR."""
    return es / db_to_linear(snr_db)


def snr_db_from_sigma2(sigma2, es: float = SYMBOL_ENERGY):
    """SNR en dB para una varianza σ² dada: 10·log10(Es/σ²)."""
    return linear_to_db(es / np.asarray(sigma2, dtype=float))
