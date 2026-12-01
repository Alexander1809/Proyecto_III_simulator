"""
ber_calculator.py
=================
BER simulada (Monte Carlo adaptativo) y BER teórica para los tres canales,
ambas indexadas por la MISMA SNR (dB) y la MISMA varianza σ² en los tres
canales:  σ² = Es / 10^(SNR_dB/10).

BER simulada:  BER = (nº de bits erróneos) / (nº total de bits transmitidos)

Monte Carlo adaptativo: cada punto termina al alcanzar exactamente
`target_errors` errores o al llegar a `max_bits`. Para la parada por número
de errores se usa un intervalo exacto basado en la distribución binomial
negativa; si se alcanza el máximo de bits, se usa Clopper-Pearson binomial.
Un punto con 0 errores NO significa BER = 0: solo establece una cota superior
para la probabilidad de error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from math import erf, sqrt
from scipy.special import betaincinv

from core.transmitter import Transmitter
from core.decisor import Decisor
from channels import CHANNEL_CLASSES
from theory.ber_gaussian  import ber_gaussian_theoretical
from theory.ber_uniform   import ber_uniform_theoretical
from theory.ber_laplacian import ber_laplacian_theoretical
from utils.snr import sigma2_from_snr_db
from utils.constants import (
    RANDOM_SEED, CONFIDENCE_Z, DEFAULT_MAX_BITS_PER_POINT,
    DEFAULT_TARGET_ERRORS, DEFAULT_BATCH_SIZE,
)

_THEORY = {
    "Gaussiano" : ber_gaussian_theoretical,
    "Uniforme"  : ber_uniform_theoretical,
    "Laplaciano": ber_laplacian_theoretical,
}


def _as_seed_sequence(seed) -> np.random.SeedSequence:
    """int | SeedSequence → SeedSequence."""
    return seed if isinstance(seed, np.random.SeedSequence) \
        else np.random.SeedSequence(seed)


def wilson_interval(k, n, z: float = CONFIDENCE_Z):
    """Intervalo de confianza de Wilson para una proporción k/n (vectorizado)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p = k / n
    z2 = z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return np.maximum(centre - half, 0.0), np.minimum(centre + half, 1.0)


def monte_carlo_interval(k, n, target_errors: int, z: float = CONFIDENCE_Z):
    """IC bilateral 95% coherente con parada secuencial por errores.

    Si k alcanza target_errors, usa el IC exacto para una observación
    binomial negativa (número de bits hasta el target-ésimo error). Si no,
    el experimento terminó en n fijo y usa Clopper-Pearson binomial.
    """
    k_arr, n_arr = np.broadcast_arrays(np.asarray(k, dtype=int), np.asarray(n, dtype=int))
    lo = np.empty(k_arr.shape, dtype=float)
    hi = np.empty(k_arr.shape, dtype=float)
    alpha = 2.0 * (1.0 - 0.5 * (1.0 + erf(z / sqrt(2.0))))
    # Para z=1.96, alpha≈0.05. Se deriva del nivel normal bilateral.
    for idx in np.ndindex(k_arr.shape):
        errors, bits = int(k_arr[idx]), int(n_arr[idx])
        if bits <= 0 or errors < 0 or errors > bits:
            raise ValueError("Se requiere 0 <= errores <= bits y bits > 0")
        if errors >= target_errors:
            # Parada en el target-ésimo error: errores ~ NB(target, p).
            lo[idx] = betaincinv(errors, bits - errors + 1, alpha / 2.0)
            hi[idx] = (1.0 if errors == bits else
                       betaincinv(errors, bits - errors, 1.0 - alpha / 2.0))
        else:
            # Número de bits prefijado: intervalo exacto Clopper-Pearson.
            lo[idx] = 0.0 if errors == 0 else betaincinv(errors, bits - errors + 1, alpha / 2.0)
            hi[idx] = 1.0 if errors == bits else betaincinv(errors + 1, bits - errors, 1.0 - alpha / 2.0)
    return lo, hi


@dataclass
class BERCurve:
    """Resultado de una curva BER simulada para un canal."""
    snr_db   : np.ndarray
    sigma2   : np.ndarray
    ber      : np.ndarray     # errores / bits
    n_errors : np.ndarray
    n_bits   : np.ndarray
    ci_low   : np.ndarray     # IC 95 % exacto (binomial negativa o Clopper-Pearson)
    ci_high  : np.ndarray


class BERCalculator:
    """Calcula BER simulada y teórica para los tres canales."""

    @staticmethod
    def ber_simulated_point(bits_tx: np.ndarray, bits_rx: np.ndarray) -> float:
        """BER = errores / total."""
        bits_tx = np.asarray(bits_tx)
        bits_rx = np.asarray(bits_rx)
        if bits_tx.shape != bits_rx.shape:
            raise ValueError("bits_tx y bits_rx deben tener la misma forma")
        return int(np.count_nonzero(bits_tx != bits_rx)) / bits_tx.size

    @staticmethod
    def ber_theoretical(channel_name: str, sigma2_array) -> np.ndarray:
        """BER teórica del canal para un array de σ²."""
        if channel_name not in _THEORY:
            raise ValueError(f"Canal desconocido: {channel_name}")
        return _THEORY[channel_name](np.asarray(sigma2_array, dtype=float))

    @staticmethod
    def ber_theoretical_snr(channel_name: str, snr_db_array) -> np.ndarray:
        """BER teórica del canal para un array de SNR (dB)."""
        return BERCalculator.ber_theoretical(
            channel_name, sigma2_from_snr_db(snr_db_array))

    @staticmethod
    def simulate_point(channel_name: str, sigma2: float,
                       max_bits: int = DEFAULT_MAX_BITS_PER_POINT,
                       target_errors: int = DEFAULT_TARGET_ERRORS,
                       batch_size: int = DEFAULT_BATCH_SIZE,
                       seed=RANDOM_SEED) -> tuple[int, int]:
        """
        Monte Carlo de UN punto (canal, σ²).  Devuelve (n_errores, n_bits).

        Los generadores de bits y de ruido provienen de dos hijos
        independientes de `seed` (SeedSequence.spawn): no hay correlación
        entre los bits transmitidos y el ruido.
        """
        if channel_name not in CHANNEL_CLASSES:
            raise ValueError(f"Canal desconocido: {channel_name}")
        ss_bits, ss_noise = _as_seed_sequence(seed).spawn(2)

        tx      = Transmitter(seed=ss_bits)
        channel = CHANNEL_CLASSES[channel_name](sigma2=sigma2, seed=ss_noise)
        decisor = Decisor()

        n_err = n_bits = 0
        while n_bits < max_bits and n_err < target_errors:
            n = int(min(batch_size, max_bits - n_bits))
            bits_tx, symbols_tx = tx.generate_symbols(n)
            bits_rx = decisor.decide_to_bits(channel.transmit(symbols_tx))
            error_positions = np.flatnonzero(bits_tx != bits_rx)
            batch_errors = int(error_positions.size)
            remaining = target_errors - n_err
            if batch_errors >= remaining:
                # Cortar exactamente en el error objetivo para que el
                # intervalo binomial negativo corresponda a la regla real.
                n_used = int(error_positions[remaining - 1]) + 1
                n_err = target_errors
                n_bits += n_used
                break
            n_err += batch_errors
            n_bits += n
        return n_err, n_bits

    @staticmethod
    def compute_ber_curve(channel_name: str, snr_db_array,
                          max_bits: int = DEFAULT_MAX_BITS_PER_POINT,
                          target_errors: int = DEFAULT_TARGET_ERRORS,
                          batch_size: int = DEFAULT_BATCH_SIZE,
                          seed=RANDOM_SEED) -> BERCurve:
        """BER simulada para cada SNR (dB); cada punto con semilla propia."""
        snr_db = np.asarray(snr_db_array, dtype=float)
        sigma2 = sigma2_from_snr_db(snr_db)
        children = _as_seed_sequence(seed).spawn(len(snr_db))

        n_errors = np.empty(len(snr_db), dtype=np.int64)
        n_bits   = np.empty(len(snr_db), dtype=np.int64)
        for i, s2 in enumerate(sigma2):
            n_errors[i], n_bits[i] = BERCalculator.simulate_point(
                channel_name, float(s2), max_bits, target_errors,
                batch_size, children[i])

        ber = n_errors / n_bits
        lo, hi = monte_carlo_interval(n_errors, n_bits, target_errors)
        return BERCurve(snr_db, sigma2, ber, n_errors, n_bits, lo, hi)
