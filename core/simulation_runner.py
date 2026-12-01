"""
simulation_runner.py
====================
Orquestador de la simulación completa.  Recibe SimulationParams (de la GUI o
de la línea de comandos) y retorna SimulationResults con todo lo necesario
para las gráficas.  No conoce nada de PyQt5.

Para el punto de operación (SNR_dB dada) se transmiten los MISMOS bits por
los tres canales, todos con la MISMA varianza σ² = Es/SNR; el ruido de cada
canal proviene de un generador independiente.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.transmitter    import Transmitter
from core.decisor        import Decisor
from core.ber_calculator import BERCalculator, BERCurve, wilson_interval
from channels import CHANNEL_CLASSES
from utils.snr import sigma2_from_snr_db
from utils.constants import (
    CHANNEL_NAMES, RANDOM_SEED, DEFAULT_NUM_SYMBOLS, DEFAULT_SNR_DB,
    DEFAULT_SNR_MIN_DB, DEFAULT_SNR_MAX_DB, DEFAULT_SNR_STEPS,
    DEFAULT_MAX_BITS_PER_POINT, DEFAULT_TARGET_ERRORS, DEFAULT_BATCH_SIZE,
    SYMBOL_ENERGY,
)


@dataclass
class SimulationParams:
    """Parámetros de entrada."""
    snr_db        : float = DEFAULT_SNR_DB           # punto de operación (dB)
    n_symbols     : int   = DEFAULT_NUM_SYMBOLS      # símbolos del punto de operación
    snr_min_db    : float = DEFAULT_SNR_MIN_DB
    snr_max_db    : float = DEFAULT_SNR_MAX_DB
    snr_steps     : int   = DEFAULT_SNR_STEPS
    max_bits      : int   = DEFAULT_MAX_BITS_PER_POINT
    target_errors : int   = DEFAULT_TARGET_ERRORS
    batch_size    : int   = DEFAULT_BATCH_SIZE
    seed          : int   = RANDOM_SEED
    compute_curves: bool  = True                     # False: omite la curva BER simulada (solo punto de operación)


@dataclass
class ChannelResult:
    """Resultados de un canal."""
    name            : str
    sigma2          : float
    param_name      : str            # σ, a o b
    param_value     : float
    received_signal : np.ndarray     # Yn del punto de operación
    bits_tx         : np.ndarray
    bits_rx         : np.ndarray
    n_errors        : int
    ber_sim_point   : float          # BER simulada en el punto de operación
    ber_ci_low      : float
    ber_ci_high     : float
    ber_theory_point: float          # BER teórica en el punto de operación
    ber_theoretical : np.ndarray     # BER teórica en toda la malla de SNR
    curve           : BERCurve | None  # BER simulada en toda la malla de SNR (None si compute_curves=False)


@dataclass
class SimulationResults:
    snr_db       : float = 0.0
    sigma2       : float = 0.0
    es           : float = SYMBOL_ENERGY
    snr_db_array : np.ndarray = field(default_factory=lambda: np.array([]))
    channels     : dict = field(default_factory=dict)   # nombre → ChannelResult


class SimulationRunner:
    """
    Uso:
        results = SimulationRunner().run(SimulationParams(snr_db=3.0))
        results.channels["Gaussiano"].ber_sim_point
    """

    def run(self, params: SimulationParams, progress=None) -> SimulationResults:
        """
        progress : callable(str) opcional para informar el avance.
        """
        ss_main = np.random.SeedSequence(params.seed)
        ss_bits, ss_curves, ss_noise = ss_main.spawn(3)
        noise_seeds  = dict(zip(CHANNEL_NAMES, ss_noise.spawn(len(CHANNEL_NAMES))))
        curve_seeds  = dict(zip(CHANNEL_NAMES, ss_curves.spawn(len(CHANNEL_NAMES))))

        sigma2 = float(sigma2_from_snr_db(params.snr_db))
        snr_db_array = np.linspace(params.snr_min_db, params.snr_max_db,
                                   params.snr_steps)

        # Mismos bits/símbolos para los tres canales en el punto de operación
        bits_tx, symbols_tx = Transmitter(seed=ss_bits).generate_symbols(params.n_symbols)
        decisor = Decisor()

        results = SimulationResults(snr_db=params.snr_db, sigma2=sigma2,
                                    snr_db_array=snr_db_array)

        for name in CHANNEL_NAMES:
            if progress:
                progress(f"Simulando canal {name} ...")

            channel  = CHANNEL_CLASSES[name](sigma2=sigma2, seed=noise_seeds[name])
            received = channel.transmit(symbols_tx)
            bits_rx  = decisor.decide_to_bits(received)
            n_err    = int(np.count_nonzero(bits_tx != bits_rx))
            lo, hi   = wilson_interval(n_err, params.n_symbols)

            curve = None
            if params.compute_curves:
                curve = BERCalculator.compute_ber_curve(
                    name, snr_db_array, params.max_bits, params.target_errors,
                    params.batch_size, seed=curve_seeds[name])

            results.channels[name] = ChannelResult(
                name=name, sigma2=sigma2,
                param_name=channel.param_name, param_value=channel.param_value,
                received_signal=received, bits_tx=bits_tx, bits_rx=bits_rx,
                n_errors=n_err,
                ber_sim_point=BERCalculator.ber_simulated_point(bits_tx, bits_rx),
                ber_ci_low=float(lo), ber_ci_high=float(hi),
                ber_theory_point=float(BERCalculator.ber_theoretical(name, [sigma2])[0]),
                ber_theoretical=BERCalculator.ber_theoretical_snr(name, snr_db_array),
                curve=curve,
            )
        return results
