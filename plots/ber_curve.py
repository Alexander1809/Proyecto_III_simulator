"""
ber_curve.py
============
RF3.a — Curva BER vs SNR (simulada y teórica).

Eje X : SNR = Es/σ² en dB  (Es = E[X²] = 1; misma σ² en los tres canales)
Eje Y : BER en escala logarítmica

  · Línea continua    → BER teórica (RF1)
  · Puntos con barras → BER simulada con intervalo de confianza al 95 %
  · Triángulo ▽ hueco → 0 errores observados: NO es BER = 0, sino la cota
                        superior (95 %) Pe < límite superior IC 95 % de ese punto

La BER aumenta cuando la SNR disminuye (más ruido).
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes

from core.ber_calculator import BERCalculator
from utils.constants import SEMIDISTANCE, SYMBOL_ENERGY

COLORS = {
    "Gaussiano" : "#1565C0",
    "Uniforme"  : "#2E7D32",
    "Laplaciano": "#C62828",
}
MARKERS = {"Gaussiano": "o", "Uniforme": "s", "Laplaciano": "D"}


def uniform_zero_ber_snr_db() -> float:
    """SNR (dB) a partir de la cual la BER teórica del canal uniforme es 0 (a ≤ d)."""
    return float(10.0 * np.log10(3.0 * SYMBOL_ENERGY / SEMIDISTANCE ** 2))


def plot_ber_all_channels(ax: Axes, snr_db_array: np.ndarray, curves: dict,
                          snr_op_db: float | None = None) -> None:
    """
    Dibuja las curvas BER de uno o más canales con la misma varianza σ² en
    cada SNR.

    curves : {canal: {"curve": BERCurve, ...}}  (la clave "theoretical" se admite
             por compatibilidad, pero la teoría se evalúa en una malla fina)
    """
    ax.clear()
    snr = np.asarray(snr_db_array, dtype=float)
    snr_fine = np.linspace(snr[0], snr[-1], 1000)   # la teoría se dibuja con malla fina
    if "Uniforme" in curves:                        # malla densa al acercarse al umbral Pe = 0
        x0 = uniform_zero_ber_snr_db()
        if snr[0] < x0 <= snr[-1]:
            near = x0 - np.logspace(-9, -2, 80)
            snr_fine = np.unique(np.concatenate([snr_fine, near[near > snr[0]]]))
    positives = []

    for channel, data in curves.items():
        col = COLORS.get(channel, "#555555")
        mk  = MARKERS.get(channel, "o")
        c   = data["curve"]

        # Teoría (RF1) sobre malla fina; donde Pe = 0 exacto no hay curva en escala log
        th  = BERCalculator.ber_theoretical_snr(channel, snr_fine)
        pos = th > 0
        ax.semilogy(snr_fine[pos], th[pos], "-", color=col, linewidth=2,
                    label=f"{channel} — teórica")

        has_err = c.n_errors > 0
        if has_err.any():
            yerr = np.vstack([c.ber[has_err] - c.ci_low[has_err],
                              c.ci_high[has_err] - c.ber[has_err]])
            ax.errorbar(snr[has_err], c.ber[has_err], yerr=yerr, fmt=mk,
                        color=col, markersize=4, capsize=2, linewidth=1,
                        alpha=0.85, label=f"{channel} — simulada (IC 95 %)")
            positives.extend(c.ber[has_err])
        zero = ~has_err
        if zero.any():
            ax.plot(snr[zero], c.ci_high[zero], "v", color=col, mfc="none",
                    markersize=6, linestyle="none",
                    label=f"{channel} — 0 errores (cota 95 %)")
            positives.extend(c.ci_high[zero])

    if "Uniforme" in curves:
        x0 = uniform_zero_ber_snr_db()
        ax.axvline(x0, color=COLORS["Uniforme"], linestyle=":", linewidth=1.2,
                   alpha=0.8)
        ax.text(x0, 0.5, f" Uniforme: Pe = 0\n para SNR ≥ {x0:.2f} dB",
                color=COLORS["Uniforme"], fontsize=7, va="top", ha="left")

    if snr_op_db is not None:
        ax.axvline(snr_op_db, color="gray", linestyle="--", linewidth=1.2,
                   alpha=0.8, label=f"SNR operación = {snr_op_db:.1f} dB")

    title = ("Curva BER vs SNR — Canal " + next(iter(curves))
             if len(curves) == 1 else "BER vs SNR — Tres canales aditivos (misma σ²)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("SNR = Es/σ²  [dB]   (Es = 1)", fontsize=9)
    ax.set_ylabel("BER", fontsize=9)
    ax.set_xlim(snr[0], snr[-1])
    if positives:
        ax.set_ylim(max(min(positives) / 3.0, 1e-9), 1.0)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc="upper right")


def plot_ber_curve(ax: Axes, snr_db_array: np.ndarray, ber_theoretical: np.ndarray,
                   curve, channel_name: str, snr_op_db: float | None = None) -> None:
    """Curva BER de un solo canal (misma convención que plot_ber_all_channels)."""
    plot_ber_all_channels(
        ax, snr_db_array,
        {channel_name: {"theoretical": ber_theoretical, "curve": curve}},
        snr_op_db)
