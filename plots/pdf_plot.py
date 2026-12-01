"""
pdf_plot.py
===========
RF3.b — Densidad de probabilidad de las muestras Yn = Xn + Zn antes del decisor.

Con Xn ∈ {s1, s2} equiprobables y Zn independiente de Xn:

    f_Y(y) = ½·f_Z(y − s1) + ½·f_Z(y − s2)           (mezcla)

La figura distingue claramente tres objetos:
  · HISTOGRAMA de las muestras simuladas (densidad empírica, barras grises).
  · Componentes TEÓRICAS ½·f(y|s1) y ½·f(y|s2) (líneas discontinuas).
  · PDF TEÓRICA de la mezcla f_Y(y) (línea azul continua = suma de las dos).

Además: umbral de distancia mínima γ = (s1+s2)/2, regiones de decisión
(fondo) y regiones de error en rojo; el área roja total es la BER teórica
Pe = ½·P(Y>γ | s1) + ½·P(Y<γ | s2).
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes

from channels import CHANNEL_CLASSES
from utils.constants import SYMBOL_0, SYMBOL_1, DECISION_THRESHOLD, SEMIDISTANCE


def mixture_pdf(y, channel_name: str, sigma2: float) -> np.ndarray:
    """f_Y(y) = ½ f_Z(y − s1) + ½ f_Z(y − s2)."""
    ch = CHANNEL_CLASSES[channel_name](sigma2)
    y = np.asarray(y, dtype=float)
    return 0.5 * ch.pdf(y - SYMBOL_0) + 0.5 * ch.pdf(y - SYMBOL_1)


def histogram_edges(channel_name: str, sigma2: float, lim: float,
                    nbins: int = 100) -> np.ndarray:
    """Bordes de los bins del histograma de Yn en [-lim, lim].

    Canales gaussiano y laplaciano (densidad continua): rejilla uniforme.
    Canal uniforme: la densidad de Yn es escalonada, con saltos en
    ±(a+A) y ±|a−A| (A = semidistancia). Si un bin cruza un salto, el histograma
    muestra una barra espuria que no corresponde a la PDF. Por eso se retiran
    los bordes de la rejilla situados a menos de medio bin de cada salto y se
    insertan los saltos como bordes: ningún bin cruza una discontinuidad.
    La densidad se normaliza con el ancho real de cada bin (np.diff).
    """
    edges = np.linspace(-lim, lim, nbins + 1)
    if channel_name != "Uniforme":
        return edges
    a = CHANNEL_CLASSES[channel_name](sigma2).a
    A = SEMIDISTANCE
    jumps = np.array([a + A, abs(a - A)])
    jumps = np.unique(np.concatenate([jumps, -jumps]))
    jumps = jumps[(jumps > -lim) & (jumps < lim)]
    half = 0.5 * (edges[1] - edges[0])
    keep = np.ones(edges.size, dtype=bool)
    for j in jumps:
        keep &= np.abs(edges - j) >= half
    keep[0] = keep[-1] = True          # se conservan los extremos ±lim
    return np.unique(np.concatenate([edges[keep], jumps]))


def plot_pdf(ax: Axes, received_signal: np.ndarray, channel_name: str,
             sigma2: float, ber_theory: float | None = None,
             show_legend: bool = True) -> None:
    ax.clear()
    ch  = CHANNEL_CLASSES[channel_name](sigma2)
    thr = DECISION_THRESHOLD

    lim = max(3.0, 1.0 + 5.0 * np.sqrt(sigma2))
    y   = np.linspace(-lim, lim, 4001)
    f_s0 = 0.5 * ch.pdf(y - SYMBOL_0)         # ½ f(y | s1)
    f_s1 = 0.5 * ch.pdf(y - SYMBOL_1)         # ½ f(y | s2)
    f_y  = f_s0 + f_s1                        # f_Y(y)

    # Regiones de decisión (fondo)
    ax.axvspan(-lim, thr, color="orange", alpha=0.07, label="Región: decide s₁ (bit 0)")
    ax.axvspan(thr,  lim, color="green",  alpha=0.07, label="Región: decide s₂ (bit 1)")

    # Histograma empírico normalizado por el TOTAL de muestras (área ≈ 1)
    n = len(received_signal)
    edges = histogram_edges(channel_name, sigma2, lim)
    counts, edges = np.histogram(received_signal, bins=edges)
    dens = counts / (n * np.diff(edges))
    ax.stairs(dens, edges, fill=True, color="#B0BEC5", alpha=0.7,
              label="Histograma de Yn (simulación)")
    ax.stairs(dens, edges, color="#37474F", linewidth=0.6, alpha=0.9)

    # Componentes y mezcla teóricas
    ax.plot(y, f_s0, "--", color="darkorange", linewidth=1.4,
            label="½·f(y | s₁=−1)")
    ax.plot(y, f_s1, "--", color="darkgreen", linewidth=1.4,
            label="½·f(y | s₂=+1)")
    ax.plot(y, f_y, "-", color="#0D47A1", linewidth=2,
            label="f_Y(y) teórica (mezcla)")

    # Regiones de error: cola de cada componente que cruza el umbral
    right = y >= thr
    left  = y <  thr
    ax.fill_between(y[right], 0, f_s0[right], color="red", alpha=0.45,
                    label="Región de error (área = Pe)")
    ax.fill_between(y[left],  0, f_s1[left],  color="red", alpha=0.45)

    # Umbral y símbolos
    ax.axvline(thr, color="red", linewidth=2, linestyle="--",
               label=f"Umbral γ = {thr:g}")
    peak = max(f_y.max(), dens.max())
    ax.set_ylim(0, 1.85 * peak if show_legend else 1.25 * peak)
    for s, txt, col in ((SYMBOL_0, "s₁=−1", "darkorange"),
                        (SYMBOL_1, "s₂=+1", "darkgreen")):
        ax.axvline(s, color=col, linewidth=1, linestyle=":", alpha=0.8)
        ax.text(s, 1.04 * peak, txt, ha="center", va="bottom", fontsize=8, color=col)

    title = f"PDF de Yn antes del decisor — {channel_name}\n(σ² = {sigma2:.3f}"
    if ber_theory is not None:
        title += f",  Pe teórica = {ber_theory:.3e}"
    ax.set_title(title + ")", fontsize=10, fontweight="bold")
    ax.set_xlabel("y", fontsize=9)
    ax.set_ylabel("densidad", fontsize=9)
    ax.set_xlim(-lim, lim)
    ax.grid(True, alpha=0.3)
    if show_legend:
        ax.legend(fontsize=6.5, loc="upper center", ncol=2)
