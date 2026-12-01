"""
plots_panel.py
==============
Panel de gráficas (lado derecho de la GUI).  Dos gráficas requeridas (RF3):

  Fila superior : curva BER vs SNR (dB) de los TRES canales, teoría y simulación.
  Fila inferior : PDF de Yn antes del decisor (con umbral) para cada canal.
"""

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt5.QtWidgets import QWidget, QVBoxLayout

from plots.ber_curve import plot_ber_all_channels
from plots.pdf_plot  import plot_pdf
from utils.constants import CHANNEL_NAMES


class PlotsPanel(QWidget):
    """Panel con las gráficas RF3 incrustadas en Qt."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        self._fig = Figure(figsize=(13, 9), constrained_layout=True)
        gs = self._fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0])
        self._ax_ber  = self._fig.add_subplot(gs[0, :])
        self._ax_pdfs = {name: self._fig.add_subplot(gs[1, i])
                         for i, name in enumerate(CHANNEL_NAMES)}

        self._ax_ber.text(0.5, 0.5, "Curva BER vs SNR (dB)\n(presione Simular)",
                          ha="center", va="center", transform=self._ax_ber.transAxes,
                          fontsize=10, color="gray")
        self._ax_ber.set_xticks([]); self._ax_ber.set_yticks([])
        for name, ax in self._ax_pdfs.items():
            ax.text(0.5, 0.5, f"PDF de Yn — {name}\n(presione Simular)",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=9, color="gray")
            ax.set_xticks([]); ax.set_yticks([])

        self._canvas  = FigureCanvasQTAgg(self._fig)
        self._toolbar = NavigationToolbar2QT(self._canvas, self)
        layout.addWidget(self._toolbar)
        layout.addWidget(self._canvas)

    def update_plots(self, results, params) -> None:
        """Actualiza las gráficas con los resultados de la simulación."""
        curves = {name: {"theoretical": res.ber_theoretical, "curve": res.curve}
                  for name, res in results.channels.items()}
        plot_ber_all_channels(self._ax_ber, results.snr_db_array, curves,
                              snr_op_db=results.snr_db)

        for i, (name, res) in enumerate(results.channels.items()):
            plot_pdf(self._ax_pdfs[name], res.received_signal, name,
                     res.sigma2, ber_theory=res.ber_theory_point,
                     show_legend=(i == 0))
        self._canvas.draw()
