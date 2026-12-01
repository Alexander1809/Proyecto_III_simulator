"""
main_window.py
==============
Ventana principal del simulador de decisor binario.

  MainWindow ── ControlsPanel (izquierda) + PlotsPanel (derecha)

La simulación corre en un QThread para no congelar la GUI.
"""

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QSplitter, QStatusBar, QMessageBox,
)
from PyQt5.QtCore import Qt, QThread, QObject, pyqtSignal

from gui.controls_panel     import ControlsPanel
from gui.plots_panel        import PlotsPanel
from core.simulation_runner import SimulationRunner, SimulationParams


class SimulationWorker(QObject):
    finished = pyqtSignal(object, object)
    error    = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, params: SimulationParams):
        super().__init__()
        self._params = params

    def run(self):
        try:
            results = SimulationRunner().run(self._params, progress=self.progress.emit)
            self.finished.emit(results, self._params)
        except Exception as exc:                      # noqa: BLE001
            self.error.emit(str(exc))


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Simulador — Decisor Binario en Canales Aditivos")
        self.setMinimumSize(1450, 820)
        self._thread = None
        self._worker = None
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        h_layout = QHBoxLayout(central)
        h_layout.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Horizontal)
        self._controls = ControlsPanel()
        self._controls.setMinimumWidth(410)
        self._controls.setMaximumWidth(460)
        self._controls.simulate_requested.connect(self._on_simulate_requested)
        self._plots = PlotsPanel()

        splitter.addWidget(self._controls)
        splitter.addWidget(self._plots)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        h_layout.addWidget(splitter)

        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._status.showMessage("Listo — Seleccione la SNR y presione Simular")

    def _on_simulate_requested(self, params: SimulationParams):
        self._status.showMessage(
            f"Simulando los tres canales con SNR = {params.snr_db:.2f} dB ...")
        self._thread = QThread()
        self._worker = SimulationWorker(params)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._status.showMessage)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.finished.connect(self._thread.quit)
        self._worker.error.connect(self._thread.quit)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def _on_finished(self, results, params):
        self._plots.update_plots(results, params)
        self._controls.update_metrics(results)
        self._status.showMessage(
            f"✔ SNR = {params.snr_db:.2f} dB  (σ² = {results.sigma2:.4f})")

    def _on_error(self, msg: str):
        QMessageBox.critical(self, "Error en simulación",
                             f"Ocurrió un error:\n\n{msg}")
        self._status.showMessage("Error — revise los parámetros")
        self._controls.reset_button()
