"""
controls_panel.py
=================
Panel de controles (lado izquierdo de la GUI).

Controles:
  - SNR del punto de operación (dB)  →  σ² = Es/SNR (igual en los 3 canales)
  - Número de símbolos del punto de operación (histograma de Yn)
  - Barrido de SNR de la curva BER y bits máximos por punto
  - Botón Simular y tabla de métricas de los tres canales
"""

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QGroupBox,
    QLabel, QDoubleSpinBox, QSpinBox, QPushButton, QFrame, QMessageBox,
    QTableWidget, QTableWidgetItem, QHeaderView,
)
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont

from utils.constants import (
    DEFAULT_SNR_DB, DEFAULT_SNR_MIN_DB, DEFAULT_SNR_MAX_DB, DEFAULT_SNR_STEPS,
    DEFAULT_NUM_SYMBOLS, DEFAULT_MAX_BITS_PER_POINT, RANDOM_SEED,
)
from utils.snr import sigma2_from_snr_db
from utils.validators import (
    validate_snr_db, validate_snr_range, validate_num_symbols, validate_max_bits,
)
from core.simulation_runner import SimulationParams


class ControlsPanel(QWidget):
    """
    Señales
    -------
    simulate_requested : emitida con SimulationParams cuando el usuario
                         presiona Simular (solo si todos los parámetros son válidos).
    """

    simulate_requested = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        title = QLabel("Decisor Binario")
        f = QFont(); f.setPointSize(13); f.setBold(True)
        title.setFont(f)
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        subtitle = QLabel("Canales aditivos: gaussiano · uniforme · laplaciano")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color: gray; font-size: 11px;")
        layout.addWidget(subtitle)
        layout.addWidget(self._sep())

        # ── Punto de operación ────────────────────────────────────────────────
        op_group = QGroupBox("Punto de operación")
        op_form = QFormLayout(op_group)

        self._snr_spin = QDoubleSpinBox()
        self._snr_spin.setRange(-20.0, 40.0)
        self._snr_spin.setSingleStep(0.5)
        self._snr_spin.setDecimals(2)
        self._snr_spin.setSuffix(" dB")
        self._snr_spin.setValue(DEFAULT_SNR_DB)
        self._snr_spin.setToolTip("SNR = Es/σ² con Es = 1. Misma σ² en los tres canales.")
        self._snr_spin.valueChanged.connect(self._update_sigma2_label)
        op_form.addRow("SNR:", self._snr_spin)

        self._lbl_sigma2 = QLabel()
        self._lbl_sigma2.setStyleSheet("font-weight:bold; color:#1565C0;")
        op_form.addRow("σ² resultante:", self._lbl_sigma2)

        self._n_sym_spin = QSpinBox()
        self._n_sym_spin.setRange(1_000, 5_000_000)
        self._n_sym_spin.setSingleStep(10_000)
        self._n_sym_spin.setValue(DEFAULT_NUM_SYMBOLS)
        self._n_sym_spin.setToolTip("Símbolos transmitidos en el punto de operación (histograma de Yn)")
        op_form.addRow("Nº símbolos:", self._n_sym_spin)
        layout.addWidget(op_group)

        # ── Curva BER ────────────────────────────────────────────────────────
        cv_group = QGroupBox("Curva BER vs SNR")
        cv_form = QFormLayout(cv_group)

        self._snr_min_spin = QDoubleSpinBox()
        self._snr_min_spin.setRange(-20.0, 40.0); self._snr_min_spin.setSuffix(" dB")
        self._snr_min_spin.setValue(DEFAULT_SNR_MIN_DB)
        cv_form.addRow("SNR mín:", self._snr_min_spin)

        self._snr_max_spin = QDoubleSpinBox()
        self._snr_max_spin.setRange(-20.0, 40.0); self._snr_max_spin.setSuffix(" dB")
        self._snr_max_spin.setValue(DEFAULT_SNR_MAX_DB)
        cv_form.addRow("SNR máx:", self._snr_max_spin)

        self._steps_spin = QSpinBox()
        self._steps_spin.setRange(2, 200)
        self._steps_spin.setValue(DEFAULT_SNR_STEPS)
        cv_form.addRow("Puntos:", self._steps_spin)

        self._max_bits_spin = QSpinBox()
        self._max_bits_spin.setRange(10_000, 50_000_000)
        self._max_bits_spin.setSingleStep(500_000)
        self._max_bits_spin.setValue(DEFAULT_MAX_BITS_PER_POINT)
        self._max_bits_spin.setToolTip(
            "Bits máximos por punto. La simulación puede detenerse al alcanzar 200 errores.")
        cv_form.addRow("Bits máx/punto:", self._max_bits_spin)

        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(0, 2_147_483_647)
        self._seed_spin.setValue(RANDOM_SEED)
        cv_form.addRow("Semilla:", self._seed_spin)
        layout.addWidget(cv_group)

        # ── Botón ────────────────────────────────────────────────────────────
        self._btn = QPushButton("▶  Simular")
        self._btn.setFixedHeight(42)
        self._btn.setStyleSheet(
            "QPushButton { background:#1565C0; color:white; font-size:13px;"
            " font-weight:bold; border-radius:6px; }"
            "QPushButton:hover   { background:#1976D2; }"
            "QPushButton:pressed { background:#0D47A1; }"
            "QPushButton:disabled{ background:#90CAF9; }"
        )
        self._btn.clicked.connect(self._on_simulate)
        layout.addWidget(self._btn)
        layout.addWidget(self._sep())

        # ── Métricas ─────────────────────────────────────────────────────────
        metrics_group = QGroupBox("Métricas (punto de operación)")
        m_layout = QVBoxLayout(metrics_group)
        self._metrics_table = QTableWidget(3, 4)
        self._metrics_table.setHorizontalHeaderLabels(
            ["Canal", "BER sim.", "BER teór.", "Errores"])
        self._metrics_table.verticalHeader().setVisible(False)
        self._metrics_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._metrics_table.setSelectionMode(QTableWidget.NoSelection)
        self._metrics_table.setAlternatingRowColors(True)
        self._metrics_table.setWordWrap(False)
        self._metrics_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._metrics_table.setMinimumHeight(145)
        header = self._metrics_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self._metrics_table.verticalHeader().setDefaultSectionSize(30)
        m_layout.addWidget(self._metrics_table)

        self._lbl_metrics_details = QLabel("Parámetros del ruido: —")
        self._lbl_metrics_details.setWordWrap(True)
        self._lbl_metrics_details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._lbl_metrics_details.setStyleSheet("font-size:11px; padding:4px;")
        m_layout.addWidget(self._lbl_metrics_details)
        layout.addWidget(metrics_group)

        layout.addStretch()
        self._update_sigma2_label()

    # ── Slots ────────────────────────────────────────────────────────────────

    def _update_sigma2_label(self, *_):
        s2 = float(sigma2_from_snr_db(self._snr_spin.value()))
        self._lbl_sigma2.setText(f"{s2:.4f}")

    def _on_simulate(self):
        snr   = self._snr_spin.value()
        n_sym = self._n_sym_spin.value()
        smin, smax = self._snr_min_spin.value(), self._snr_max_spin.value()
        steps = self._steps_spin.value()
        max_bits = self._max_bits_spin.value()

        for ok, msg in (validate_snr_db(snr),
                        validate_snr_range(smin, smax, steps),
                        validate_num_symbols(n_sym),
                        validate_max_bits(max_bits)):
            if not ok:
                QMessageBox.warning(self, "Parámetro inválido", msg)
                return

        self._btn.setEnabled(False)
        self._btn.setText("⏳  Simulando...")
        self.simulate_requested.emit(SimulationParams(
            snr_db=snr, n_symbols=n_sym, snr_min_db=smin, snr_max_db=smax,
            snr_steps=steps, max_bits=max_bits, seed=self._seed_spin.value()))

    # ── API pública ──────────────────────────────────────────────────────────

    def update_metrics(self, results) -> None:
        """Actualiza métricas sin recortar columnas ni partir notación científica."""
        parameter_lines = []
        for row, name in enumerate(("Gaussiano", "Uniforme", "Laplaciano")):
            r = results.channels[name]
            values = (
                name,
                f"{r.ber_sim_point:.3e}",
                f"{r.ber_theory_point:.3e}",
                f"{r.n_errors:,}/{len(r.bits_tx):,}",
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                self._metrics_table.setItem(row, col, item)
            parameter_lines.append(f"{name}: {r.param_name} = {r.param_value:.5f}")

        self._lbl_metrics_details.setText(
            f"Varianza común: σ² = {results.sigma2:.5f}\n" +
            "Parámetros del ruido — " + " | ".join(parameter_lines)
        )
        self._metrics_table.resizeRowsToContents()
        self.reset_button()

    def reset_button(self) -> None:
        self._btn.setEnabled(True)
        self._btn.setText("▶  Simular")

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _sep() -> QFrame:
        f = QFrame()
        f.setFrameShape(QFrame.HLine)
        f.setFrameShadow(QFrame.Sunken)
        return f
