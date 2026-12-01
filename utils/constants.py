"""
constants.py
============
Constantes globales del simulador de decisor binario.

Sistema:
  s1 = -1  (bit 0)      s2 = +1  (bit 1)      P(s1) = P(s2) = 1/2

Definición de SNR (única para teoría y simulación)
--------------------------------------------------
  Es  = E[X²] = (s1² + s2²)/2 = 1      (energía media por símbolo)
  SNR = Es / σ²                          (σ² = varianza del ruido, igual en los 3 canales)

Como el sistema es binario (1 bit por símbolo) Eb = Es.  Para el canal
gaussiano σ² = N0/2, por lo que SNR = 2·Es/N0 = 2·Eb/N0 y la BER teórica
Q(√SNR) coincide con la expresión clásica Q(√(2·Eb/N0)).
En las gráficas la SNR se expresa SIEMPRE en dB:  SNR_dB = 10·log10(SNR).
"""

# ── Símbolos del sistema binario ─────────────────────────────────────────────
SYMBOL_0 = -1.0                                   # símbolo para bit 0
SYMBOL_1 = +1.0                                   # símbolo para bit 1
SYMBOLS = (SYMBOL_0, SYMBOL_1)

# Magnitudes derivadas de los símbolos (nunca se escriben "a mano" en otros módulos)
DECISION_THRESHOLD = (SYMBOL_0 + SYMBOL_1) / 2.0  # umbral de distancia mínima (=0)
SEMIDISTANCE = (SYMBOL_1 - SYMBOL_0) / 2.0        # d = (s2 - s1)/2 (=1)
SYMBOL_ENERGY = (SYMBOL_0 ** 2 + SYMBOL_1 ** 2) / 2.0   # Es = E[X²] (=1)

# ── Canales disponibles ───────────────────────────────────────────────────────
CHANNEL_NAMES = ["Gaussiano", "Uniforme", "Laplaciano"]

# ── Barrido de SNR para las curvas BER (en dB) ───────────────────────────────
DEFAULT_SNR_DB        = 3.0     # SNR del punto de operación (PDF de Yn)
DEFAULT_SNR_MIN_DB    = 0.0
DEFAULT_SNR_MAX_DB    = 12.0
DEFAULT_SNR_STEPS     = 25      # puntos de la curva (paso de 0.5 dB)

# ── Simulación Monte Carlo ────────────────────────────────────────────────────
DEFAULT_NUM_SYMBOLS         = 100_000    # símbolos del punto de operación / histograma
DEFAULT_MAX_BITS_PER_POINT  = 10_000_000 # tope de bits por punto; con 12 dB el gaussiano (Pe≈3.4e-5) alcanza ≈340 errores esperados
DEFAULT_TARGET_ERRORS       = 200        # se detiene el punto al contar ≥ este nº de errores
DEFAULT_BATCH_SIZE          = 100_000    # bits por lote
CONFIDENCE_Z                = 1.96       # intervalo de confianza del 95 %
RANDOM_SEED                 = 42         # semilla maestra (reproducibilidad)
