"""
validators.py
=============
Validación de parámetros de entrada (robustez).

Cada función retorna (bool, str | None):
  (True,  None)            → parámetro válido
  (False, "mensaje error") → parámetro inválido
"""

from __future__ import annotations

from utils.constants import CHANNEL_NAMES

def validate_snr_db(snr_db: float) -> tuple[bool, str | None]:
    if not (-20.0 <= snr_db <= 40.0):
        return False, "La SNR debe estar entre -20 dB y 40 dB."
    return True, None


def validate_snr_range(snr_min_db: float, snr_max_db: float,
                       steps: int) -> tuple[bool, str | None]:
    ok, msg = validate_snr_db(snr_min_db)
    if not ok:
        return ok, msg
    ok, msg = validate_snr_db(snr_max_db)
    if not ok:
        return ok, msg
    if snr_min_db >= snr_max_db:
        return False, "La SNR mínima debe ser menor que la SNR máxima."
    if not (2 <= steps <= 200):
        return False, "El número de puntos de la curva debe estar entre 2 y 200."
    return True, None


def validate_num_symbols(n: int) -> tuple[bool, str | None]:
    """Símbolos del punto de operación (histograma de Yn)."""
    if n < 1_000:
        return False, "El número de símbolos debe ser al menos 1 000."
    if n > 5_000_000:
        return False, "El número de símbolos no debe superar 5 000 000."
    return True, None


def validate_max_bits(n: int) -> tuple[bool, str | None]:
    """Tope de bits por punto de la curva BER."""
    if n < 10_000:
        return False, "El máximo de bits por punto debe ser al menos 10 000."
    if n > 50_000_000:
        return False, "El máximo de bits por punto no debe superar 50 000 000."
    return True, None


def validate_channel(channel_name: str) -> tuple[bool, str | None]:
    if channel_name not in CHANNEL_NAMES:
        return False, (
            f"Canal '{channel_name}' no reconocido. "
            f"Opciones válidas: {', '.join(CHANNEL_NAMES)}."
        )
    return True, None
