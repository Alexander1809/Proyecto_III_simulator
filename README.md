# Decisor binario en canales aditivos (uniforme, gaussiano, laplaciano)

Proyecto III — Comunicaciones Digitales, Universidad del Cauca.

## Qué hace
- Sistema binario de dos símbolos reales equiprobables (−1, +1) con decisor de **distancia mínima**.
- Tres canales aditivos de media cero y **la misma varianza σ²** (la forma de la distribución es distinta):
  gaussiano `N(0,σ²)`, uniforme `U(−σ√3, σ√3)`, laplaciano `Laplace(0, σ/√2)`.
- **SNR = Es/σ²** (Es = 1), expresada en dB en todas las gráficas (misma convención en teoría y simulación).
  Para el gaussiano equivale a 2Eb/N0 (curva desplazada +3 dB respecto de Eb/N0); ver `docs/derivaciones_teoricas.md` §1.1.
- RF3.a: BER vs SNR (dB) teórica y simulada (Monte Carlo adaptativo: hasta 200 errores o `max-bits`; IC 95 % exacto: binomial negativo si se alcanza el objetivo de errores y Clopper-Pearson si se alcanza el máximo de bits. En SNR alta puede agotarse `max-bits` con menos errores y el IC lo refleja) de los tres canales.
- RF3.b: PDF de `Yn = Xn + Zn` antes del decisor: histograma, componentes y mezcla teóricas, umbral,
  regiones de decisión y de error.

## Uso
```bash
pip install -r requirements.txt      # NumPy >= 2.0; scipy es necesario (intervalos de confianza exactos y funciones erf/erfc)
python main.py                      # interfaz gráfica (requiere PyQt5)
python generar_figuras.py           # figuras PNG + CSV en resultados/ (sin GUI)
python generar_figuras.py --snr-db 0 3 6 --max-bits 5000000 --seed 123
python -m unittest -v               # pruebas de validación (sin GUI)
```

## Estructura
```
channels/   canales (base_channel + gaussiano, uniforme, laplaciano; pdf/cdf teóricas)
core/       transmisor, decisor (distancia mínima), BER (Monte Carlo), orquestador
theory/     BER teórica (RF1) en función de σ² y de la SNR (dB)
plots/      ber_curve.py (RF3.a), pdf_plot.py (RF3.b)
gui/        interfaz PyQt5
utils/      constantes, conversión SNR↔σ², validadores
tests/      pruebas de validación independientes
docs/       derivaciones_teoricas.md (base de los cálculos en físico)
resultados/ figuras y tabla generadas
```

## Reproducibilidad
Una semilla maestra (`--seed` / control "Semilla"); los bits y el ruido de cada canal y de cada punto
salen de hijos independientes de `numpy.random.SeedSequence`.
