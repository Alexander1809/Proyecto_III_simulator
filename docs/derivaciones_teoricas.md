# Derivaciones teóricas — Decisor binario en canales aditivos (RF1)

Base para los **cálculos analíticos que se entregan en físico** (27-nov-2026). Cada paso está desarrollado para
transcribirse a mano; el código en `theory/` implementa exactamente estas expresiones.

## 1. Modelo

- Símbolos reales equiprobables: `X ∈ {s₁, s₂} = {−d, +d}`, `d = 1`, `P(s₁) = P(s₂) = ½` (bit 0 → s₁, bit 1 → s₂).
- Canal aditivo: `Y = X + Z`, `Z` independiente de `X`, `E[Z] = 0`, `Var[Z] = σ²` (**la misma σ² en los tres canales**).
- Energía media por símbolo: `Es = E[X²] = ½d² + ½d² = d² = 1`. Un bit por símbolo ⇒ `Eb = Es`.
- **Definición de SNR (única, en teoría y simulación):** `SNR = Es/σ²` (lineal), `SNR_dB = 10·log₁₀(SNR)`,
  `σ² = Es / 10^(SNR_dB/10)`. Como `Es = E[X²]` es la potencia de la señal, es la relación potencia de señal / varianza del ruido.

### 1.1 Relación con Eb/N₀ (justificación de la convención)
Para el canal gaussiano `σ² = N₀/2`, luego `SNR = Es/σ² = 2Es/N₀ = 2Eb/N₀` y `Pe = Q(√SNR) = Q(√(2Eb/N₀))`,
la expresión clásica de BPSK. Por eso la curva gaussiana de este trabajo, trazada contra `Es/σ²`, está desplazada
+3 dB respecto de una curva contra `Eb/N₀`. N₀ solo tiene sentido físico para el canal gaussiano (densidad espectral
del AWGN); para el uniforme y el laplaciano se compara por **varianza**, que es lo que exige el enunciado
("los mismos valores de varianza para los tres canales"). Igualdad de varianza ≠ igualdad de distribución.

## 2. Decisor de distancia mínima

`ŝ = argmin_{s∈{s₁,s₂}} |y − s|`. Con `s₁ = −d`, `s₂ = +d`:

```
|y − s₁| < |y − s₂|  ⇔  (y + d)² < (y − d)²  ⇔  4dy < 0  ⇔  y < 0 = (s₁+s₂)/2
```

Umbral `γ = 0`: decide `s₂` si `y > 0`, `s₁` si `y < 0`. Empate `y = 0`: probabilidad 0 con ruido continuo
(convención del código: `s₂`).

### 2.1 Relación con el decisor ML/MAP
Con símbolos equiprobables, MAP = ML: decide `s₂` si `f_Z(y−d) > f_Z(y+d)`.
- **Gaussiano:** `f_Z(y−d)/f_Z(y+d) = exp(2dy/σ²) > 1 ⇔ y > 0`. Coincide con distancia mínima.
- **Laplaciano:** `f_Z(y−d)/f_Z(y+d) = exp((|y+d| − |y−d|)/b) > 1 ⇔ |y+d| > |y−d| ⇔ y > 0`. Coincide.
- **Uniforme** (`a > d`): `f_Z(y∓d) = 1/(2a)` si `|y∓d| ≤ a`. Para `y > a − d` solo `s₂` es posible (`y−d ∈ [−a,a]`
  pero `y+d > a`); para `y < −(a−d)` solo `s₁`; en la zona de solape `|y| ≤ a − d` ambas verosimilitudes son iguales
  (empate ML). Por tanto `y > 0` decide correctamente fuera del solape y, dentro de él, cualquier regla da la misma
  probabilidad de error (½): el decisor de distancia mínima es **ML (óptimo, aunque no único)**.
  Para `a ≤ d` no hay solape y `y > 0` nunca falla.

## 3. Probabilidad de error

```
P(error | s₂) = P(Y < 0 | X = +d) = P(Z < −d) = F_Z(−d)
P(error | s₁) = P(Y > 0 | X = −d) = P(Z >  d) = 1 − F_Z(d) = F_Z(−d)     (f_Z par ⇒ F_Z(−z) = 1 − F_Z(z))
Pe = ½·P(error|s₁) + ½·P(error|s₂) = F_Z(−d)
```

BER = Pe de símbolo porque cada símbolo lleva exactamente **un** bit (un error de símbolo = un error de bit).

### 3.1 Gaussiano, `Z ~ N(0, σ²)`
`f_Z(z) = (2πσ²)^(−1/2) e^(−z²/2σ²)`. Con el cambio `u = z/σ`:
`F_Z(−d) = ∫_{−∞}^{−d} f_Z(z) dz = ∫_{−∞}^{−d/σ} (2π)^(−1/2) e^(−u²/2) du = Φ(−d/σ) = Q(d/σ)`,
donde `Q(x) = ∫_x^∞ (2π)^(−1/2) e^(−u²/2) du = ½·erfc(x/√2)`.
⇒ **Pe = Q(d/σ) = Q(1/σ) = Q(√SNR)**.

### 3.2 Uniforme, `Z ~ U(−a, a)`
`f_Z(z) = 1/(2a)` para `|z| ≤ a`. Varianza:
`Var[Z] = ∫_{−a}^{a} z²/(2a) dz = (1/(2a))·(2a³/3) = a²/3`. Igualando `a²/3 = σ²` ⇒ **`a = σ√3`**. (Media 0 por simetría.)
`F_Z(z) = (z + a)/(2a)` para `|z| ≤ a`.
- Si `a > d`: `Pe = F_Z(−d) = (a − d)/(2a) = ½ − d/(2a)`.
- Si `a ≤ d`: `F_Z(−d) = 0` ⇒ `Pe = 0` (el ruido nunca cruza el umbral; **cero teórico exacto**, no artefacto de simulación).

En SNR (`d = 1`, `a = σ√3`): `d/a = 1/(σ√3) = √(SNR/3)` ⇒ `Pe = ½(1 − √(SNR/3))` si `SNR < 3`; `Pe = 0` si `SNR ≥ 3`.
Umbral: `SNR = 3 ⇒ 10·log₁₀3 = 4.771 dB`.

### 3.3 Laplaciano, `Z ~ Laplace(0, b)`
`f_Z(z) = (1/2b)·e^(−|z|/b)`. Varianza (media 0 por simetría):
`Var[Z] = 2∫_0^∞ z² (1/2b) e^(−z/b) dz = (1/b)·Γ(3)·b³ = 2b²`. Igualando `2b² = σ²` ⇒ **`b = σ/√2`**.
`F_Z(−d) = ∫_{−∞}^{−d} (1/2b) e^{z/b} dz = ½·e^(−d/b)`
⇒ **Pe = ½·exp(−d/b) = ½·exp(−√2·d/σ) = ½·exp(−√(2·SNR))**.

## 4. Resumen (d = 1, Es = 1)

| Canal | Parámetro | Pe(σ²) | Pe(SNR) |
|---|---|---|---|
| Gaussiano | σ | Q(1/σ) | Q(√SNR) |
| Uniforme | a = σ√3 | max(0, ½ − 1/(2σ√3)) | ½(1−√(SNR/3)) si SNR<3; 0 si SNR≥3 |
| Laplaciano | b = σ/√2 | ½·exp(−√2/σ) | ½·exp(−√(2·SNR)) |

Casos límite: σ²→∞ ⇒ Pe→½ (los tres); σ²→0 ⇒ Pe→0.
Comparación a igual σ² (calculada): el laplaciano es mejor que el gaussiano para SNR < 4.51 dB y peor para SNR > 4.51 dB
(cola pesada); el uniforme es peor que ambos a SNR muy baja, mejor que el gaussiano para SNR > 3.53 dB y mejor que el
laplaciano para SNR > 3.72 dB, y llega a Pe = 0 desde 4.77 dB.
Ejemplo de comprobación a 3 dB (σ² = 0.5012): Gaussiano 7.890·10⁻², Uniforme 9.224·10⁻², Laplaciano 6.783·10⁻².

## 5. PDF de las muestras `Yn`

`f_Y(y) = ½·f_Z(y − s₁) + ½·f_Z(y − s₂)` (mezcla de dos componentes, por probabilidad total con `P(sᵢ) = ½`).
El área de `½·f_Z(y−s₁)` para `y > γ` más el área de `½·f_Z(y−s₂)` para `y < γ` es exactamente `Pe` (región roja de las figuras).
Las figuras distinguen: histograma (datos simulados), componentes teóricas `½·f(y|sᵢ)` y mezcla teórica `f_Y(y)`.

## 6. Estimación Monte Carlo

`BER̂ = errores / bits`. El intervalo de confianza (IC) al 95 % respeta la regla de parada: si se alcanza exactamente el
objetivo de errores, se usa el IC exacto de la distribución binomial negativa; si se alcanza el máximo de bits, se usa el
IC exacto de Clopper-Pearson para una proporción binomial.

Si se observan 0 errores en `N` bits **no** se concluye BER = 0: solo se acota `Pe`. El límite superior exacto al 95 %
es `1 − 0.025^(1/N) ≈ 3.69/N`.

El simulador detiene cada punto al acumular 200 errores (cortando el último lote justo en el error objetivo; incertidumbre
relativa ≈ `1.96/√200 ≈ ±14 %`) o al llegar al máximo de bits. Si se agota el máximo antes (SNR alta), la incertidumbre es
mayor (p. ej. con `--max-bits 2000000` el gaussiano a 12 dB quedaría en ≈68 errores ⇒ ≈ ±24 %), y así lo muestra el IC de
cada punto. El tope por defecto (10⁷ bits) basta para alcanzar 200 errores en todo el barrido 0–12 dB de los canales
gaussiano y laplaciano; el uniforme tiene Pe = 0 teórico desde 4,77 dB y por eso agota el tope con 0 errores.

Con parada en el `k`-ésimo error, el estimador `k/n` tiene un sesgo relativo positivo de ≈ `1/(k−1)` (≈ 0.5 % para
`k = 200`); el estimador `(k−1)/(n−1)` es insesgado. Esto se comprueba por Monte Carlo en
`tests/test_validacion.py::test_sesgo_regla_de_parada`. El IC de Wilson, usado solo en el punto de operación (número de
símbolos fijo), no se ve afectado.
