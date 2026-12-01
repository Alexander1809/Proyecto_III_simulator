"""
Pruebas de validación independientes.   Ejecutar:   python -m unittest -v
(desde la carpeta raíz del proyecto; no requiere PyQt5).
"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from channels import CHANNEL_CLASSES
from core.transmitter import Transmitter
from core.decisor import Decisor
from core.ber_calculator import BERCalculator, monte_carlo_interval
from core.simulation_runner import SimulationRunner, SimulationParams
from theory.ber_gaussian  import ber_gaussian_theoretical, ber_gaussian_vs_snr_db
from theory.ber_uniform   import ber_uniform_theoretical, ber_uniform_vs_snr_db
from theory.ber_laplacian import ber_laplacian_theoretical, ber_laplacian_vs_snr_db
from plots.pdf_plot import mixture_pdf
from utils.snr import sigma2_from_snr_db, snr_db_from_sigma2
from utils.constants import CHANNEL_NAMES, SYMBOL_ENERGY, SEMIDISTANCE, DECISION_THRESHOLD


class TestRuido(unittest.TestCase):
    N = 1_000_000

    def test_media_y_varianza(self):
        for s2 in (0.25, 1.0, 2.0):
            for name, C in CHANNEL_CLASSES.items():
                z = C(s2, seed=11).get_noise_samples(self.N)
                self.assertAlmostEqual(z.mean(), 0.0, delta=5 * math.sqrt(s2 / self.N), msg=name)
                self.assertAlmostEqual(z.var() / s2, 1.0, delta=0.02, msg=f"{name} σ²={s2}")

    def test_misma_varianza_distinta_distribucion(self):
        z = {n: C(0.5, seed=3).get_noise_samples(self.N) for n, C in CHANNEL_CLASSES.items()}
        # misma varianza…
        for n in z:
            self.assertAlmostEqual(z[n].var(), 0.5, delta=0.01)
        # …pero distinta forma: curtosis 3 (normal), 1.8 (uniforme), 6 (Laplace)
        kurt = {n: np.mean(v ** 4) / np.var(v) ** 2 for n, v in z.items()}
        self.assertAlmostEqual(kurt["Gaussiano"], 3.0, delta=0.1)
        self.assertAlmostEqual(kurt["Uniforme"], 1.8, delta=0.05)
        self.assertAlmostEqual(kurt["Laplaciano"], 6.0, delta=0.4)

    def test_soporte_uniforme(self):
        ch = CHANNEL_CLASSES["Uniforme"](0.5, seed=1)
        z = ch.get_noise_samples(100_000)
        self.assertLessEqual(np.abs(z).max(), ch.a)
        self.assertAlmostEqual(ch.a, math.sqrt(1.5))

    def test_pdf_normalizada_y_cdf_coherente(self):
        zz = np.linspace(-40, 40, 400_001)
        for n, C in CHANNEL_CLASSES.items():
            ch = C(0.7)
            self.assertAlmostEqual(float(np.trapezoid(ch.pdf(zz), zz)), 1.0, delta=1e-3, msg=n)
            self.assertAlmostEqual(float(ch.cdf(np.array([0.0]))[0]), 0.5, places=12)
        # cdf empírica vs teórica (Kolmogorov simple)
        for n, C in CHANNEL_CLASSES.items():
            ch = C(0.7, seed=5)
            z = np.sort(ch.get_noise_samples(200_000))
            emp = np.arange(1, z.size + 1) / z.size
            self.assertLess(np.max(np.abs(emp - ch.cdf(z))), 0.01, msg=n)

    def test_mezcla_normalizada(self):
        yy = np.linspace(-40, 40, 800_001)
        for n in CHANNEL_NAMES:
            self.assertAlmostEqual(float(np.trapezoid(mixture_pdf(yy, n, 0.5), yy)), 1.0,
                                   delta=1e-3, msg=n)


class TestTransmisorYDecisor(unittest.TestCase):
    def test_equiprobables(self):
        bits, sym = Transmitter(seed=1).generate_symbols(1_000_000)
        self.assertAlmostEqual(bits.mean(), 0.5, delta=5 * 0.5 / math.sqrt(1_000_000))
        self.assertEqual(set(np.unique(sym)), {-1.0, 1.0})
        self.assertTrue(np.array_equal(sym == 1.0, bits == 1))

    def test_lotes_sucesivos_distintos_y_reproducibles(self):
        t1, t2 = Transmitter(seed=9), Transmitter(seed=9)
        a1, a2 = t1.generate_bits(1000), t1.generate_bits(1000)
        self.assertFalse(np.array_equal(a1, a2))
        self.assertTrue(np.array_equal(a1, t2.generate_bits(1000)))

    def test_energia_y_umbral(self):
        self.assertEqual(SYMBOL_ENERGY, 1.0)
        self.assertEqual(SEMIDISTANCE, 1.0)
        self.assertEqual(DECISION_THRESHOLD, 0.0)
        self.assertEqual(Decisor().threshold, 0.0)

    def test_decisor_distancia_minima(self):
        y = np.random.default_rng(0).normal(0, 2.0, 200_000)
        y = np.append(y, [0.0, 1e-300, -1e-300, 1.0, -1.0])
        d = Decisor()
        ref = np.where(np.abs(y - 1) <= np.abs(y + 1), 1.0, -1.0)
        self.assertTrue(np.array_equal(d.decide(y), ref))
        self.assertTrue(np.array_equal(d.decide_to_bits(y), (ref > 0).astype(int)))
        self.assertEqual(d.decide_to_bits(np.array([0.0]))[0], 1)   # empate → s2

    def test_decisor_umbral_derivado_de_simbolos(self):
        d = Decisor(symbols=(-3.0, 1.0))
        self.assertEqual(d.threshold, -1.0)
        self.assertEqual(d.decide_to_bits(np.array([-1.1, -0.9]))[0], 0)
        self.assertEqual(d.decide_to_bits(np.array([-1.1, -0.9]))[1], 1)


class TestTeoria(unittest.TestCase):
    def test_snr_conversion(self):
        self.assertAlmostEqual(float(sigma2_from_snr_db(0.0)), 1.0)
        self.assertAlmostEqual(float(sigma2_from_snr_db(10.0)), 0.1)
        self.assertAlmostEqual(float(snr_db_from_sigma2(0.5)), 10 * math.log10(2.0))

    def test_formulas_en_snr_coinciden(self):
        """Consistencia de la conversión SNR↔σ²: la forma Pe(σ²) evaluada con σ²=Es/SNR
        coincide con la forma cerrada Pe(SNR) del documento. La verificación de que la
        fórmula en sí es correcta es independiente (test_teoria_vs_scipy y
        test_pe_por_integracion_numerica)."""
        snr_db = np.linspace(-3, 15, 37)
        snr = 10 ** (snr_db / 10)
        from theory.ber_gaussian import q_function
        self.assertTrue(np.allclose(ber_gaussian_vs_snr_db(snr_db), q_function(np.sqrt(snr))))
        self.assertTrue(np.allclose(ber_laplacian_vs_snr_db(snr_db), 0.5 * np.exp(-np.sqrt(2 * snr))))
        exp_u = np.where(snr < 3, 0.5 * (1 - np.sqrt(snr / 3)), 0.0)
        self.assertTrue(np.allclose(ber_uniform_vs_snr_db(snr_db), exp_u))

    def test_valores_conocidos(self):
        self.assertAlmostEqual(float(ber_gaussian_theoretical([1.0])[0]), 0.15865525, places=7)   # Q(1)
        self.assertAlmostEqual(float(ber_laplacian_theoretical([2.0])[0]), 0.5 * math.exp(-1.0), places=12)
        self.assertAlmostEqual(float(ber_uniform_theoretical([1.0])[0]),
                               (math.sqrt(3) - 1) / (2 * math.sqrt(3)), places=12)

    def test_casos_limite(self):
        big, small = np.array([1e6]), np.array([1e-4])
        for f in (ber_gaussian_theoretical, ber_laplacian_theoretical, ber_uniform_theoretical):
            self.assertAlmostEqual(float(f(big)[0]), 0.5, delta=1e-2)    # mucho ruido → 0.5
            self.assertLess(float(f(small)[0]), 1e-12)                   # poco ruido → 0
        # umbral exacto del canal uniforme: σ² = d²/3
        self.assertEqual(float(ber_uniform_theoretical([1 / 3])[0]), 0.0)
        self.assertEqual(float(ber_uniform_theoretical([0.2])[0]), 0.0)
        self.assertGreater(float(ber_uniform_theoretical([0.34])[0]), 0.0)

    def test_monotonia_en_snr(self):
        snr_db = np.linspace(-5, 20, 200)
        for f in (ber_gaussian_vs_snr_db, ber_laplacian_vs_snr_db, ber_uniform_vs_snr_db):
            self.assertTrue(np.all(np.diff(f(snr_db)) <= 1e-15))

    def test_pe_por_integracion_numerica(self):
        """Pe = ½P(Y>0|s1)+½P(Y<0|s2) calculada con la CDF del canal, independiente de las fórmulas."""
        for n, C in CHANNEL_CLASSES.items():
            for s2 in (0.2, 0.5, 1.0, 2.0):
                ch = C(s2)
                pe = 0.5 * (1 - float(ch.cdf(np.array([1.0]))[0])) + 0.5 * float(ch.cdf(np.array([-1.0]))[0])
                th = float(BERCalculator.ber_theoretical(n, [s2])[0])
                self.assertAlmostEqual(pe, th, places=10, msg=f"{n} σ²={s2}")


class TestSimulacionVsTeoria(unittest.TestCase):
    def test_ber_sim_compatible_con_teoria(self):
        """|BER_sim − Pe| < 4 errores estándar binomiales en varios puntos."""
        N = 2_000_000
        for n in CHANNEL_NAMES:
            for snr_db in (0.0, 3.0, 6.0):
                s2 = float(sigma2_from_snr_db(snr_db))
                k, nb = BERCalculator.simulate_point(n, s2, max_bits=N, target_errors=10 ** 9,
                                                     seed=2024)
                th = float(BERCalculator.ber_theoretical(n, [s2])[0])
                se = math.sqrt(max(th * (1 - th), 1e-12) / nb)
                if th == 0.0:
                    self.assertEqual(k, 0, msg=f"{n} {snr_db} dB")
                else:
                    self.assertLess(abs(k / nb - th), 4 * se, msg=f"{n} {snr_db} dB")

    def test_cero_errores_no_es_ber_cero(self):
        k, nb = BERCalculator.simulate_point("Gaussiano", float(sigma2_from_snr_db(12.0)),
                                             max_bits=100_000, target_errors=200, seed=1)
        lo, hi = monte_carlo_interval(k, nb, target_errors=200)
        self.assertGreater(float(hi), 0.0)    # cota superior > 0 aunque k pueda ser 0
        th = float(BERCalculator.ber_theoretical_snr("Gaussiano", [12.0])[0])
        self.assertLess(th, float(hi))        # la teoría cae por debajo de la cota

    def test_intervalo_secuencial_y_binomial_exactos(self):
        # Parada al alcanzar el objetivo: el número de bits es aleatorio.
        lo, hi = monte_carlo_interval(200, 100_000, target_errors=200)
        self.assertLess(float(lo), 0.002)
        self.assertGreater(float(hi), 0.002)
        # Parada por máximo de bits, incluso con cero errores.
        lo0, hi0 = monte_carlo_interval(0, 100_000, target_errors=200)
        self.assertEqual(float(lo0), 0.0)
        self.assertGreater(float(hi0), 0.0)

    def test_sesgo_regla_de_parada(self):
        """Parada en el k-ésimo error: k/n tiene sesgo relativo ≈ +1/(k-1) y (k-1)/(n-1) es insesgado."""
        rng = np.random.default_rng(1)
        k = 200
        for p in (0.1, 0.01):
            n = rng.negative_binomial(k, p, 200_000) + k      # bits hasta el k-ésimo error
            sesgo_mle = (k / n).mean() / p - 1.0
            sesgo_ins = ((k - 1) / (n - 1)).mean() / p - 1.0
            self.assertAlmostEqual(sesgo_mle, 1.0 / (k - 1), delta=0.002)   # ≈ +0.5 %
            self.assertLess(abs(sesgo_ins), 0.002)

    def test_reproducibilidad(self):
        a = BERCalculator.compute_ber_curve("Laplaciano", [0, 3, 6], max_bits=200_000, seed=5)
        b = BERCalculator.compute_ber_curve("Laplaciano", [0, 3, 6], max_bits=200_000, seed=5)
        self.assertTrue(np.array_equal(a.n_errors, b.n_errors))
        self.assertTrue(np.array_equal(a.n_bits, b.n_bits))

    def test_runner_misma_varianza_y_mismos_bits(self):
        r = SimulationRunner().run(SimulationParams(snr_db=3.0, n_symbols=20_000, snr_steps=4,
                                                    max_bits=50_000))
        s2 = {c.sigma2 for c in r.channels.values()}
        self.assertEqual(len(s2), 1)
        self.assertAlmostEqual(s2.pop(), 10 ** (-0.3), places=12)
        b = [c.bits_tx for c in r.channels.values()]
        self.assertTrue(all(np.array_equal(b[0], x) for x in b[1:]))
        for c in r.channels.values():
            # media empírica de Yn ≈ 0 (símbolos equiprobables, ruido de media cero)
            self.assertAlmostEqual(c.received_signal.mean(), 0.0, delta=0.05)
            # E[Y²] = Es + σ²
            self.assertAlmostEqual(np.mean(c.received_signal ** 2), 1.0 + c.sigma2, delta=0.05)


class TestIndependienteScipy(unittest.TestCase):
    """Referencias externas (scipy.stats): no dependen de las clases del proyecto."""

    def test_teoria_vs_scipy(self):
        from scipy import stats
        snr_db = np.arange(0.0, 12.5, 0.5)
        s2 = 10 ** (-snr_db / 10)
        a, sg = np.sqrt(3 * s2), np.sqrt(s2)
        ref = {"Gaussiano": stats.norm(0, sg).cdf(-1.0),
               "Uniforme": stats.uniform(-a, 2 * a).cdf(-1.0),
               "Laplaciano": stats.laplace(0, sg / np.sqrt(2)).cdf(-1.0)}
        for n, r in ref.items():
            th = BERCalculator.ber_theoretical_snr(n, snr_db)
            self.assertTrue(np.allclose(th, r, rtol=1e-9, atol=1e-15), msg=n)

    def test_generadores_ks_vs_scipy(self):
        from scipy import stats
        s2 = 0.6
        ref = {"Gaussiano": stats.norm(0, math.sqrt(s2)),
               "Uniforme": stats.uniform(-math.sqrt(3 * s2), 2 * math.sqrt(3 * s2)),
               "Laplaciano": stats.laplace(0, math.sqrt(s2 / 2))}
        for n, C in CHANNEL_CLASSES.items():
            z = C(s2, seed=2026).get_noise_samples(200_000)
            self.assertGreater(stats.kstest(z, ref[n].cdf).pvalue, 0.001, msg=n)


class TestFiguras(unittest.TestCase):
    def test_runner_sin_curvas_y_graficas(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from plots.ber_curve import plot_ber_all_channels
        from plots.pdf_plot import plot_pdf
        r = SimulationRunner().run(SimulationParams(snr_db=3.0, n_symbols=5_000,
                                                    compute_curves=False))
        self.assertTrue(all(c.curve is None for c in r.channels.values()))
        r = SimulationRunner().run(SimulationParams(snr_db=3.0, n_symbols=5_000, snr_steps=4,
                                                    max_bits=20_000))
        fig, axes = plt.subplots(1, 4, figsize=(16, 3))
        plot_ber_all_channels(axes[0], r.snr_db_array,
                              {n: {"curve": c.curve} for n, c in r.channels.items()})
        for ax, (n, c) in zip(axes[1:], r.channels.items()):
            plot_pdf(ax, c.received_signal, n, c.sigma2, ber_theory=c.ber_theory_point)
        plt.close(fig)

    def test_bordes_histograma_uniforme_alineados_con_saltos(self):
        """Ningún bin del histograma cruza una discontinuidad de la PDF de Yn (canal uniforme)."""
        from plots.pdf_plot import histogram_edges
        for snr_db in (0.0, 3.0, 4.0, 6.0, 9.0):
            s2 = float(sigma2_from_snr_db(snr_db))
            a = math.sqrt(3 * s2)
            lim = max(3.0, 1.0 + 5.0 * math.sqrt(s2))
            e = histogram_edges("Uniforme", s2, lim)
            self.assertTrue(np.all(np.diff(e) > 0), msg=f"{snr_db} dB: bordes no crecientes")
            self.assertAlmostEqual(e[0], -lim)
            self.assertAlmostEqual(e[-1], lim)
            for j in (a + 1.0, abs(a - 1.0)):
                for s in (+j, -j):
                    self.assertLess(np.min(np.abs(e - s)), 1e-12, msg=f"{snr_db} dB salto {s:.4f}")
            # ancho de bin acotado: ni bins degenerados ni excesivamente anchos
            w0 = 2 * lim / 100
            self.assertGreater(np.diff(e).min(), 0.45 * w0)
            self.assertLess(np.diff(e).max(), 1.55 * w0)
        # gaussiano y laplaciano: rejilla uniforme de 100 bins
        for n in ("Gaussiano", "Laplaciano"):
            self.assertEqual(histogram_edges(n, 0.5, 3.0).size, 101)

    def test_histograma_uniforme_coincide_con_pdf(self):
        """Con los bordes alineados, el histograma concuerda con la mezcla teórica (chi², p > 0.001)."""
        from scipy import stats
        from plots.pdf_plot import histogram_edges
        for snr_db in (0.0, 3.0, 6.0):
            r = SimulationRunner().run(SimulationParams(snr_db=snr_db, n_symbols=1_000_000,
                                                        compute_curves=False, seed=7))
            s2 = r.sigma2
            a = math.sqrt(3 * s2)
            ref = stats.uniform(-a, 2 * a)
            y = r.channels["Uniforme"].received_signal
            e = histogram_edges("Uniforme", s2, max(3.0, 1.0 + 5.0 * math.sqrt(s2)))
            cnt, _ = np.histogram(y, e)
            exp = np.diff(0.5 * ref.cdf(e + 1.0) + 0.5 * ref.cdf(e - 1.0)) * y.size
            m = exp > 5
            chi = np.sum((cnt[m] - exp[m]) ** 2 / exp[m])
            self.assertGreater(1 - stats.chi2.cdf(chi, m.sum() - 1), 0.001, msg=f"{snr_db} dB")


class TestTopeDeBits(unittest.TestCase):
    def test_tope_por_defecto_alcanza_errores_objetivo(self):
        """En el barrido por defecto, todo punto con Pe teórica > 0 de los canales gaussiano y
        laplaciano debe poder alcanzar target_errors con DEFAULT_MAX_BITS_PER_POINT."""
        from utils.constants import (DEFAULT_MAX_BITS_PER_POINT, DEFAULT_TARGET_ERRORS,
                                     DEFAULT_SNR_MAX_DB)
        for n in ("Gaussiano", "Laplaciano"):
            pe = float(BERCalculator.ber_theoretical_snr(n, [DEFAULT_SNR_MAX_DB])[0])
            self.assertGreater(pe * DEFAULT_MAX_BITS_PER_POINT, 1.5 * DEFAULT_TARGET_ERRORS, msg=n)


if __name__ == "__main__":
    unittest.main(verbosity=2)
