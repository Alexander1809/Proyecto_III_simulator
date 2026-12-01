"""
generar_figuras.py
==================
Genera SIN interfaz gráfica (no requiere PyQt5) las figuras y tablas del RF3:

  resultados/fig_ber_vs_snr.png        BER vs SNR (dB), 3 canales, teoría + simulación
  resultados/fig_pdf_yn_snr<X>dB.png   PDF de Yn con umbral, 3 canales, para cada SNR pedida
  resultados/tabla_ber.csv             BER teórica y simulada (con IC 95 %) por canal y SNR

Uso:
    python generar_figuras.py
    python generar_figuras.py --snr-db 0 3 6 --max-bits 5000000 --seed 123
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.simulation_runner import SimulationRunner, SimulationParams
from plots.ber_curve import plot_ber_all_channels
from plots.pdf_plot  import plot_pdf
from utils.constants import (
    CHANNEL_NAMES, DEFAULT_SNR_DB, DEFAULT_SNR_MIN_DB, DEFAULT_SNR_MAX_DB,
    DEFAULT_SNR_STEPS, DEFAULT_MAX_BITS_PER_POINT, DEFAULT_NUM_SYMBOLS, RANDOM_SEED,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snr-db", type=float, nargs="+", default=[DEFAULT_SNR_DB],
                    help="SNR(s) de operación para las figuras de PDF (dB)")
    ap.add_argument("--snr-min", type=float, default=DEFAULT_SNR_MIN_DB)
    ap.add_argument("--snr-max", type=float, default=DEFAULT_SNR_MAX_DB)
    ap.add_argument("--steps", type=int, default=DEFAULT_SNR_STEPS)
    ap.add_argument("--max-bits", type=int, default=DEFAULT_MAX_BITS_PER_POINT)
    ap.add_argument("--n-symbols", type=int, default=DEFAULT_NUM_SYMBOLS)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--out", default="resultados")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    runner = SimulationRunner()
    first = None

    for snr in args.snr_db:
        # La curva BER no depende de la SNR de operación: se calcula solo en la primera corrida
        params = SimulationParams(snr_db=snr, n_symbols=args.n_symbols,
                                  snr_min_db=args.snr_min, snr_max_db=args.snr_max,
                                  snr_steps=args.steps, max_bits=args.max_bits,
                                  seed=args.seed, compute_curves=(first is None))
        res = runner.run(params, progress=print)
        first = first if first is not None else res

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
        for i, name in enumerate(CHANNEL_NAMES):
            r = res.channels[name]
            plot_pdf(axes[i], r.received_signal, name, r.sigma2,
                     ber_theory=r.ber_theory_point, show_legend=(i == 0))
        path = os.path.join(args.out, f"fig_pdf_yn_snr{snr:g}dB.png")
        fig.savefig(path, dpi=150); plt.close(fig)
        print("->", path)

    # Curva BER (no depende de la SNR de operación): se usa la primera corrida
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    curves = {n: {"theoretical": r.ber_theoretical, "curve": r.curve}
              for n, r in first.channels.items()}
    plot_ber_all_channels(ax, first.snr_db_array, curves, snr_op_db=None)
    path = os.path.join(args.out, "fig_ber_vs_snr.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print("->", path)

    path = os.path.join(args.out, "tabla_ber.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["canal", "snr_db", "sigma2", "ber_teorica", "ber_simulada",
                    "errores", "bits", "ic95_inf", "ic95_sup"])
        for n, r in first.channels.items():
            c = r.curve
            for k in range(len(c.snr_db)):
                w.writerow([n, f"{c.snr_db[k]:.3f}", f"{c.sigma2[k]:.6f}",
                            f"{r.ber_theoretical[k]:.6e}", f"{c.ber[k]:.6e}",
                            int(c.n_errors[k]), int(c.n_bits[k]),
                            f"{c.ci_low[k]:.6e}", f"{c.ci_high[k]:.6e}"])
    print("->", path)


if __name__ == "__main__":
    main()
