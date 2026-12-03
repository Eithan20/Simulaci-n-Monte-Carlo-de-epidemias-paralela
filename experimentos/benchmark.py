"""Strong scaling: mismo problema con 1, 2, 4 y 8 procesos.

Uso:  python -m experimentos.benchmark --repeticiones 3
Genera: resultados/tiempos.csv, resultados/speedup.csv, resultados/speedup.png
"""
import csv
import os
import platform
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from comun import io_util
from paralelo.sir_paralelo import simular as simular_par
from secuencial.sir_secuencial import simular as simular_seq


def main():
    a = io_util.parser_base("Experimentos de strong scaling")
    a.add_argument("--cores", type=int, nargs="+", default=[1, 2, 4, 8])
    a.add_argument("--repeticiones", type=int, default=3)
    args = a.parse_args()
    p = io_util.parametros_de(args)
    io_util.RESULTADOS.mkdir(exist_ok=True)
    disponibles = os.cpu_count()
    equipo = f"{platform.system()} {platform.machine()}, {disponibles} CPUs lógicas"
    print(f"Equipo: {equipo}")

    print("Calentando...")
    referencia = simular_seq(p)
    filas = []
    # Las repeticiones se intercalan para repartir el efecto del calentamiento del equipo
    for rep in range(1, args.repeticiones + 1):
        for version, n in [("secuencial", 1)] + [("paralelo", c) for c in args.cores]:
            r = simular_seq(p) if version == "secuencial" else simular_par(p, n)
            igual = bool(np.array_equal(r["final"], referencia["final"])
                         and np.array_equal(r["stats"], referencia["stats"]))
            filas.append([version, n, rep, f"{r['tiempo_total']:.4f}",
                          f"{r['tiempo_calculo']:.4f}", int(igual), disponibles])
            print(f"  rep {rep}  {version:10s} n={n}: total {r['tiempo_total']:.3f} s, "
                  f"cálculo {r['tiempo_calculo']:.3f} s, idéntico={igual}")

    with open(io_util.RESULTADOS / "tiempos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["version", "cores", "repeticion", "tiempo_total_s", "tiempo_calculo_s",
                    "identico_al_secuencial", "cpus_del_equipo"])
        w.writerows(filas)

    def mediana(version, n, col):
        return statistics.median(float(f[col]) for f in filas if f[0] == version and f[1] == n)

    base_total, base_calc = mediana("secuencial", 1, 3), mediana("secuencial", 1, 4)
    tabla = [["secuencial", 1, base_total, base_calc, 1.0, 1.0, 1.0]]
    for n in args.cores:
        t, c = mediana("paralelo", n, 3), mediana("paralelo", n, 4)
        tabla.append(["paralelo", n, t, c, base_total / t, base_calc / c, base_total / t / n])
    with open(io_util.RESULTADOS / "speedup.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["version", "cores", "tiempo_total_s", "tiempo_calculo_s",
                    "speedup_total", "speedup_calculo", "eficiencia_total"])
        for fila in tabla:
            w.writerow(fila[:2] + [f"{v:.4f}" for v in fila[2:]])

    print("\n| Versión | Cores | Total (s) | Cálculo (s) | Speed-up total | Speed-up cálculo | Eficiencia |")
    for v, n, t, c, st, sc, e in tabla:
        print(f"| {v} | {n} | {t:.3f} | {c:.3f} | {st:.2f} | {sc:.2f} | {100*e:.0f} % |")

    par = tabla[1:]
    nucleos = [f[1] for f in par]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    ax1.plot(nucleos, [f[2] for f in par], "o-", label="tiempo total")
    ax1.plot(nucleos, [f[3] for f in par], "s--", label="solo cálculo")
    ax1.axhline(base_total, color="gray", ls=":", label="secuencial (total)")
    ax1.set(xlabel="cores (procesos)", ylabel="segundos", title="Tiempo de ejecución")
    ax1.set_ylim(bottom=0)
    ax2.plot(nucleos, nucleos, "k:", label="ideal")
    ax2.plot(nucleos, [f[4] for f in par], "o-", label="speed-up total")
    ax2.plot(nucleos, [f[5] for f in par], "s--", label="speed-up de cálculo")
    ax2.set(xlabel="cores (procesos)", ylabel="T secuencial / T paralelo", title="Speed-up")
    ax2.set_ylim(bottom=0)
    if disponibles < max(nucleos):
        for ax in (ax1, ax2):
            ax.axvspan(disponibles, max(nucleos), color="red", alpha=0.07,
                       label="más procesos que CPUs")
    for ax in (ax1, ax2):
        ax.set_xticks(nucleos)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"Strong scaling — {p.alto}×{p.ancho}, {p.dias} días — {equipo}")
    fig.tight_layout()
    fig.savefig(io_util.RESULTADOS / "speedup.png", dpi=150)
    print(f"\nArchivos guardados en {io_util.RESULTADOS}")


if __name__ == "__main__":
    main()
