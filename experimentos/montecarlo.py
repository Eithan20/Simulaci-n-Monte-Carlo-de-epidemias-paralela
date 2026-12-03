"""Monte-Carlo: muchas epidemias independientes (distinta semilla) ejecutadas en paralelo.

Uso:  python -m experimentos.montecarlo --replicas 30 --procesos 8
"""
import csv
import dataclasses
import os
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from comun import io_util
from comun.modelo import resumen
from secuencial.sir_secuencial import simular


def una_replica(p):
    return p.semilla, simular(p)["stats"]


def main():
    a = io_util.parser_base("Simulación Monte-Carlo de epidemias")
    a.add_argument("--replicas", type=int, default=30)
    a.add_argument("--procesos", "-n", type=int, default=min(8, os.cpu_count()))
    args = a.parse_args()
    if args.replicas < 1:
        a.error("--replicas debe ser >= 1")
    p = io_util.parametros_de(args)
    casos = [dataclasses.replace(p, semilla=p.semilla + i) for i in range(args.replicas)]

    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.procesos) as pool:
        salidas = list(pool.map(una_replica, casos))
    t = time.perf_counter() - t

    io_util.RESULTADOS.mkdir(exist_ok=True)
    activos = np.stack([s[:, 1] for _, s in salidas])
    media = activos.mean(axis=0)
    p5, p95 = np.percentile(activos, [5, 95], axis=0)
    with open(io_util.RESULTADOS / "montecarlo_curvas.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dia", "infectados_media", "percentil_5", "percentil_95"])
        for d in range(p.dias + 1):
            w.writerow([d, f"{media[d]:.1f}", f"{p5[d]:.1f}", f"{p95[d]:.1f}"])

    res = [resumen(s, dataclasses.replace(p, semilla=sem)) for sem, s in salidas]
    claves = ["pico_infectados", "dia_pico", "infectados_acumulados", "fallecidos", "R0_medido"]
    with open(io_util.RESULTADOS / "montecarlo_replicas.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["semilla"] + claves)
        for (sem, _), r in zip(salidas, res):
            w.writerow([sem] + [r[k] for k in claves])

    print(f"{args.replicas} réplicas con {args.procesos} procesos en {t:.1f} s")
    for k in claves:
        v = np.array([r[k] for r in res], dtype=float)
        print(f"  {k:22s} media {v.mean():12.3f}   P5 {np.percentile(v, 5):12.3f}"
              f"   P95 {np.percentile(v, 95):12.3f}")
    vivos = np.mean([s[-1, 1] > 0 for _, s in salidas])
    print(f"  Probabilidad de que el brote siga activo el día {p.dias}: {vivos:.0%}")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for fila in activos:
        ax.plot(fila, color="gray", alpha=0.15, lw=0.7)
    ax.fill_between(range(p.dias + 1), p5, p95, alpha=0.3, label="percentiles 5–95")
    ax.plot(media, lw=2, label="media")
    ax.set(xlabel="día", ylabel="infectados activos",
           title=f"Monte-Carlo: {args.replicas} réplicas ({p.alto}×{p.ancho})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(io_util.RESULTADOS / "montecarlo.png", dpi=150)


if __name__ == "__main__":
    main()
