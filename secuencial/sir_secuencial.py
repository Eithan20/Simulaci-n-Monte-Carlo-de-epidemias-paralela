"""Simulación SIR secuencial (un solo proceso).

Uso:  python -m secuencial.sir_secuencial [--tam 1000 --dias 365 ...]
"""
import time

import numpy as np

from comun import io_util
from comun.modelo import (N_STATS, Parametros, completar, crear_poblacion,
                          estadisticas_iniciales, paso, tabla_contagio)


def simular(p: Parametros, cuadros_cada=0, poblacion=None):
    t_inicio = time.perf_counter()
    estado, suscept, indice = poblacion if poblacion is not None else crear_poblacion(p)

    actual = np.pad(estado, 1)          # el borde fantasma queda en S (nadie fuera infecta)
    nuevo = actual.copy()
    indice_g = np.pad(indice, 1)
    tabla = tabla_contagio(p.beta)

    stats = np.zeros((p.dias + 1, N_STATS), dtype=np.int64)
    stats[0] = estadisticas_iniciales(estado)

    m = io_util.paso_muestreo(p)
    dias_c = io_util.dias_con_cuadro(p, cuadros_cada)
    cuadros = []
    if dias_c:
        cuadros.append(estado[::m, ::m].copy())
    pendientes = set(dias_c)

    t_calc = time.perf_counter()
    for dia in range(1, p.dias + 1):
        stats[dia] = paso(actual, nuevo, indice_g, suscept, tabla, p, dia)
        actual, nuevo = nuevo, actual
        if dia in pendientes:
            cuadros.append(actual[1:-1, 1:-1][::m, ::m].copy())
    fin = time.perf_counter()

    return {
        "stats": completar(stats, p),
        "final": actual[1:-1, 1:-1].copy(),
        "tiempo_calculo": fin - t_calc,
        "tiempo_total": fin - t_inicio,
        "cuadros": np.stack(cuadros) if dias_c else None,
        "dias_cuadros": np.array(dias_c),
    }


def main():
    args = io_util.parser_base("SIR en grilla 2-D, versión secuencial").parse_args()
    p = io_util.parametros_de(args)
    res = simular(p, args.cuadros_cada)
    datos = io_util.guardar(args.salida or io_util.RESULTADOS / "secuencial", p, res)
    print("Simulación SECUENCIAL terminada")
    io_util.imprimir(datos)


if __name__ == "__main__":
    main()
