"""Argumentos de línea de comandos y guardado de resultados."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .modelo import COLUMNAS, Parametros, resumen

RAIZ = Path(__file__).resolve().parent.parent
RESULTADOS = RAIZ / "resultados"


def parser_base(descripcion):
    d = Parametros()
    a = argparse.ArgumentParser(description=descripcion)
    a.add_argument("--tam", type=int, default=d.alto, help="lado de la grilla cuadrada")
    a.add_argument("--dias", type=int, default=d.dias)
    a.add_argument("--beta", type=float, default=d.beta)
    a.add_argument("--gamma", type=float, default=d.gamma)
    a.add_argument("--mu", type=float, default=d.mu)
    a.add_argument("--iniciales", type=int, default=d.iniciales)
    a.add_argument("--variacion", type=float, default=d.variacion)
    a.add_argument("--semilla", type=int, default=d.semilla)
    a.add_argument("--cuadros-cada", type=int, default=0,
                   help="guardar un cuadro cada N días para la animación (0 = no)")
    a.add_argument("--salida", type=str, default=None, help="prefijo de los archivos de salida")
    return a


def parametros_de(args):
    return Parametros(alto=args.tam, ancho=args.tam, dias=args.dias, beta=args.beta,
                      gamma=args.gamma, mu=args.mu, iniciales=args.iniciales,
                      variacion=args.variacion, semilla=args.semilla)


def paso_muestreo(p):
    """Reduce los cuadros de la animación a un máximo de ~500 píxeles por lado."""
    return max(1, -(-max(p.alto, p.ancho) // 500))


def dias_con_cuadro(p, cada):
    if cada <= 0:
        return []
    dias = list(range(0, p.dias + 1, cada))
    if dias[-1] != p.dias:
        dias.append(p.dias)
    return dias


def guardar(prefijo, p, res):
    prefijo = Path(prefijo)
    prefijo.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{prefijo}_diario.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dia"] + COLUMNAS)
        for dia, fila in enumerate(res["stats"]):
            w.writerow([dia] + fila.tolist())
    datos = {"parametros": p.dict(), "resumen": resumen(res["stats"], p),
             "tiempo_total_s": res.get("tiempo_total"), "tiempo_calculo_s": res["tiempo_calculo"],
             "procesos": res.get("procesos", 1), "bloques": res.get("bloques", [1, 1])}
    Path(f"{prefijo}_resumen.json").write_text(json.dumps(datos, indent=2), encoding="utf-8")
    extra = {}
    if res.get("cuadros") is not None:
        extra = {"cuadros": res["cuadros"], "dias_cuadros": res["dias_cuadros"]}
    np.savez_compressed(f"{prefijo}.npz", stats=res["stats"], final=res["final"],
                        bloques=np.array(res.get("bloques", [1, 1])), **extra)
    return datos


def imprimir(datos):
    r = datos["resumen"]
    print(f"  Procesos: {datos['procesos']}  bloques: {datos['bloques'][0]}x{datos['bloques'][1]}")
    print(f"  Tiempo de cálculo: {datos['tiempo_calculo_s']:.3f} s"
          + (f"   total: {datos['tiempo_total_s']:.3f} s" if datos["tiempo_total_s"] else ""))
    print(f"  Pico: {r['pico_infectados']:,} infectados (día {r['dia_pico']})")
    print(f"  Infectados acumulados: {r['infectados_acumulados']:,} ({100*r['tasa_ataque']:.1f} %)")
    print(f"  Recuperados: {r['recuperados']:,}   Fallecidos: {r['fallecidos']:,}")
    print(f"  R0 medido: {r['R0_medido']:.3f}   R0 teórico: {r['R0_teorico']:.3f}")
