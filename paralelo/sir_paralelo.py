"""Simulación SIR paralela: descomposición en bloques 2-D con celdas fantasma.

Cada proceso:
  1. guarda en memoria privada su bloque (h x w) más un borde fantasma de 1 celda;
  2. cada día publica sus bordes en un buzón de memoria compartida;
  3. espera en una barrera y copia a su borde fantasma lo publicado por sus 8 vecinos;
  4. actualiza su bloque;
  5. participa en la reducción en árbol binario de las estadísticas globales.

Uso:  python -m paralelo.sir_paralelo --procesos 4
"""
import multiprocessing as mp
import queue
import time
import traceback
from multiprocessing import shared_memory

import numpy as np

from comun import io_util
from comun.modelo import (N_STATS, Parametros, completar, crear_poblacion,
                          estadisticas_iniciales, paso, tabla_contagio)

ESPERA_MAX = 600  # s; evita que el programa quede colgado si un proceso falla


# ------------------------------------------------------------- descomposición
def malla(n, alto, ancho):
    """Elige filas x columnas de procesos (lo más cuadrado posible)."""
    opciones = [(f, n // f) for f in range(1, n + 1)
                if n % f == 0 and f <= alto and n // f <= ancho]
    if not opciones:
        raise ValueError(f"no se puede dividir una grilla {alto}x{ancho} en {n} bloques")
    return min(opciones, key=lambda o: (abs(o[0] - o[1]), -o[0]))


def cortes(largo, partes):
    return [largo * i // partes for i in range(partes + 1)]


# ------------------------------------------------------------ memoria compartida
class Compartidos:
    """Conjunto de arreglos NumPy en memoria compartida."""

    def __init__(self, especificacion, crear):
        self.bloques, self.arr, self.nombres = [], {}, {}
        for clave, (nombre, forma, tipo) in especificacion.items():
            nbytes = max(1, int(np.prod(forma)) * np.dtype(tipo).itemsize)
            if crear:
                shm = shared_memory.SharedMemory(create=True, size=nbytes)
            else:
                shm = shared_memory.SharedMemory(name=nombre)
            self.bloques.append(shm)
            self.arr[clave] = np.ndarray(forma, dtype=tipo, buffer=shm.buf)
            self.nombres[clave] = (shm.name, forma, tipo)

    def cerrar(self, borrar=False):
        self.arr.clear()
        for shm in self.bloques:
            shm.close()
            if borrar:
                shm.unlink()


# ------------------------------------------------------------- celdas fantasma
# Buzón: bordes[paridad, proceso, lado, posición]
ARRIBA, ABAJO, IZQ, DER = 0, 1, 2, 3


def publicar_bordes(local, buzon, rango):
    interior = local[1:-1, 1:-1]
    h, w = interior.shape
    buzon[rango, ARRIBA, :w] = interior[0]
    buzon[rango, ABAJO, :w] = interior[-1]
    buzon[rango, IZQ, :h] = interior[:, 0]
    buzon[rango, DER, :h] = interior[:, -1]


def leer_fantasmas(local, buzon, fila, col, nf, nc, xs):
    """Llena el borde fantasma con los bordes de los 8 vecinos (4 lados + 4 esquinas)."""
    h, w = local.shape[0] - 2, local.shape[1] - 2
    r = fila * nc + col
    if fila > 0:
        local[0, 1:-1] = buzon[r - nc, ABAJO, :w]
    if fila < nf - 1:
        local[-1, 1:-1] = buzon[r + nc, ARRIBA, :w]
    if col > 0:
        local[1:-1, 0] = buzon[r - 1, DER, :h]
    if col < nc - 1:
        local[1:-1, -1] = buzon[r + 1, IZQ, :h]
    # Esquinas: pertenecen al vecino diagonal
    if col > 0:
        w_izq = xs[col] - xs[col - 1]
        if fila > 0:
            local[0, 0] = buzon[r - nc - 1, ABAJO, w_izq - 1]
        if fila < nf - 1:
            local[-1, 0] = buzon[r + nc - 1, ARRIBA, w_izq - 1]
    if col < nc - 1:
        if fila > 0:
            local[0, -1] = buzon[r - nc + 1, ABAJO, 0]
        if fila < nf - 1:
            local[-1, -1] = buzon[r + nc + 1, ARRIBA, 0]


# ----------------------------------------------------------- reducción en árbol
def crear_arbol(n, ctx):
    """Tuberías de un árbol binomial: en O(log n) pasos el proceso 0 obtiene la suma."""
    hijos = [[] for _ in range(n)]
    padre = [None] * n
    salto = 1
    while salto < n:
        for r in range(0, n, 2 * salto):
            if r + salto < n:
                recibe, envia = ctx.Pipe(duplex=False)
                hijos[r].append(recibe)
                padre[r + salto] = envia
        salto *= 2
    return hijos, padre


def reducir(local, hijos, padre):
    total = local.copy()
    for tubo in hijos:
        if not tubo.poll(ESPERA_MAX):
            raise TimeoutError("un proceso hijo no respondió en la reducción")
        total += np.frombuffer(tubo.recv_bytes(), dtype=np.int64)
    if padre is not None:
        padre.send_bytes(total.tobytes())
    return total


# -------------------------------------------------------------------- proceso
def trabajador(rango, p, nf, nc, nombres, barrera, hijos, padre, dias_c, errores):
    mem = None
    try:
        mem = Compartidos(nombres, crear=False)
        g = mem.arr
        fila, col = divmod(rango, nc)
        ys, xs = cortes(p.alto, nf), cortes(p.ancho, nc)
        y0, y1, x0, x1 = ys[fila], ys[fila + 1], xs[col], xs[col + 1]

        # Copia privada del bloque; el borde fantasma exterior queda en S
        actual = np.zeros((y1 - y0 + 2, x1 - x0 + 2), dtype=np.uint8)
        actual[1:-1, 1:-1] = g["inicial"][y0:y1, x0:x1]
        nuevo = actual.copy()
        suscept = g["suscept"][y0:y1, x0:x1].copy()
        # Los casos índice no cambian: su borde fantasma se copia una sola vez
        indice = np.pad(g["indice"], 1)[y0:y1 + 2, x0:x1 + 2].copy()
        tabla = tabla_contagio(p.beta)

        m = io_util.paso_muestreo(p)
        posicion = {d: i for i, d in enumerate(dias_c)}
        fy, fx = (-y0) % m, (-x0) % m      # primer punto de muestreo dentro del bloque

        def guardar_cuadro(i, interior):
            parte = interior[fy::m, fx::m]
            cy, cx = (y0 + fy) // m, (x0 + fx) // m
            g["cuadros"][i, cy:cy + parte.shape[0], cx:cx + parte.shape[1]] = parte

        if 0 in posicion:
            guardar_cuadro(posicion[0], actual[1:-1, 1:-1])

        barrera.wait(ESPERA_MAX)
        t0 = time.perf_counter()
        for dia in range(1, p.dias + 1):
            buzon = g["bordes"][dia % 2]    # dos buzones alternos: una sola barrera por día
            publicar_bordes(actual, buzon, rango)
            barrera.wait(ESPERA_MAX)
            leer_fantasmas(actual, buzon, fila, col, nf, nc, xs)

            local = paso(actual, nuevo, indice, suscept, tabla, p, dia, y0, x0)
            actual, nuevo = nuevo, actual

            total = reducir(local, hijos, padre)
            if rango == 0:
                g["stats"][dia] = total
            if dia in posicion:
                guardar_cuadro(posicion[dia], actual[1:-1, 1:-1])
        barrera.wait(ESPERA_MAX)
        if rango == 0:
            g["tiempo"][0] = time.perf_counter() - t0
        g["final"][y0:y1, x0:x1] = actual[1:-1, 1:-1]
        del g, buzon
    except BaseException:
        errores.put(f"proceso {rango}:\n{traceback.format_exc()}")
        barrera.abort()
        raise
    finally:
        if mem is not None:
            try:
                mem.cerrar()
            except BufferError:
                pass


# ------------------------------------------------------------------- principal
def simular(p: Parametros, procesos=4, cuadros_cada=0, poblacion=None, bloques=None):
    t_inicio = time.perf_counter()
    nf, nc = bloques if bloques else malla(procesos, p.alto, p.ancho)
    if nf * nc != procesos or nf > p.alto or nc > p.ancho:
        raise ValueError("la malla de bloques no es compatible")
    estado, suscept, indice = poblacion if poblacion is not None else crear_poblacion(p)

    m = io_util.paso_muestreo(p)
    dias_c = io_util.dias_con_cuadro(p, cuadros_cada)
    forma = (p.alto, p.ancho)
    lado = max(-(-p.alto // nf), -(-p.ancho // nc))
    espec = {
        "inicial": (None, forma, "uint8"),
        "final": (None, forma, "uint8"),
        "suscept": (None, forma, "float32"),
        "indice": (None, forma, "bool"),
        "bordes": (None, (2, procesos, 4, lado), "uint8"),
        "stats": (None, (p.dias + 1, N_STATS), "int64"),
        "tiempo": (None, (1,), "float64"),
        "cuadros": (None, (len(dias_c), len(range(0, p.alto, m)), len(range(0, p.ancho, m))), "uint8"),
    }
    mem = Compartidos(espec, crear=True)
    hijos_proc = []
    try:
        mem.arr["inicial"][:] = estado
        mem.arr["suscept"][:] = suscept
        mem.arr["indice"][:] = indice
        mem.arr["stats"][:] = 0
        mem.arr["stats"][0] = estadisticas_iniciales(estado)

        ctx = mp.get_context("spawn")          # igual en Windows, Linux y macOS
        barrera = ctx.Barrier(procesos)
        errores = ctx.Queue()
        hijos, padre = crear_arbol(procesos, ctx)
        for r in range(procesos):
            pr = ctx.Process(target=trabajador, args=(
                r, p, nf, nc, mem.nombres, barrera, hijos[r], padre[r], dias_c, errores))
            pr.start()
            hijos_proc.append(pr)

        while any(pr.is_alive() for pr in hijos_proc):
            if any(pr.exitcode not in (None, 0) for pr in hijos_proc):
                break
            time.sleep(0.005)
        if any(pr.exitcode not in (None, 0) for pr in hijos_proc):
            try:
                detalle = errores.get(timeout=5)
            except queue.Empty:
                detalle = "un proceso terminó inesperadamente"
            raise RuntimeError(detalle)

        res = {
            "stats": completar(mem.arr["stats"].copy(), p),
            "final": mem.arr["final"].copy(),
            "tiempo_calculo": float(mem.arr["tiempo"][0]),
            "cuadros": mem.arr["cuadros"].copy() if dias_c else None,
            "dias_cuadros": np.array(dias_c),
            "procesos": procesos,
            "bloques": [nf, nc],
        }
    finally:
        for pr in hijos_proc:
            if pr.is_alive():
                pr.terminate()
            pr.join()
        mem.cerrar(borrar=True)
    res["tiempo_total"] = time.perf_counter() - t_inicio
    return res


def main():
    a = io_util.parser_base("SIR en grilla 2-D, versión paralela (bloques + ghost-cells)")
    a.add_argument("--procesos", "-n", type=int, default=4)
    args = a.parse_args()
    p = io_util.parametros_de(args)
    res = simular(p, args.procesos, args.cuadros_cada)
    datos = io_util.guardar(args.salida or io_util.RESULTADOS / f"paralelo_{args.procesos}", p, res)
    print("Simulación PARALELA terminada")
    io_util.imprimir(datos)


if __name__ == "__main__":
    main()
