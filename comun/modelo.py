"""Modelo SIR estocástico en grilla 2-D. Lo usan la versión secuencial y la paralela.

Cada celda es una persona. Estados:
    S (0) susceptible, I (1) infectado, R (2) recuperado, D (3) fallecido
(en el modelo SIR clásico, R + D forman el grupo de "removidos").
"""
from dataclasses import dataclass, asdict

import numpy as np

S, I, R, D = 0, 1, 2, 3

# Columnas de las estadísticas diarias (todas enteras para que la suma sea exacta)
COLUMNAS = ["S", "I", "R", "D", "nuevos", "infectados_acumulados", "sec_indice_x840"]
N_STATS = len(COLUMNAS)
ESCALA = 840        # mcm(1..8): permite repartir un contagio entre k vecinos sin decimales
FILAS_TROZO = 64    # la grilla se procesa por trozos de filas (aprovecha la caché)


@dataclass(frozen=True)
class Parametros:
    alto: int = 1000
    ancho: int = 1000
    dias: int = 365
    beta: float = 0.06       # prob. diaria de contagio por cada vecino infectado
    gamma: float = 0.10      # prob. diaria de recuperarse
    mu: float = 0.002        # prob. diaria de morir
    iniciales: int = 100     # casos índice
    variacion: float = 0.5   # susceptibilidad individual en [1-v, 1+v]
    semilla: int = 12345

    def __post_init__(self):
        if self.alto < 1 or self.ancho < 1 or self.dias < 0:
            raise ValueError("alto y ancho deben ser >= 1 y dias >= 0")
        if not 0 <= self.beta <= 1 or self.gamma < 0 or self.mu < 0 or self.gamma + self.mu > 1:
            raise ValueError("se requiere 0<=beta<=1, gamma>=0, mu>=0 y gamma+mu<=1")
        if not 0 <= self.iniciales <= self.alto * self.ancho:
            raise ValueError("iniciales fuera de rango")

    def dict(self):
        return asdict(self)


# ---------------------------------------------------------------- aleatoriedad
def _mezclar(z):
    """Finalizador de SplitMix64 (opera en el sitio sobre un arreglo uint64)."""
    z ^= z >> np.uint64(30)
    z *= np.uint64(0xBF58476D1CE4E5B9)
    z ^= z >> np.uint64(27)
    z *= np.uint64(0x94D049BB133111EB)
    z ^= z >> np.uint64(31)
    return z


def uniformes(semilla, flujo, indices):
    """Números uniformes en [0,1) que dependen SOLO de (semilla, flujo, índice de celda).

    Como no hay un generador con estado, el resultado no depende del orden de
    cálculo ni de cuántos procesos haya: por eso secuencial == paralelo.
    """
    clave = np.array([(semilla * 0x9E3779B97F4A7C15 + flujo * 0xD1B54A32D192ED03
                       + 0x2545F4914F6CDD1D) % 2**64], dtype=np.uint64)
    clave = _mezclar(clave)
    z = indices * np.uint64(0x9E3779B97F4A7C15)
    z += clave
    z = _mezclar(z)
    return (z >> np.uint64(11)).astype(np.float64) * (1.0 / 2**53)


# ---------------------------------------------------------- población inicial
def crear_poblacion(p):
    """Matriz de población aleatoria: estados iniciales, susceptibilidad y casos índice."""
    rng = np.random.default_rng(p.semilla)
    n = p.alto * p.ancho
    estado = np.full(n, S, dtype=np.uint8)
    elegidos = rng.choice(n, size=p.iniciales, replace=False)
    estado[elegidos] = I
    suscept = rng.uniform(1 - p.variacion, 1 + p.variacion, size=n).astype(np.float32)
    indice = (estado == I)
    forma = (p.alto, p.ancho)
    return estado.reshape(forma), suscept.reshape(forma), indice.reshape(forma)


def tabla_contagio(beta):
    """p(k) = 1 - (1 - beta)^k para k = 0..8 vecinos infectados."""
    return 1.0 - (1.0 - beta) ** np.arange(9)


def _vecinos(m):
    """Suma de los 8 vecinos de cada celda interior de m (con borde fantasma de 1)."""
    vert = m[:-2] + m[1:-1] + m[2:]
    return vert[:, :-2] + vert[:, 1:-1] + vert[:, 2:] - m[1:-1, 1:-1]


# --------------------------------------------------------- actualización diaria
def paso(actual, nuevo, indice, suscept, tabla, p, dia, fila0=0, col0=0):
    """Calcula el día `dia` de un bloque.

    actual, nuevo, indice: arreglos (h+2, w+2) con celdas fantasma.
    suscept: (h, w). fila0, col0: posición global del bloque.
    Devuelve las estadísticas locales (vector int64 de largo N_STATS).
    """
    h, w = suscept.shape
    cuenta = np.zeros(4, dtype=np.int64)
    nuevos = secundarios = 0
    columnas = np.arange(col0, col0 + w, dtype=np.uint64)

    for a in range(0, h, FILAS_TROZO):
        b = min(a + FILAS_TROZO, h)
        trozo = actual[a:b + 2]
        centro = trozo[1:-1, 1:-1]
        infectado = (trozo == I).view(np.uint8)
        k = _vecinos(infectado)

        filas = np.arange(fila0 + a, fila0 + b, dtype=np.uint64)
        ids = filas[:, None] * np.uint64(p.ancho) + columnas[None, :]
        u = uniformes(p.semilla, dia, ids)

        contagio = (centro == S) & (u < tabla[k] * suscept[a:b])
        es_i = centro == I
        muere = es_i & (u < p.mu)
        sana = es_i & ~muere & (u < p.mu + p.gamma)

        salida = nuevo[a + 1:b + 1, 1:-1]
        salida[:] = centro
        salida[contagio] = I
        salida[muere] = D
        salida[sana] = R

        cuenta += np.bincount(salida.ravel(), minlength=4)
        n = int(np.count_nonzero(contagio))
        nuevos += n
        if n:
            # Contagios atribuibles a los casos índice (para medir R0 directamente)
            k_idx = _vecinos(infectado & indice[a:b + 2].view(np.uint8))
            ki = k_idx[contagio].astype(np.int64)
            secundarios += int(np.sum(ki * ESCALA // k[contagio].astype(np.int64)))

    est = np.zeros(N_STATS, dtype=np.int64)
    est[:4] = cuenta
    est[4] = nuevos
    est[6] = secundarios
    return est


def estadisticas_iniciales(estado):
    est = np.zeros(N_STATS, dtype=np.int64)
    est[:4] = np.bincount(estado.ravel(), minlength=4)
    return est


def completar(stats, p):
    """Rellena los infectados acumulados (casos índice + suma de contagios nuevos)."""
    stats[:, 5] = p.iniciales + np.cumsum(stats[:, 4])
    return stats


# ------------------------------------------------------------------------- R0
def r0_teorico(p):
    """R0 = 8 * T, con T = prob. de que un infectado contagie a un vecino antes de dejar de estarlo."""
    q = p.gamma + p.mu
    if p.beta == 0:
        return 0.0
    return 8 * p.beta / (1 - (1 - p.beta) * (1 - q))


def r0_medido(stats, p):
    """Promedio de contagios secundarios causados por cada caso índice."""
    if p.iniciales == 0:
        return 0.0
    return float(stats[:, 6].sum()) / ESCALA / p.iniciales


def resumen(stats, p):
    pico = int(np.argmax(stats[:, 1]))
    sin = np.flatnonzero(stats[:, 1] == 0)
    return {
        "pico_infectados": int(stats[pico, 1]),
        "dia_pico": pico,
        "infectados_acumulados": int(stats[-1, 5]),
        "tasa_ataque": float(stats[-1, 5]) / (p.alto * p.ancho),
        "recuperados": int(stats[-1, 2]),
        "fallecidos": int(stats[-1, 3]),
        "duracion_dias": int(sin[0]) if sin.size else None,
        "R0_medido": r0_medido(stats, p),
        "R0_teorico": r0_teorico(p),
    }
