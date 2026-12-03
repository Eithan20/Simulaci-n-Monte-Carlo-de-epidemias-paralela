"""Validación con casos pequeños.   Uso:  python -m unittest -v pruebas.test_validacion"""
import unittest

import numpy as np

from comun.modelo import D, I, R, S, Parametros, crear_poblacion, r0_teorico, uniformes
from paralelo.sir_paralelo import simular as simular_par
from secuencial.sir_secuencial import simular as simular_seq

M = 2**64


def mezclar_py(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) % M
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) % M
    return z ^ (z >> 31)


def uniforme_py(semilla, flujo, i):
    clave = mezclar_py((semilla * 0x9E3779B97F4A7C15 + flujo * 0xD1B54A32D192ED03
                        + 0x2545F4914F6CDD1D) % M)
    return (mezclar_py((i * 0x9E3779B97F4A7C15 + clave) % M) >> 11) / 2**53


def referencia(p, poblacion):
    """Implementación ingenua, celda por celda, escrita aparte para contrastar."""
    estado, suscept, indice = poblacion
    actual = estado.tolist()
    historia, sec = [], 0.0
    for dia in range(1, p.dias + 1):
        nuevo = [fila[:] for fila in actual]
        nuevos = 0
        for y in range(p.alto):
            for x in range(p.ancho):
                u = uniforme_py(p.semilla, dia, y * p.ancho + x)
                if actual[y][x] == S:
                    k = k_idx = 0
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            yy, xx = y + dy, x + dx
                            if (dy or dx) and 0 <= yy < p.alto and 0 <= xx < p.ancho \
                                    and actual[yy][xx] == I:
                                k += 1
                                k_idx += bool(indice[yy, xx])
                    if u < (1 - (1 - p.beta) ** k) * suscept[y, x]:
                        nuevo[y][x] = I
                        nuevos += 1
                        sec += k_idx / k
                elif actual[y][x] == I:
                    if u < p.mu:
                        nuevo[y][x] = D
                    elif u < p.mu + p.gamma:
                        nuevo[y][x] = R
        actual = nuevo
        conteo = [sum(f.count(e) for f in actual) for e in (S, I, R, D)]
        historia.append(conteo + [nuevos])
    return np.array(actual), np.array(historia), sec


def poblacion_manual(lado, infectados):
    estado = np.zeros((lado, lado), dtype=np.uint8)
    for y, x in infectados:
        estado[y, x] = I
    return estado, np.ones((lado, lado), dtype=np.float32), estado == I


def poblacion_dos():
    estado = np.array([[I, S]], dtype=np.uint8)
    return estado, np.ones((1, 2), dtype=np.float32), estado == I


class CasosPequenos(unittest.TestCase):
    def test_generador_coincide_con_version_python(self):
        ids = np.arange(1000, dtype=np.uint64)
        u = uniformes(12345, 7, ids)
        self.assertTrue(all(u[i] == uniforme_py(12345, 7, i) for i in range(1000)))
        self.assertTrue(0.45 < u.mean() < 0.55)

    def test_contagio_seguro_crece_en_cuadrados(self):
        p = Parametros(alto=9, ancho=9, dias=4, beta=1, gamma=0, mu=0, iniciales=1, variacion=0)
        res = simular_seq(p, poblacion=poblacion_manual(9, [(4, 4)]))
        self.assertEqual(res["stats"][:, 1].tolist(), [1, 9, 25, 49, 81])
        self.assertEqual(res["stats"][1, 6], 8 * 840)      # el caso índice causó 8 contagios

    def test_sin_contagio(self):
        p = Parametros(alto=30, ancho=30, dias=40, beta=0, iniciales=20)
        st = simular_seq(p)["stats"]
        self.assertTrue((st[:, 4] == 0).all())
        self.assertEqual(int(st[-1, 5]), 20)

    def test_conservacion_y_monotonia(self):
        p = Parametros(alto=60, ancho=50, dias=80, beta=0.2, iniciales=5)
        st = simular_seq(p)["stats"]
        self.assertTrue((st[:, :4].sum(axis=1) == 3000).all())
        self.assertTrue((np.diff(st[:, 0]) <= 0).all())    # S nunca sube
        self.assertTrue((np.diff(st[:, 3]) >= 0).all())    # D nunca baja
        self.assertTrue((st[:, 5] == 3000 - st[:, 0]).all())

    def test_igual_a_referencia_celda_por_celda(self):
        p = Parametros(alto=17, ancho=23, dias=40, beta=0.15, gamma=0.12, mu=0.03,
                       iniciales=4, semilla=99)
        pob = crear_poblacion(p)
        res = simular_seq(p, poblacion=pob)
        final, hist, sec = referencia(p, pob)
        np.testing.assert_array_equal(res["final"], final)
        np.testing.assert_array_equal(res["stats"][1:, :5], hist)
        self.assertAlmostEqual(res["stats"][:, 6].sum() / 840, sec, places=9)

    def test_probabilidades_empiricas(self):
        # un infectado rodeado de 8 susceptibles: se esperan 8*beta contagios el día 1
        total = 0
        for s in range(3000):
            p = Parametros(alto=3, ancho=3, dias=1, beta=0.2, gamma=0, mu=0,
                           iniciales=1, variacion=0, semilla=s)
            total += simular_seq(p, poblacion=poblacion_manual(3, [(1, 1)]))["stats"][1, 4]
        self.assertAlmostEqual(total / 3000, 1.6, delta=0.08)
        # todos infectados: fracciones de recuperados y fallecidos
        p = Parametros(alto=200, ancho=200, dias=1, beta=0, gamma=0.3, mu=0.1, iniciales=40000)
        st = simular_seq(p)["stats"][1]
        self.assertAlmostEqual(st[2] / 40000, 0.3, delta=0.01)
        self.assertAlmostEqual(st[3] / 40000, 0.1, delta=0.01)

    def test_transmisibilidad_usada_en_r0(self):
        # dos celdas: la prob. de que el caso índice contagie a su único vecino es R0/8
        n, exitos = 4000, 0
        for s in range(n):
            p = Parametros(alto=1, ancho=2, dias=80, beta=0.06, gamma=0.1, mu=0.002,
                           iniciales=1, variacion=0, semilla=s)
            exitos += simular_seq(p, poblacion=poblacion_dos())["stats"][-1, 5] - 1
        self.assertAlmostEqual(exitos / n, r0_teorico(p) / 8, delta=0.025)


class SecuencialIgualParalelo(unittest.TestCase):
    def comparar(self, p, procesos, bloques=None):
        a = simular_seq(p, cuadros_cada=5)
        b = simular_par(p, procesos, cuadros_cada=5, bloques=bloques)
        np.testing.assert_array_equal(a["final"], b["final"])
        np.testing.assert_array_equal(a["stats"], b["stats"])
        np.testing.assert_array_equal(a["cuadros"], b["cuadros"])

    def test_1_2_4_8_procesos(self):
        p = Parametros(alto=96, ancho=96, dias=60, beta=0.2, iniciales=12)
        for n in (1, 2, 4, 8):
            with self.subTest(procesos=n):
                self.comparar(p, n)

    def test_tamanos_irregulares_y_otras_mallas(self):
        # bloques de distinto tamaño, tiras horizontales/verticales y cuadros submuestreados
        p = Parametros(alto=1009, ancho=517, dias=25, beta=0.3, iniciales=900)
        for n, malla in ((3, (3, 1)), (3, (1, 3)), (6, (2, 3)), (9, (3, 3))):
            with self.subTest(malla=malla):
                self.comparar(p, n, malla)

    def test_cruce_de_esquinas(self):
        # contagio seguro desde el centro: debe atravesar las esquinas entre 4 bloques
        p = Parametros(alto=8, ancho=8, dias=5, beta=1, gamma=0, mu=0, iniciales=1, variacion=0)
        for celda in ((3, 3), (3, 4), (4, 3), (4, 4)):
            pob = poblacion_manual(8, [celda])
            a = simular_seq(p, poblacion=pob)
            b = simular_par(p, 4, poblacion=pob)
            np.testing.assert_array_equal(a["stats"], b["stats"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
