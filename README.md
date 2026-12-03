# Simulación Monte-Carlo de epidemias paralela

Modelo SIR estocástico en una grilla 2-D de 1000×1000 (1 millón de personas, una por celda)
durante 365 días, en versión secuencial y paralela.

## Requisitos
Python 3.9 o superior.

    pip install -r requirements.txt

## Ejecución rápida (desde la carpeta del proyecto)

    python ejecutar_todo.py

O paso a paso:

| Qué hace | Comando |
|---|---|
| Pruebas de validación | `python -m unittest -v pruebas.test_validacion` |
| Versión secuencial | `python -m secuencial.sir_secuencial` |
| Versión paralela | `python -m paralelo.sir_paralelo --procesos 4` |
| Strong scaling 1, 2, 4, 8 | `python -m experimentos.benchmark --repeticiones 5` |
| Monte-Carlo (30 réplicas) | `python -m experimentos.montecarlo --replicas 30 --procesos 8` |
| Animación lado a lado | `python -m experimentos.animacion --procesos 4` |

Para los tiempos: laptop enchufada, plan de energía en alto rendimiento y otros programas cerrados.

## Estructura

    comun/          modelo SIR, generador aleatorio y guardado (compartido)
    secuencial/     sir_secuencial.py
    paralelo/       sir_paralelo.py  (bloques 2-D, ghost-cells, reducción en árbol)
    pruebas/        validación con casos pequeños
    experimentos/   benchmark, Monte-Carlo y animación
    resultados/     CSV, gráficas, GIF y MP4

El núcleo del modelo está en `comun/` para que ambas versiones apliquen exactamente las mismas reglas.

## Parámetros (valores por defecto)

| Opción | Valor | Significado |
|---|---|---|
| `--tam` | 1000 | lado de la grilla |
| `--dias` | 365 | días simulados |
| `--beta` | 0.06 | probabilidad diaria de contagio por vecino infectado |
| `--gamma` | 0.10 | probabilidad diaria de recuperación |
| `--mu` | 0.002 | probabilidad diaria de muerte |
| `--iniciales` | 100 | casos índice |
| `--variacion` | 0.5 | susceptibilidad individual uniforme en [0.5, 1.5] |
| `--semilla` | 12345 | semilla (misma semilla = mismo resultado) |

Los parámetros son ilustrativos; no están calibrados con una enfermedad real.

## Datos
Se usan matrices de población aleatorias generadas por `crear_poblacion()`: estado inicial,
susceptibilidad de cada persona y posición de los casos índice.

## Salidas en `resultados/`
- `tiempos.csv` (cada corrida), `speedup.csv` (medianas) y `speedup.png`
- `*_diario.csv`: S, I, R, D, contagios nuevos, infectados acumulados y contagios de casos índice (×840)
- `*_resumen.json`: pico, tasa de ataque, R0 medido y teórico
- `montecarlo_*.csv` y `montecarlo.png`
- `brote_comparacion.gif` y `.mp4`

## Cómo funciona la versión paralela
1. La grilla se divide en bloques (2 → 2×1, 4 → 2×2, 8 → 4×2); cada proceso tiene su copia privada.
2. Cada bloque tiene un borde extra de 1 celda (ghost-cells).
3. Cada día los procesos publican sus bordes en memoria compartida, esperan en una barrera y leen
   los bordes de sus 8 vecinos (incluidas las esquinas).
4. Las estadísticas del día se suman con una reducción en árbol binario hasta el proceso 0.
5. Los números aleatorios dependen solo de (semilla, día, celda), así que el resultado es idéntico
   bit a bit con cualquier número de procesos.

## Problemas comunes
- Ejecutar siempre desde la carpeta raíz con `python -m ...` (si no, aparece `No module named comun`).
- Si falta ffmpeg para el MP4: `pip install imageio-ffmpeg`.
