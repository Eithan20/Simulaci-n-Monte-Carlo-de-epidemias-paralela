"""Ejecuta pruebas, simulaciones, experimentos y animación.   Uso:  python ejecutar_todo.py"""
import subprocess
import sys
from pathlib import Path

PASOS = [
    ["-m", "unittest", "-v", "pruebas.test_validacion"],
    ["-m", "secuencial.sir_secuencial"],
    ["-m", "paralelo.sir_paralelo", "--procesos", "4"],
    ["-m", "experimentos.benchmark", "--repeticiones", "5"],
    ["-m", "experimentos.montecarlo", "--replicas", "30"],
    ["-m", "experimentos.animacion", "--procesos", "4"],
]

for paso in PASOS:
    print("\n>>> python " + " ".join(paso), flush=True)
    subprocess.run([sys.executable] + paso, cwd=Path(__file__).parent, check=True)
print("\nListo. Revisa la carpeta resultados/")
