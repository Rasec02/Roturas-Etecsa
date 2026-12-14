"""Punto de entrada del experimento: ejecuta todo el flujo y guarda resultados.

Uso:  python experimento.py
"""
from pipeline import ejecutar_experimento

if __name__ == "__main__":
    ejecutar_experimento(verbose=True)
