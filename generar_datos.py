"""Generador de alarmas sintéticas y anonimizadas.

Simula el gestor de alarmas de la Unidad de Transmisión: fecha, equipo, tipo,
causa probable, severidad, zona, urgencia y repeticiones. Los identificadores
de equipo se anonimizan con un hash con sal (no reversible) y las zonas se
codifican como Z1..Z8.
"""
import hashlib

import numpy as np
import pandas as pd

from config import (ARCHIVO_DATOS, CAUSAS, DIAS_HISTORIAL, HORIZONTE_HORAS, N_EQUIPOS,
                    SAL_ANONIMIZACION, SEMILLA, SEVERIDADES, TIPOS_ALARMA, URGENCIAS, ZONAS)


def anonimizar_equipo(id_real: str) -> str:
    """Convierte un identificador real en un código irreversible con sal."""
    digest = hashlib.sha256((SAL_ANONIMIZACION + id_real).encode("utf-8")).hexdigest()
    return "EQ-" + digest[:8].upper()


def _sigmoide(z):
    return 1.0 / (1.0 + np.exp(-z))


def generar_dataset(seed: int = SEMILLA) -> pd.DataFrame:
    """Genera el historial de alarmas con una etiqueta de rotura en el horizonte."""
    rng = np.random.default_rng(seed)
    inicio = pd.Timestamp("2025-12-01 00:00")
    filas = []

    for i in range(N_EQUIPOS):
        equipo = anonimizar_equipo(f"NODO-{i:04d}")   # identificador real simulado
        fragilidad = rng.beta(2, 5)                    # 0..1: la mayoría de equipos son sanos
        zona = rng.choice(ZONAS)
        n_alarmas = rng.poisson(15 + 90 * fragilidad)
        horas = np.sort(rng.uniform(0, DIAS_HISTORIAL * 24, n_alarmas))

        for j, t in enumerate(horas):
            tipo = rng.choice(TIPOS_ALARMA)
            causa = rng.choice(CAUSAS)

            p_sev = np.array([0.55 - 0.30 * fragilidad,
                              0.30 + 0.10 * fragilidad,
                              0.15 + 0.20 * fragilidad])
            severidad = rng.choice(SEVERIDADES, p=p_sev / p_sev.sum())

            if severidad == "crítica":
                urgencia = rng.choice(URGENCIAS, p=[0.05, 0.25, 0.70])
            elif severidad == "mayor":
                urgencia = rng.choice(URGENCIAS, p=[0.20, 0.50, 0.30])
            else:
                urgencia = rng.choice(URGENCIAS, p=[0.60, 0.30, 0.10])

            # Alarmas previas del mismo equipo en las últimas 72 h
            repeticiones = int(np.sum(horas[:j] >= t - 72))

            # Riesgo latente: combinación de factores + ruido
            z = (-3.0 + 2.5 * fragilidad
                 + 1.0 * (severidad == "mayor")
                 + 1.8 * (severidad == "crítica")
                 + 0.35 * min(repeticiones, 6)
                 + 0.6 * (tipo in ("Energía", "Temperatura"))
                 + 0.5 * (urgencia == "alta")
                 + rng.normal(0, 0.6))
            prob = _sigmoide(z)

            if rng.random() < prob:
                # Rotura posterior: las críticas avisan con menos antelación
                horas_hasta = rng.uniform(0.5, HORIZONTE_HORAS) * (0.5 if severidad == "crítica" else 1.0)
            elif rng.random() < 0.3:
                # Rotura posterior al horizonte: cuenta como negativo
                horas_hasta = rng.uniform(HORIZONTE_HORAS + 0.5, 96)
            else:
                horas_hasta = np.nan

            rotura = int(not np.isnan(horas_hasta) and horas_hasta <= HORIZONTE_HORAS)
            filas.append({
                "id_alarma": f"AL-{len(filas) + 1:06d}",
                "fecha": (inicio + pd.Timedelta(hours=float(t))).strftime("%Y-%m-%d %H:%M"),
                "equipo": equipo,
                "zona": zona,
                "tipo_alarma": tipo,
                "causa_probable": causa,
                "severidad": severidad,
                "urgencia": urgencia,
                "repeticiones": repeticiones,
                "horas_hasta_rotura": round(horas_hasta, 2) if not np.isnan(horas_hasta) else np.nan,
                "rotura_proxima": rotura,
            })

    df = pd.DataFrame(filas)

    # Ensuciar ligeramente los datos (1 % sin causa y 0.5 % duplicados) para demostrar la limpieza
    rng2 = np.random.default_rng(seed + 1)
    idx = rng2.choice(len(df), size=int(0.01 * len(df)), replace=False)
    df.loc[idx, "causa_probable"] = np.nan
    duplicados = df.sample(frac=0.005, random_state=seed)
    return pd.concat([df, duplicados], ignore_index=True)


def guardar_dataset(df: pd.DataFrame, ruta=ARCHIVO_DATOS) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False, encoding="utf-8")


if __name__ == "__main__":
    datos = generar_dataset()
    guardar_dataset(datos)
    print(f"Dataset generado: {len(datos)} filas en {ARCHIVO_DATOS}")
    print(f"Prevalencia de roturas próximas: {datos['rotura_proxima'].mean():.2%}")
