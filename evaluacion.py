"""Métricas del problema, ranking de riesgo por equipo y gráficas de comparación."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from config import RESULTADOS_DIR, UMBRAL_RIESGO_ALTO, UMBRAL_RIESGO_MEDIO
from preprocesamiento import separar_xy


def calcular_metricas(y_true, y_pred, y_prob, horas=None) -> dict:
    """Métricas sugeridas en el documento: precisión/recall de roturas,
    anticipación media (horas antes) y falsas alarmas."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m = {
        "exactitud": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc_roc": roc_auc_score(y_true, y_prob),
        "falsas_alarmas": int(fp),
        "tasa_falsas_alarmas": fp / (fp + tn) if (fp + tn) else 0.0,
        "roturas_detectadas": int(tp),
        "roturas_no_detectadas": int(fn),
    }
    if horas is not None:
        horas = np.asarray(horas, dtype=float)
        mascara = (y_true == 1) & (y_pred == 1) & ~np.isnan(horas)
        m["anticipacion_media_h"] = float(horas[mascara].mean()) if mascara.any() else 0.0
    return m


def nivel_riesgo(probabilidad: float) -> str:
    if probabilidad >= UMBRAL_RIESGO_ALTO:
        return "Alto"
    if probabilidad >= UMBRAL_RIESGO_MEDIO:
        return "Medio"
    return "Bajo"


def ranking_riesgo(modelo, df: pd.DataFrame, top: int = 20) -> pd.DataFrame:
    """Ranking de equipos: riesgo medio = promedio de probabilidades de sus alarmas.

    Incluye la tasa de roturas reales observadas para validar el ranking.
    """
    X, _ = separar_xy(df)
    d = df.assign(prob=modelo.predict_proba(X)[:, 1])
    g = d.groupby("equipo").agg(
        zona=("zona", "first"),
        alarmas=("prob", "size"),
        criticas=("severidad", lambda s: int((s == "crítica").sum())),
        prob_media=("prob", "mean"),
        tasa_roturas_reales=("rotura_proxima", "mean"),
    ).reset_index()
    g["nivel"] = g["prob_media"].map(nivel_riesgo)
    return g.sort_values("prob_media", ascending=False).head(top).reset_index(drop=True)


def graficar_comparacion(df_metricas: pd.DataFrame) -> None:
    """Guarda una gráfica de barras con precisión, recall, F1 y AUC por modelo."""
    metricas = ["precision", "recall", "f1", "auc_roc"]
    x = np.arange(len(df_metricas))
    ancho = 0.2
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, met in enumerate(metricas):
        ax.bar(x + (i - 1.5) * ancho, df_metricas[met], ancho, label=met)
    ax.set_xticks(x)
    ax.set_xticklabels(df_metricas["modelo"], rotation=10, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title("Comparación de modelos - conjunto de prueba")
    ax.legend()
    fig.tight_layout()
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTADOS_DIR / "comparacion_modelos.png", dpi=120)
    plt.close(fig)
