"""Orquesta el experimento: datos -> limpieza -> entrenamiento -> evaluación -> resultados."""
import re
import unicodedata

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import export_text

from config import (ARCHIVO_DATOS, COL_OBJETIVO, DATOS_DIR, MODELOS_DIR, N_FOLDS,
                    RESULTADOS_DIR, SEMILLA)
from evaluacion import calcular_metricas, graficar_comparacion
from generar_datos import generar_dataset, guardar_dataset
from modelos import construir_modelos
from preprocesamiento import cargar_datos, dividir, limpiar, quitar_sesgo, separar_xy


def nombre_archivo(nombre_modelo: str) -> str:
    s = unicodedata.normalize("NFKD", nombre_modelo).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_") + ".joblib"


def preparar_datos(seed: int = SEMILLA):
    if not ARCHIVO_DATOS.exists():
        guardar_dataset(generar_dataset(seed), ARCHIVO_DATOS)
    df, reporte = limpiar(cargar_datos())
    train, test = dividir(df, seed)
    return df, train, test, reporte


def modelos_existen() -> bool:
    return all((MODELOS_DIR / nombre_archivo(n)).exists() for n in construir_modelos())


def validacion_cruzada(modelo, train: pd.DataFrame) -> pd.DataFrame:
    """Validación cruzada estratificada. El sesgo se quita dentro de cada fold."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEMILLA)
    filas = []
    for idx_tr, idx_va in skf.split(train, train[COL_OBJETIVO]):
        X_tr, y_tr = separar_xy(quitar_sesgo(train.iloc[idx_tr]))
        X_va, y_va = separar_xy(train.iloc[idx_va])
        m = clone(modelo).fit(X_tr, y_tr)
        filas.append(calcular_metricas(
            y_va, m.predict(X_va), m.predict_proba(X_va)[:, 1],
            train.iloc[idx_va]["horas_hasta_rotura"].values))
    return pd.DataFrame(filas)


def ejecutar_experimento(verbose: bool = True) -> dict:
    for carpeta in (DATOS_DIR, MODELOS_DIR, RESULTADOS_DIR):
        carpeta.mkdir(parents=True, exist_ok=True)

    df, train, test, reporte = preparar_datos()
    if verbose:
        print("Limpieza:", reporte)
        print(f"Entrenamiento: {len(train)} filas | Prueba: {len(test)} filas | "
              f"Prevalencia de roturas: {df[COL_OBJETIVO].mean():.2%}")

    train_bal = quitar_sesgo(train)
    X_tr, y_tr = separar_xy(train_bal)
    X_te, y_te = separar_xy(test)
    horas_te = test["horas_hasta_rotura"].values
    if verbose:
        print(f"Tras quitar sesgo (sobremuestreo): {len(train_bal)} filas de entrenamiento")

    filas_prueba, filas_cv, entrenados = [], [], {}
    for nombre, base in construir_modelos().items():
        if verbose:
            print(f"\nEntrenando y evaluando: {nombre}")
        cv = validacion_cruzada(base, train)
        fila_cv = {"modelo": nombre}
        for met in ["precision", "recall", "f1", "auc_roc"]:
            fila_cv[f"{met}_media"] = cv[met].mean()
            fila_cv[f"{met}_desv"] = cv[met].std()
        filas_cv.append(fila_cv)

        m = clone(base).fit(X_tr, y_tr)
        entrenados[nombre] = m
        joblib.dump(m, MODELOS_DIR / nombre_archivo(nombre))

        met = calcular_metricas(y_te, m.predict(X_te), m.predict_proba(X_te)[:, 1], horas_te)
        filas_prueba.append({"modelo": nombre, **met})
        if verbose:
            print(f"  F1={met['f1']:.3f}  Precisión={met['precision']:.3f}  "
                  f"Recall={met['recall']:.3f}  AUC={met['auc_roc']:.3f}")

    df_prueba = pd.DataFrame(filas_prueba)
    df_prueba.to_csv(RESULTADOS_DIR / "metricas_prueba.csv", index=False, encoding="utf-8")
    pd.DataFrame(filas_cv).to_csv(RESULTADOS_DIR / "validacion_cruzada.csv",
                                  index=False, encoding="utf-8")
    graficar_comparacion(df_prueba)

    arbol = entrenados["Árbol de decisión (reglas)"]
    nombres = list(arbol.named_steps["prep"].get_feature_names_out())
    reglas = export_text(arbol.named_steps["clf"], feature_names=nombres)
    (RESULTADOS_DIR / "reglas_arbol.txt").write_text(reglas, encoding="utf-8")

    mejor = df_prueba.sort_values("f1", ascending=False).iloc[0]["modelo"]
    if verbose:
        print(f"\nMejor modelo por F1 en prueba: {mejor}")
        print(f"Resultados guardados en: {RESULTADOS_DIR}")
    return {"metricas": df_prueba, "mejor": mejor, "reporte": reporte}
