"""Pipeline de datos: recolección -> quitar sesgo -> limpieza, y división train/test."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

from config import (ARCHIVO_DATOS, COL_OBJETIVO, COLS_CATEGORICAS, COLS_NUMERICAS, CAUSAS,
                    SEMILLA, SEVERIDADES, TAMANO_PRUEBA, TIPOS_ALARMA, URGENCIAS, ZONAS)


def cargar_datos(ruta=ARCHIVO_DATOS) -> pd.DataFrame:
    """Recolección: lee el histórico de alarmas desde CSV."""
    return pd.read_csv(ruta, encoding="utf-8")


def limpiar(df: pd.DataFrame):
    """Limpieza: duplicados, valores vacíos, categorías inválidas y rangos.

    Devuelve el DataFrame limpio y un reporte con lo que se corrigió.
    """
    reporte = {"filas_originales": len(df)}
    df = df.drop_duplicates(subset="id_alarma").copy()
    reporte["duplicados_eliminados"] = reporte["filas_originales"] - len(df)

    reporte["causas_vacias_imputadas"] = int(df["causa_probable"].isna().sum())
    df["causa_probable"] = df["causa_probable"].fillna("Desconocida")

    for col in COLS_CATEGORICAS:
        df[col] = df[col].astype(str).str.strip()

    validos = (df["tipo_alarma"].isin(TIPOS_ALARMA) & df["severidad"].isin(SEVERIDADES)
               & df["urgencia"].isin(URGENCIAS) & df["zona"].isin(ZONAS))
    reporte["filas_invalidas_eliminadas"] = int((~validos).sum())
    df = df[validos].copy()

    df["repeticiones"] = pd.to_numeric(df["repeticiones"], errors="coerce").fillna(0).clip(0, 50)
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.dropna(subset=[COL_OBJETIVO])
    df[COL_OBJETIVO] = df[COL_OBJETIVO].astype(int)

    reporte["filas_finales"] = len(df)
    return df.reset_index(drop=True), reporte


def dividir(df: pd.DataFrame, seed: int = SEMILLA):
    """Divide en entrenamiento y prueba conservando la proporción de clases."""
    train, test = train_test_split(df, test_size=TAMANO_PRUEBA,
                                   stratify=df[COL_OBJETIVO], random_state=seed)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def quitar_sesgo(df_train: pd.DataFrame, seed: int = SEMILLA) -> pd.DataFrame:
    """Quitar sesgo de clase: sobremuestreo aleatorio de la clase minoritaria.

    Se aplica solo al conjunto de entrenamiento para no contaminar la evaluación.
    """
    mayoria = df_train[df_train[COL_OBJETIVO] == 0]
    minoria = df_train[df_train[COL_OBJETIVO] == 1]
    minoria_sob = resample(minoria, replace=True, n_samples=len(mayoria), random_state=seed)
    return pd.concat([mayoria, minoria_sob]).sample(frac=1, random_state=seed).reset_index(drop=True)


def separar_xy(df: pd.DataFrame):
    """Devuelve (X, y). X solo contiene variables de entrada, nunca la etiqueta ni horas_hasta_rotura."""
    return df[COLS_CATEGORICAS + COLS_NUMERICAS], df[COL_OBJETIVO].values
