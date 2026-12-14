"""Los cuatro modelos que se comparan en el experimento."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import COLS_CATEGORICAS, COLS_NUMERICAS, SEMILLA


def preprocesador() -> ColumnTransformer:
    """Codifica categorías (one-hot) y escala la variable numérica."""
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), COLS_CATEGORICAS),
        ("num", StandardScaler(), COLS_NUMERICAS),
    ])


def construir_modelos(seed: int = SEMILLA) -> dict:
    """Devuelve los 4 modelos sin entrenar.

    1. Regresión logística: modelo lineal probabilístico, base de la clasificación supervisada.
    2. Árbol de decisión: genera reglas explícitas si-entonces, interpretables.
    3. Random Forest: conjunto de árboles, reduce la varianza del árbol simple.
    4. Red neuronal (perceptrón multicapa): captura relaciones no lineales.
    """
    return {
        "Regresión logística": Pipeline([
            ("prep", preprocesador()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]),
        "Árbol de decisión (reglas)": Pipeline([
            ("prep", preprocesador()),
            ("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=seed)),
        ]),
        "Random Forest": Pipeline([
            ("prep", preprocesador()),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=10,
                                           min_samples_leaf=5, random_state=seed)),
        ]),
        "Red neuronal (MLP)": Pipeline([
            ("prep", preprocesador()),
            ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500,
                                  early_stopping=True, random_state=seed)),
        ]),
    }
