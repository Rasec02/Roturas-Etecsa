"""Interfaz web (Flask) para probar los modelos.

Uso:  python app.py   ->  abrir http://127.0.0.1:5000
"""
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

from config import (BASE_DIR, COLS_CATEGORICAS, COLS_NUMERICAS, CAUSAS, MODELOS_DIR,
                    RESULTADOS_DIR, SEVERIDADES, TIPOS_ALARMA, URGENCIAS, ZONAS)
from evaluacion import nivel_riesgo, ranking_riesgo
from modelos import construir_modelos
from pipeline import ejecutar_experimento, modelos_existen, nombre_archivo, preparar_datos

app = Flask(__name__, static_folder=str(BASE_DIR / "static"), static_url_path="/static")

if not modelos_existen():
    print("Primera ejecución: entrenando modelos (puede tardar un minuto)...")
    ejecutar_experimento(verbose=True)

MODELOS = {n: joblib.load(MODELOS_DIR / nombre_archivo(n)) for n in construir_modelos()}
_, _, TEST, _ = preparar_datos()

CAMPOS = {
    "tipo_alarma": TIPOS_ALARMA,
    "causa_probable": CAUSAS,
    "severidad": SEVERIDADES,
    "zona": ZONAS,
    "urgencia": URGENCIAS,
}


def leer_entrada(datos) -> dict:
    """Valida la entrada del usuario. Lanza ValueError con un mensaje claro si algo falla."""
    entrada = {}
    for campo, opciones in CAMPOS.items():
        valor = str(datos.get(campo, "")).strip()
        if valor not in opciones:
            raise ValueError(f"Valor no válido para {campo}: '{valor}'.")
        entrada[campo] = valor
    try:
        rep = int(datos.get("repeticiones", 0))
    except (TypeError, ValueError):
        raise ValueError("Las repeticiones deben ser un número entero.")
    if not 0 <= rep <= 50:
        raise ValueError("Las repeticiones deben estar entre 0 y 50.")
    entrada["repeticiones"] = rep
    return entrada


def predecir_todos(entrada: dict) -> list:
    X = pd.DataFrame([entrada])[COLS_CATEGORICAS + COLS_NUMERICAS]
    salida = []
    for nombre, modelo in MODELOS.items():
        p = float(modelo.predict_proba(X)[0, 1])
        salida.append({"modelo": nombre, "probabilidad": round(p, 4), "nivel": nivel_riesgo(p)})
    return salida


@app.route("/resultados/<path:archivo>")
def resultados_archivo(archivo):
    """Sirve las gráficas y tablas generadas por el experimento."""
    return send_from_directory(RESULTADOS_DIR, archivo)


@app.route("/", methods=["GET", "POST"])
def inicio():
    ctx = {"campos": CAMPOS, "entrada": {"repeticiones": 0}, "error": None,
           "resultados": None, "promedio": 0.0, "nivel_promedio": "Bajo"}
    if request.method == "POST":
        try:
            entrada = leer_entrada(request.form)
            ctx["entrada"] = entrada
            ctx["resultados"] = predecir_todos(entrada)
            ctx["promedio"] = sum(r["probabilidad"] for r in ctx["resultados"]) / len(ctx["resultados"])
            ctx["nivel_promedio"] = nivel_riesgo(ctx["promedio"])
        except ValueError as e:
            ctx["error"] = str(e)
    return render_template("index.html", **ctx)


@app.route("/ranking")
def ranking():
    nombres = list(MODELOS)
    modelo = request.args.get("modelo", nombres[0])
    if modelo not in MODELOS:
        modelo = nombres[0]
    tabla = ranking_riesgo(MODELOS[modelo], TEST, top=20)
    return render_template("ranking.html", modelos=nombres, modelo=modelo,
                           tabla=tabla.to_dict("records"))


@app.route("/experimento")
def experimento():
    ruta_m = RESULTADOS_DIR / "metricas_prueba.csv"
    ruta_cv = RESULTADOS_DIR / "validacion_cruzada.csv"
    ruta_r = RESULTADOS_DIR / "reglas_arbol.txt"
    metricas = pd.read_csv(ruta_m).round(4).to_dict("records") if ruta_m.exists() else []
    cv = pd.read_csv(ruta_cv).round(4).to_dict("records") if ruta_cv.exists() else []
    reglas = ruta_r.read_text(encoding="utf-8") if ruta_r.exists() else ""
    mejor_fila = max(metricas, key=lambda f: f["f1"]) if metricas else None
    mejor = mejor_fila["modelo"] if mejor_fila else "-"
    return render_template("experimento.html", metricas=metricas, cv=cv,
                           reglas=reglas, mejor=mejor, mejor_fila=mejor_fila)


@app.route("/api/predecir", methods=["POST"])
def api_predecir():
    datos = request.get_json(silent=True) or {}
    try:
        entrada = leer_entrada(datos)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"entrada": entrada, "predicciones": predecir_todos(entrada)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
