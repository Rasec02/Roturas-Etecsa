# Predictor de roturas en la red de transmisión (ETECSA)

Proyecto experimental para la asignatura de Inteligencia Artificial. Compara cuatro
modelos de clasificación supervisada para predecir qué equipos tienen mayor
probabilidad de romperse en las próximas 24 horas, a partir de sus alarmas.

## Estructura

| Archivo | Función |
|---|---|
| `config.py` | Parámetros centrales: semilla, rutas, categorías, umbrales |
| `generar_datos.py` | Genera alarmas sintéticas y anonimizadas (hash con sal) |
| `preprocesamiento.py` | Recolección, quitar sesgo (sobremuestreo), limpieza y división |
| `modelos.py` | Los cuatro modelos comparados |
| `evaluacion.py` | Métricas, ranking de riesgo y gráfica |
| `pipeline.py` | Orquesta el experimento completo |
| `experimento.py` | Punto de entrada del experimento |
| `app.py` | Interfaz web Flask para probar los modelos |
| `templates/` | Plantillas HTML de la web |
| `datos/`, `modelos/`, `resultados/` | Se generan al ejecutar |

## Modelos comparados

1. **Regresión logística**: modelo lineal probabilístico; referencia base de la clasificación supervisada.
2. **Árbol de decisión**: produce reglas si-entonces explícitas e interpretables (profundidad máxima 6).
3. **Random Forest**: conjunto de 200 árboles; reduce la varianza de un árbol individual.
4. **Red neuronal (MLP)**: perceptrón multicapa de dos capas ocultas (32 y 16 neuronas) con parada temprana.

## Metodología

- **Datos**: 150 equipos y un año de alarmas sintéticas. Cada alarma tiene fecha, equipo anonimizado, tipo, causa, severidad, zona, urgencia y repeticiones en 72 h.
- **Etiqueta**: `rotura_proxima = 1` si el equipo se rompe en las 24 horas posteriores a la alarma.
- **Quitar sesgo**: sobremuestreo de la clase minoritaria, aplicado solo al entrenamiento.
- **Limpieza**: eliminación de duplicados, imputación de causas vacías como "Desconocida", validación de categorías y recorte de rangos.
- **Evaluación**: partición 80/20 estratificada más validación cruzada de 5 folds.
- **Métricas**: precisión, recall, F1, AUC-ROC, falsas alarmas y anticipación media (horas antes de la rotura en los aciertos).

## Instalación y ejecución en Windows

### Opción rápida
Haz doble clic en `run.bat`. Crea el entorno, instala dependencias, ejecuta el experimento y abre la web.

### Opción manual (PowerShell o CMD)
```bat
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python experimento.py
python app.py
```
Luego abre **http://127.0.0.1:5000** en el navegador.

Requisito: Python 3.10 o superior (https://www.python.org/downloads/, marcar "Add python.exe to PATH").

## Uso de la web

- **Predicción**: introduce una alarma y compara la probabilidad que da cada modelo.
- **Ranking de riesgo**: lista los equipos con mayor riesgo medio según el modelo elegido, junto con la tasa de roturas reales observada para validarlo.
- **Experimento**: tabla de métricas, validación cruzada, gráfica y reglas del árbol.

También existe una API: `POST /api/predecir` con un JSON como
`{"tipo_alarma": "Energía", "causa_probable": "Fallo de fuente", "severidad": "crítica", "zona": "Z3", "urgencia": "alta", "repeticiones": 4}`.

## Notas

- Los datos son sintéticos y anonimizados; no contienen información real de ETECSA.
- Los resultados se reproducen gracias a la semilla fija (`SEMILLA = 42` en `config.py`).
