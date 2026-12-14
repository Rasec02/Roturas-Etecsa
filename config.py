"""Configuración central del proyecto: rutas, semilla y parámetros del experimento."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATOS_DIR = BASE_DIR / "datos"
MODELOS_DIR = BASE_DIR / "modelos"
RESULTADOS_DIR = BASE_DIR / "resultados"
ARCHIVO_DATOS = DATOS_DIR / "alarmas_sinteticas.csv"

# Reproducibilidad
SEMILLA = 42

# Generación de datos sintéticos
N_EQUIPOS = 150
DIAS_HISTORIAL = 365
SAL_ANONIMIZACION = "ETECSA-PRI-2026"

# Problema
HORIZONTE_HORAS = 24          # Una rotura es "próxima" si ocurre en <= 24 h tras la alarma
TAMANO_PRUEBA = 0.2
N_FOLDS = 5

# Niveles de riesgo del ranking
UMBRAL_RIESGO_MEDIO = 0.40
UMBRAL_RIESGO_ALTO = 0.55

TIPOS_ALARMA = ["Energía", "Temperatura", "Enlace de fibra óptica",
                "Tarjeta/Hardware", "Comunicación", "Software"]
CAUSAS = ["Fallo de fuente", "Sobrecalentamiento", "Corte de fibra",
          "Degradación de componente", "Saturación de tráfico", "Error de configuración"]
SEVERIDADES = ["menor", "mayor", "crítica"]
URGENCIAS = ["baja", "media", "alta"]
ZONAS = [f"Z{i}" for i in range(1, 9)]

COLS_CATEGORICAS = ["tipo_alarma", "causa_probable", "severidad", "zona", "urgencia"]
COLS_NUMERICAS = ["repeticiones"]
COL_OBJETIVO = "rotura_proxima"
