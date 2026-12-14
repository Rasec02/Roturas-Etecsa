@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist venv (
    echo Creando entorno virtual...
    py -m venv venv
)
call venv\Scripts\activate.bat

echo Instalando dependencias...
python -m pip install --upgrade pip >nul
pip install -r requirements.txt

echo.
echo Ejecutando experimento...
python experimento.py

echo.
echo Iniciando la web en http://127.0.0.1:5000
start "" http://127.0.0.1:5000
python app.py
pause
