@echo off
if not exist "venv\Scripts\activate.bat" (
    echo El entorno virtual no existe. Ejecuta primero setup_env.bat
    pause
    exit /b
)

call venv\Scripts\activate
python mask_generator.py
pause
