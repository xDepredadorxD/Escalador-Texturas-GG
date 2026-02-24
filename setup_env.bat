@echo off
REM Crear entorno virtual
echo Creando entorno virtual...
python -m venv venv

REM Activar entorno virtual
echo Activando entorno virtual...
call venv\Scripts\activate

REM Instalar dependencias
echo Instalando dependencias básicas...
pip install -r requirements.txt

echo Desinstalando versiones anteriores de PyTorch (para evitar conflictos)...
pip uninstall -y torch torchvision

echo Instalando PyTorch con soporte CUDA 11.8 (Mayor compatibilidad)...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118




REM Mensaje de éxito
echo.
echo ================================================
echo Entorno virtual configurado exitosamente.
echo Para activar el entorno en el futuro, ejecuta:
echo venv\Scripts\activate
echo.
echo Para ejecutar la aplicacion:
echo python mask_generator.py
echo ================================================
pause
