@echo off
setlocal enabledelayedexpansion
title Reparador de CUDA y Selectora de Drivers

:menu
cls
echo ================================================================
echo    REPARADOR DE CUDA PARA "CONSERVA TRANSPARENCIA TEXTURAS"
echo ================================================================
echo.
echo 1. Diagnosticar estado actual (Ver si detecta tu GPU)
echo 2. Instalar para RTX 1000 / 2000 (Serie 10 y 20 - CUDA 11.8)
echo 3. Instalar para RTX 3000 / 4000 / 5000 (Serie 30, 40, 50 - CUDA 12.1)
echo 4. Modo Solo CPU (Si no tienes tarjeta NVIDIA)
echo 5. Limpiar cache de PIP (Soluciona errores de descarga)
echo 6. Salir
echo.
echo ================================================================
set /p opt="Selecciona una opcion (1-6): "

if "%opt%"=="1" goto diag
if "%opt%"=="2" goto rtx1000
if "%opt%"=="3" goto rtx3000
if "%opt%"=="4" goto cpuonly
if "%opt%"=="5" goto clean
if "%opt%"=="6" exit
goto menu

:diag
echo.
echo Ejecutando diagnostico...
if exist venv\Scripts\python.exe (
    call venv\Scripts\activate
    python check_cuda.py
) else (
    python check_cuda.py
)
pause
goto menu

:rtx1000
echo.
echo Configurando para RTX Serie 1000 / 2000...
echo Esto eliminara la version actual de Torch e instalara la compatible.
pause
call venv\Scripts\activate
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
echo.
echo Proceso finalizado.
pause
goto menu

:rtx3000
echo.
echo Configurando para RTX Serie 3000 / 4000 / 5000...
echo Esto eliminara la version actual de Torch e instalara la compatible.
pause
call venv\Scripts\activate
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
echo.
echo Proceso finalizado.
pause
goto menu

:cpuonly
echo.
echo Configurando modo SOLO CPU...
pause
call venv\Scripts\activate
pip uninstall -y torch torchvision
pip install torch torchvision
echo.
echo Proceso finalizado.
pause
goto menu

:clean
echo.
echo Limpiando cache de PIP...
pip cache purge
echo.
echo Cache limpio.
pause
goto menu
