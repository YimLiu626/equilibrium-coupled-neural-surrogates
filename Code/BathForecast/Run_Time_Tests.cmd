@echo off
setlocal
cd /d "%~dp0"
if not defined ALSI_GPU_PYTHON if exist "E:\ALSI_PINN_FULL_20261212\venv\Scripts\python.exe" set "ALSI_GPU_PYTHON=E:\ALSI_PINN_FULL_20261212\venv\Scripts\python.exe"
if not defined ALSI_GPU_PYTHON set "ALSI_GPU_PYTHON=python"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "LOG=%~dp0%~n0.log"
echo %DATE% %TIME% Starting > "%LOG%"
echo Computing on the local GPU. Progress is written to "%LOG%".
"%ALSI_GPU_PYTHON%" -B -u predict.py forward >> "%LOG%" 2>&1
if errorlevel 1 goto failed
"%ALSI_GPU_PYTHON%" -B -u predict.py proxy >> "%LOG%" 2>&1
if errorlevel 1 goto failed
"%ALSI_GPU_PYTHON%" -B -u predict.py rolling >> "%LOG%" 2>&1
if errorlevel 1 goto failed
echo Completed. See results or checks in this folder.
echo Completed. >> "%LOG%"
if not defined ALSI_NONINTERACTIVE pause
exit /b 0
:failed
type "%LOG%"
echo Model run failed. See "%LOG%".
if not defined ALSI_NONINTERACTIVE pause
exit /b 1
