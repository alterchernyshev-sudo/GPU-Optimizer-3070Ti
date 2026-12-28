@echo off
setlocal
set "LABEL=stock"
if /i "%~1"=="unlocked-external" set "LABEL=unlocked-external"
if not "%~1"=="" if /i not "%~1"=="stock" if /i not "%~1"=="unlocked-external" (
  echo Usage: Run-Benchmark.cmd [stock^|unlocked-external]
  exit /b 2
)
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"
where nvidia-smi.exe >nul 2>nul
if errorlevel 1 (
  echo NVIDIA driver utility was not found.
  exit /b 3
)
if not exist "%~dp0portable\gpuopt_bench.exe" (
  echo Portable executable is missing.
  exit /b 4
)
nvidia-smi --query-gpu=name,driver_version,pci.device_id,temperature.gpu,power.draw,memory.total --format=csv
"%~dp0portable\gpuopt_bench.exe" --label %LABEL% --full --candidates 16
exit /b %errorlevel%
