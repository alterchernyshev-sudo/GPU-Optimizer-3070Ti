@echo off
setlocal
if "%~1"=="" (
  echo Usage: Install.cmd "D:\GPU_Optimizer_R2"
  echo Choose a new absolute folder on a drive with free space.
  exit /b 2
)
if "%~d1"=="" (
  echo An absolute destination path is required.
  exit /b 2
)
if not "%~1"=="%~f1" (
  echo Use a full absolute destination path.
  exit /b 2
)
if exist "%~f1" (
  echo Destination already exists. Choose a new folder to avoid overwriting data.
  exit /b 3
)
where nvidia-smi.exe >nul 2>nul
if errorlevel 1 (
  echo NVIDIA driver utility not found. Install the supported NVIDIA driver first.
  exit /b 4
)
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if errorlevel 1 exit /b 4
robocopy "%~dp0payload" "%~f1" /E /COPY:DAT /R:1 /W:1 /NJH /NJS /NP
if errorlevel 8 (
  echo Copy failed. Inspect the newly created destination; no existing folder was overwritten.
  exit /b 5
)
echo Installed portable GPU Optimizer R2 in "%~f1".
echo Run Run-Benchmark.cmd in that folder.
exit /b 0
