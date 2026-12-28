# Builds only in this project folder. Does not install drivers, toolchains or software.
$ErrorActionPreference='Stop'
$root = Split-Path -Parent $PSScriptRoot
$cm = Get-Command cmake.exe -ErrorAction SilentlyContinue
$cmPath = if ($cm) { $cm.Source } else { $null }
if (-not $cmPath) {
    $vsCmake = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    if (Test-Path -LiteralPath $vsCmake) { $cmPath = $vsCmake }
}
if (-not $cmPath) { throw "CMake not found. Enable CMake and Visual Studio C++ Build Tools manually, then retry." }
$ctestPath = Join-Path (Split-Path -Parent $cmPath) 'ctest.exe'
if (-not (Test-Path -LiteralPath $ctestPath)) { throw "ctest.exe missing" }
if (-not $env:CUDA_PATH) { throw "CUDA_PATH not set. CUDA Toolkit 12.4+ is required." }
$buildDir=Join-Path $root 'build'
$outDir=Join-Path $root 'portable'
& $cmPath -S $root -B $buildDir -G "Visual Studio 17 2022" -A x64 "-DCUDAToolkit_ROOT=$env:CUDA_PATH"
if($LASTEXITCODE -ne 0){throw "CMake configure failed"}
& $cmPath --build $buildDir --config Release
if($LASTEXITCODE -ne 0){throw "Compilation failed"}
& $ctestPath --test-dir $buildDir -C Release --output-on-failure
if($LASTEXITCODE -ne 0){throw "CPU test failed"}
& $cmPath --install $buildDir --config Release --prefix $outDir
if($LASTEXITCODE -ne 0){throw "Local package creation failed"}
Write-Host "Built portable package: $outDir"
