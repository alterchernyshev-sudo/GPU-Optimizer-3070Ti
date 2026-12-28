param([ValidateSet("stock","unlocked-external")][string]$Label="stock",[switch]$Full,[ValidateRange(1,16)][int]$Candidates=6)
$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
$exe=Join-Path $root "portable\gpuopt_bench.exe"
if(-not(Test-Path -LiteralPath $exe)){throw "First run tools\Build-Windows.ps1"}
$folder=Join-Path $root ("measurements\"+$Label+"_"+(Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path $folder | Out-Null
$query='name,pci.device_id,driver_version,vbios_version,temperature.gpu,power.draw,power.default_limit,memory.used,clocks.sm,clocks.mem'
& nvidia-smi "--query-gpu=$query" --format=csv | Set-Content -LiteralPath (Join-Path $folder 'before.csv') -Encoding UTF8
$a=@('--label',$Label,'--candidates',"$Candidates")
if($Full){$a+='--full'}
$started=Get-Date
& $exe @a | Tee-Object -FilePath (Join-Path $folder 'results.jsonl')
$exit=$LASTEXITCODE
$elapsed=((Get-Date)-$started).TotalSeconds
& nvidia-smi "--query-gpu=$query" --format=csv | Set-Content -LiteralPath (Join-Path $folder 'after.csv') -Encoding UTF8
[ordered]@{label=$Label;wall_seconds=$elapsed;exit_code=$exit;note='Power and temperature are snapshots, not energy per operation. Label is operator supplied.'}|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $folder 'run.json') -Encoding UTF8
Write-Host "Report: $folder"
if($exit -ne 0){throw "GPU benchmark stopped. Review results; no driver changes were made."}
