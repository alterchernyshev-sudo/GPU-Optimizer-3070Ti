param([Parameter(Mandatory=$true)][string]$Stock,[Parameter(Mandatory=$true)][string]$Unlocked)
$ErrorActionPreference='Stop'
function Load-Report($path){
 $rows=@(Get-Content -LiteralPath $path|ForEach-Object {$_|ConvertFrom-Json})
 $meta=@($rows|Where-Object type -eq 'metadata')
 $sum=@($rows|Where-Object type -eq 'summary')
 if($meta.Count -ne 1 -or $sum.Count -ne 1 -or $sum[0].failed -ne 0){throw "Incomplete/failed report: $path"}
 @{meta=$meta[0];rows=@($rows|Where-Object {$_.type -eq 'result' -and $_.status -eq 'ok' -and $_.reference_ok})}
}
$x=Load-Report $Stock;$y=Load-Report $Unlocked
if($x.meta.label -ne "stock" -or $y.meta.label -ne "unlocked-external"){throw "Expected stock and unlocked-external labels"}
foreach($key in @('gpu','pci','sm','cc','vram','cuda_driver','cuda_runtime','workspace','suite','candidates','version')){
 if($x.meta.$key -ne $y.meta.$key){throw "Incomparable metadata: $key"}
}
foreach($a in $x.rows){
 $b=@($y.rows|Where-Object {$_.dtype -eq $a.dtype -and $_.m -eq $a.m -and $_.n -eq $a.n -and $_.k -eq $a.k})
 if($b.Count -ne 1){continue};$b=$b[0]
 [pscustomobject]@{
  precision=$a.dtype;shape="$($a.m)x$($a.n)x$($a.k)"
  A_stock_ms=$a.baseline_ms; B_unlock_ms=$b.baseline_ms
  C_unlock_optimized_ms=$b.selected_ms; D_stock_optimized_ms=$a.selected_ms
  B_vs_A_pct=[math]::Round(100*($a.baseline_ms/$b.baseline_ms-1),2)
  C_vs_A_pct=[math]::Round(100*($a.baseline_ms/$b.selected_ms-1),2)
  C_vs_B_pct=[math]::Round(100*($b.baseline_ms/$b.selected_ms-1),2)
  D_vs_A_pct=[math]::Round(100*($a.baseline_ms/$a.selected_ms-1),2)
 }
}
