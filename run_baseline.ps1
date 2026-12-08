# run_baseline.ps1  (round 1: Claude-written probes + test set)
# Unload every model in LM Studio first.
#   cd C:\Claude\probe
#   powershell -ExecutionPolicy Bypass -File .\run_baseline.ps1
$model = 'C:\lmstudio\models\mradermacher\Qwen3.8-27B-i1-GGUF\Qwen3.8-27B.i1-IQ4_XS.gguf'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path out | Out-Null
foreach ($name in @('probes_claude', 'test')) {
    Write-Host "running $name ..."
    $t0 = Get-Date
    cmd /c "build\bin\probe-extract.exe -m `"$model`" -i inputs\$name.txt -o out\$name -t 12 -f16 2> out\${name}_log.txt"
    Write-Host ("  exit code {0}, {1:N0} s" -f $LASTEXITCODE, ((Get-Date) - $t0).TotalSeconds)
}
