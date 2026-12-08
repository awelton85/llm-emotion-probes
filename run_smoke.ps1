# run_smoke.ps1
# Unload every model in LM Studio first (the 27B needs nearly all 16 GB of VRAM).
#   cd C:\Claude\probe
#   powershell -ExecutionPolicy Bypass -File .\run_smoke.ps1
$model = 'C:\lmstudio\models\mradermacher\Qwen3.8-27B-i1-GGUF\Qwen3.8-27B.i1-IQ4_XS.gguf'
New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot 'out') | Out-Null
Set-Location $PSScriptRoot
cmd /c "build\bin\probe-extract.exe -m `"$model`" -i smoke.txt -o out\smoke -t 12 2> out\smoke_log.txt"
Write-Host "exit code: $LASTEXITCODE  (log: out\smoke_log.txt)"
