# run_round4.ps1  (in-slot probes; only the probe set needs extracting, test_v2 is reused)
# Unload every model in LM Studio first.
#   cd C:\Claude\probe
#   powershell -ExecutionPolicy Bypass -File .\run_round4.ps1
$model = 'C:\lmstudio\models\mradermacher\Qwen3.8-27B-i1-GGUF\Qwen3.8-27B.i1-IQ4_XS.gguf'
Set-Location $PSScriptRoot
$t0 = Get-Date
cmd /c "build\bin\probe-extract.exe -m `"$model`" -i inputs\probes_slot.txt -o out\probes_slot -t 12 -f16 2> out\probes_slot_log.txt"
Write-Host ("exit code {0}, {1:N0} s" -f $LASTEXITCODE, ((Get-Date) - $t0).TotalSeconds)
