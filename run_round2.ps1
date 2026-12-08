# run_round2.ps1  (Qwen writes the probe passages, then extraction for probes_qwen + test_v2)
# BEFORE RUNNING: in LM Studio load the STOCK Qwen3.8-27B (not heretic) and start the local server
# (Developer tab). Turning thinking off makes generation much faster; the script works either way.
#   cd C:\Claude\probe
#   powershell -ExecutionPolicy Bypass -File .\run_round2.ps1
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$model = 'C:\lmstudio\models\mradermacher\Qwen3.8-27B-i1-GGUF\Qwen3.8-27B.i1-IQ4_XS.gguf'

Write-Host "== 1/3 Qwen writes the passages (resumes if interrupted) =="
python data\gen_qwen_probes.py
if ($LASTEXITCODE -ne 0) { throw 'generation failed: see the message above (pass --model <id> if it could not pick the model)' }

Write-Host "== 2/3 building inputs =="
python data\build_inputs.py
if ($LASTEXITCODE -ne 0) { throw 'build_inputs failed' }

Write-Host "== unloading LM Studio models to free VRAM =="
$lms = Join-Path $env:USERPROFILE '.lmstudio\bin\lms.exe'
try { & $lms unload --all } catch { }
if ($LASTEXITCODE -ne 0) { Read-Host 'Could not unload automatically. Eject the model in LM Studio, then press Enter' }
Start-Sleep -Seconds 5

Write-Host "== 3/3 extraction =="
New-Item -ItemType Directory -Force -Path out | Out-Null
foreach ($name in @('probes_qwen', 'test_v2')) {
    Write-Host "running $name ..."
    $t0 = Get-Date
    cmd /c "build\bin\probe-extract.exe -m `"$model`" -i inputs\$name.txt -o out\$name -t 12 -f16 2> out\${name}_log.txt"
    Write-Host ("  exit code {0}, {1:N0} s" -f $LASTEXITCODE, ((Get-Date) - $t0).TotalSeconds)
}
Write-Host "done"
