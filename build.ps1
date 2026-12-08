# build.ps1
# Builds probe-extract.exe with the Vulkan backend.
# Run from a NEW regular (non-admin) PowerShell window, after the Build Tools and
# Vulkan SDK installs have finished:
#   cd C:\Claude\probe
#   powershell -ExecutionPolicy Bypass -File .\build.ps1
# Output: C:\Claude\probe\build\bin\probe-extract.exe
# Log:    C:\Claude\probe\build_log.txt

$ErrorActionPreference = 'Stop'
$root   = $PSScriptRoot
$commit = 'f6d944f6d5d3fd08e21414811d592a68d1f2c558'   # llama.cpp, 2026-11-29, the commit this tool was tested against
Start-Transcript -Path (Join-Path $root 'build_log.txt') -Force | Out-Null

function Check($what) { if ($LASTEXITCODE -ne 0) { Stop-Transcript | Out-Null; throw "$what failed (exit $LASTEXITCODE)" } }

# ---- 1. Visual Studio C++ environment (cl, cmake, ninja)
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) { throw 'vswhere.exe not found: Build Tools are not installed yet.' }
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { throw 'Build Tools found, but without the C++ x64 toolset.' }
Import-Module (Join-Path $vsPath 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
Write-Host "VS environment: $vsPath"
foreach ($t in @('cl', 'cmake', 'ninja', 'git')) {
    if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { throw "$t not found on PATH after loading the VS environment" }
}

# ---- 2. Vulkan SDK (shader compiler)
if (-not $env:VULKAN_SDK) { $env:VULKAN_SDK = [Environment]::GetEnvironmentVariable('VULKAN_SDK', 'Machine') }
if (-not $env:VULKAN_SDK) { throw 'VULKAN_SDK is not set. Finish the Vulkan SDK install, then open a new PowerShell.' }
$env:Path = (Join-Path $env:VULKAN_SDK 'Bin') + ';' + $env:Path
Write-Host "Vulkan SDK: $env:VULKAN_SDK"

# ---- 3. llama.cpp at the pinned commit
$lc = Join-Path $root 'llama.cpp'
if (-not (Test-Path (Join-Path $lc '.git'))) {
    git init $lc;                                                       Check 'git init'
    git -C $lc remote add origin https://github.com/ggml-org/llama.cpp.git; Check 'git remote add'
}
git -C $lc fetch --depth 1 origin $commit; Check 'git fetch'
git -C $lc checkout --force FETCH_HEAD;    Check 'git checkout'

# ---- 4. configure + build
$build = Join-Path $root 'build'
cmake -S $root -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON; Check 'cmake configure'
cmake --build $build -j;                                                                         Check 'cmake build'

$exe = Join-Path $build 'bin\probe-extract.exe'
if (Test-Path $exe) { Write-Host "`nBuilt: $exe" } else { throw 'build finished but probe-extract.exe is missing' }
Stop-Transcript | Out-Null
