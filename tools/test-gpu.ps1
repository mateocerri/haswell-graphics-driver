# The whole GPU regression, each program under the guard. Stops at the first
# failure. Build first; tools\build-loader.cmd adds the run through the loader.
param([int]$Seed = 1)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)
$loader = 'third_party\build-loader\loader\vulkan-1.dll'

function Invoke-Guarded {
    $name = $args -join ' '
    $out = pwsh -NoProfile -ExecutionPolicy Bypass -File tools\run-safe.ps1 -TimeoutSec 180 @args
    if ($LASTEXITCODE) {
        $out
        throw "failed: $name"
    }
    "ok  $name"
}

Invoke-Guarded build\spirv_test.exe --submit
if (Test-Path $loader) {
    Invoke-Guarded build\vulkan_test.exe --submit $loader
} else {
    Invoke-Guarded build\vulkan_test.exe --submit
}
Invoke-Guarded build\compiler_test.exe 1000 $Seed --submit
Invoke-Guarded build\compiler_test.exe 1000 ($Seed + 1) --wide --submit
Invoke-Guarded build\compiler_test.exe 1000 ($Seed + 2) --spill --submit
Invoke-Guarded build\compute.exe 8192 --submit
Invoke-Guarded build\draw.exe triangle --submit
Invoke-Guarded build\math_test.exe --submit
