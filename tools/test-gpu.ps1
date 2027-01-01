# The whole GPU regression, each program under the guard. Stops at the first
# failure. Run .\build.cmd first; tools\build-loader.cmd adds the run through the
# Khronos loader.
param([int]$Seed = 1)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)
$bin = 'target\release'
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

Invoke-Guarded $bin\compute_test.exe 8192 --submit
Invoke-Guarded $bin\spirv_test.exe --submit
Invoke-Guarded $bin\vulkan_test.exe --submit
if (Test-Path $loader) {
    Invoke-Guarded $bin\vulkan_test.exe --submit $loader
}
Invoke-Guarded $bin\compiler_test.exe 1000 $Seed --submit
Invoke-Guarded $bin\compiler_test.exe 1000 ($Seed + 1) --wide --submit
Invoke-Guarded $bin\compiler_test.exe 1000 ($Seed + 2) --spill --submit
Invoke-Guarded $bin\draw.exe fill --submit
Invoke-Guarded $bin\draw.exe triangle --submit
Invoke-Guarded $bin\draw.exe batched --submit
Invoke-Guarded $bin\draw.exe vertex --submit
Invoke-Guarded $bin\draw.exe color --submit
Invoke-Guarded $bin\draw.exe nearest --submit
Invoke-Guarded $bin\draw.exe linear --submit
Invoke-Guarded $bin\draw.exe shader --submit
Invoke-Guarded $bin\draw.exe shaders --submit
Invoke-Guarded $bin\draw.exe direct --submit
Invoke-Guarded $bin\math_test.exe --submit
