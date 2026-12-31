# Run one Vulkan program on this driver. Nothing is installed or registered: the
# choice is an environment variable that only that program sees.
# usage: tools\run-app.ps1 path\to\app.exe [args...]
[CmdletBinding(PositionalBinding = $false)]
param([Parameter(Position = 0, Mandatory)][string]$Exe,
      [Parameter(ValueFromRemainingArguments)][string[]]$Rest)

$root = Split-Path $PSScriptRoot
$manifest = Join-Path $root 'target\release\hsw_vulkan.json'
$loader = Join-Path $root 'third_party\build-loader\loader'
if (-not (Test-Path $manifest)) { throw 'Build the driver first: .\build.cmd' }

$admin = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if ($admin.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Warning 'Elevated shell: the Vulkan loader ignores the choice of driver here.'
}

# a script shares its caller's environment: put it back as it was
$before = $env:VK_DRIVER_FILES, $env:PATH
try {
    $env:VK_DRIVER_FILES = $manifest
    if (Test-Path (Join-Path $loader 'vulkan-1.dll')) { $env:PATH = "$loader;$env:PATH" }
    $path = (Resolve-Path $Exe).Path
    if ($Rest) { & $path @Rest } else { & $path }
} finally {
    $env:VK_DRIVER_FILES, $env:PATH = $before
}
exit $LASTEXITCODE
