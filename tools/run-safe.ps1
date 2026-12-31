# Run a GPU test in its own process and stop after the first sign of trouble.
# usage: tools\run-safe.ps1 build\probe.exe [args...]   (-Reset clears a tripped guard)
[CmdletBinding(PositionalBinding = $false)]
param([Parameter(Position = 0)][string]$Exe, [Parameter(ValueFromRemainingArguments)][string[]]$Rest,
      [switch]$Reset, [int]$TimeoutSec = 20)

$root = Split-Path $PSScriptRoot
$marker = Join-Path $root 'captures\run.pending'
if ($Reset) { Remove-Item $marker -ErrorAction SilentlyContinue }
if (-not $Exe) { return }
if (Test-Path $marker) {
    Write-Error "Guard tripped by an earlier run: $(Get-Content $marker). Find out why, then use -Reset."
    exit 2
}

# Flushed to disk before the test starts, so it survives a crash or blue screen.
New-Item -ItemType Directory -Force (Split-Path $marker) | Out-Null
$bytes = [Text.Encoding]::UTF8.GetBytes("$(Get-Date -Format s) $Exe $Rest")
$f = [IO.File]::Open($marker, 'Create'); $f.Write($bytes, 0, $bytes.Length); $f.Flush($true); $f.Close()

$start = Get-Date
$opt = @{ FilePath = (Resolve-Path $Exe); NoNewWindow = $true; PassThru = $true }
if ($Rest) { $opt.ArgumentList = $Rest }
$p = Start-Process @opt
$null = $p.Handle
$done = $p.WaitForExit($TimeoutSec * 1000)
if (-not $done) { $p.Kill() }
Start-Sleep -Seconds 3   # give Windows time to log a display reset
$resets = @(Get-WinEvent -FilterHashtable @{ LogName = 'System'; Id = 4101; StartTime = $start } -ErrorAction SilentlyContinue).Count

if ($done -and $p.ExitCode -eq 0 -and $resets -eq 0) {
    Remove-Item $marker
    Write-Host "guard: clean run"
    exit 0
}
Write-Host "guard: TRIPPED (finished=$done exit=$(if ($done) { $p.ExitCode }) displayResets=$resets)"
exit 1
