# Refuses files and text that must not be published. By default it looks at what
# is staged; with -All, at every tracked file (used by CI).
param([switch]$All)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)

$files = @(if ($All) { git ls-files } else { git diff --cached --name-only --diff-filter=ACMR })
$problems = @()

foreach ($f in $files) {
    if ($f -match '^(captures|third_party|build|target)/' -or $f -match '\.(bin|exe|dll|pdb|obj)$' -or
        $f -match '(^|/)\.env' -or $f -eq 'docs/process.md') {
        $problems += "${f}: this kind of file is never committed"
    } elseif ((Test-Path $f) -and (Get-Item $f -Force).Length -gt 512KB) {
        $problems += "${f}: larger than 512 KB"
    }
}

# Text that identifies the machine or gives access to something. The committer's
# own names are looked up at run time, so they are not written down here.
$patterns = @(
    '[A-Za-z]:\\+Users\\+\w'
    '-----BEGIN [A-Z ]*PRIVATE KEY-----'
    '\b(ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{20,}'
    '\bsk-[A-Za-z0-9_-]{20,}'
    '\bAKIA[0-9A-Z]{16}\b'
)
if (-not $All) {
    if ($env:USERNAME.Length -ge 4) { $patterns += '\b' + [regex]::Escape($env:USERNAME) + '\b' }
    $email = git config user.email
    if ($email -and $email -notmatch 'noreply') { $patterns += [regex]::Escape($email) }
}

foreach ($f in $files) {
    if ($f -eq 'tools/check-files.ps1') { continue }
    $lines = if ($All) {
        Get-Content $f -ErrorAction SilentlyContinue
    } else {
        git diff --cached -U0 -- $f | Where-Object { $_ -match '^\+(?!\+\+ )' }
    }
    foreach ($p in $patterns) {
        if ($lines | Where-Object { $_ -match $p } | Select-Object -First 1) {
            $problems += "${f}: matches '$p'"
        }
    }
}

if ($problems) {
    $problems | ForEach-Object { Write-Host "  $_" }
    exit 1
}
