# Download Lefthook into third_party\ and install this repository's git hooks.
# Nothing is installed outside the repository. Undo with:
#   third_party\lefthook\lefthook.exe uninstall
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$dir = Join-Path $root 'third_party\lefthook'
$exe = Join-Path $dir 'lefthook.exe'
New-Item -ItemType Directory -Force $dir | Out-Null

if (-not (Test-Path $exe)) {
    $version = '2.3.3'
    $name = "lefthook_${version}_Windows_x86_64.exe"
    $base = "https://github.com/evilmartians/lefthook/releases/download/v$version"
    $download = "$exe.download"
    Invoke-WebRequest "$base/$name" -OutFile $download
    # pinned here, so a changed release is noticed
    $sha = '145a1ebd724a9d3ef032fd8f3267a44dd5198756c73c05502894e3d35fb6a036'
    $got = (Get-FileHash $download -Algorithm SHA256).Hash
    if ($got -ne $sha) { Remove-Item $download; throw "lefthook checksum mismatch: $got" }
    Move-Item $download $exe
}
Push-Location $root
try { & $exe install } finally { Pop-Location }
