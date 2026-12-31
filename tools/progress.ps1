# Counts the checkboxes of docs\ROADMAP.md into its progress table. With -Check,
# changes nothing and fails if the table is out of date.
param([switch]$Check)
$ErrorActionPreference = 'Stop'
$path = Join-Path (Split-Path $PSScriptRoot) 'docs\ROADMAP.md'
$text = (Get-Content $path -Raw) -replace "`r", ''

$phases = [ordered]@{}
$phase = $null
foreach ($line in $text -split "`n") {
    if ($line -match '^## (Phase \d+: .+?)( \(done\))?$') {
        $phase = $Matches[1]
        $phases[$phase] = @(0, 0)          # done, total
    } elseif ($line -match '^## ') {
        $phase = $null
    } elseif ($phase -and $line -match '^- \[([ x])\]') {
        $phases[$phase][1]++
        if ($Matches[1] -eq 'x') { $phases[$phase][0]++ }
    }
}

function Format-Row($name, $done, $total) {
    $filled = [int][math]::Floor(10 * $done / [math]::Max($total, 1))
    "| $name | $done / $total | ``$('#' * $filled)$('.' * (10 - $filled))`` |"
}

$rows = @('| Phase | Items done | |', '|---|---|---|')
$done = 0; $total = 0
foreach ($name in $phases.Keys) {
    $rows += Format-Row $name $phases[$name][0] $phases[$name][1]
    $done += $phases[$name][0]; $total += $phases[$name][1]
}
$rows += Format-Row '**All**' $done $total

$begin = '<!-- progress:begin -->'
$end = '<!-- progress:end -->'
$a = $text.IndexOf($begin); $b = $text.IndexOf($end)
if ($a -lt 0 -or $b -lt $a) { throw 'progress markers not found in ROADMAP.md' }
$new = $text.Substring(0, $a + $begin.Length) + "`n" + ($rows -join "`n") + "`n" + $text.Substring($b)

if ($new -ceq $text) { return }
if ($Check) {
    Write-Host 'docs/ROADMAP.md: progress table is out of date; run pwsh -File tools\progress.ps1'
    exit 1
}
Set-Content $path ($new -replace "`n", "`r`n") -NoNewline
'progress table updated'
