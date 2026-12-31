# Commit subjects follow Conventional Commits.
param([Parameter(Mandatory)][string]$File)
$subject = Get-Content $File -TotalCount 1
if ($subject -match '^(Merge|Revert) ') { exit 0 }
if ($subject -cnotmatch '^(feat|fix|refactor|test|chore)(\([a-z0-9-]+\))?: \S' -or $subject.Length -gt 70) {
    Write-Host "Subject must be 'type: what it does', at most 70 characters, type being feat, fix, refactor, test or chore."
    Write-Host "  got: $subject"
    exit 1
}
