param([switch]$Once)

$ErrorActionPreference = 'Stop'
$env:GIT_TERMINAL_PROMPT = '0'
$env:GCM_INTERACTIVE = 'never'

Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$expectedRemote = 'https://github.com/chiqileike13/codex-git.git'
$remote = git remote get-url --push origin
if ($LASTEXITCODE -ne 0 -or $remote -cne $expectedRemote) {
    throw "Expected origin push URL $expectedRemote."
}

function Sync-Project {
    $branch = git branch --show-current
    if ($LASTEXITCODE -ne 0 -or $branch -cne 'main') {
        Write-Warning 'Automatic sync requires the main branch.'
        return $false
    }

    git add --all | Out-Host
    if ($LASTEXITCODE -ne 0) { return $false }

    git diff --cached --quiet
    switch ($LASTEXITCODE) {
        0 { }
        1 {
            git commit -m ('Sync git files - ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) | Out-Host
            if ($LASTEXITCODE -ne 0) { return $false }
        }
        default { return $false }
    }

    $head = git rev-parse --verify HEAD
    if ($LASTEXITCODE -ne 0) { return $false }
    $remoteHead = git rev-parse --verify --quiet refs/remotes/origin/main
    if ($remoteHead -eq $head) { return $true }

    git push --set-upstream origin main:main | Out-Host
    if ($LASTEXITCODE -ne 0) {
        Write-Warning 'Push failed. Check GitHub credentials and remote changes.'
        return $false
    }

    Write-Host 'git synced to GitHub.'
    return $true
}

$gitDir = git rev-parse --absolute-git-dir
if ($LASTEXITCODE -ne 0) { throw 'Git directory unavailable.' }
$lockPath = Join-Path $gitDir 'vscode-sync.lock'
try {
    $lock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None')
} catch [IO.IOException] {
    Write-Warning 'Could not open the sync lock. Another sync task may already be running.'
    exit 1
}

try {
    do {
        $success = Sync-Project
        if ($Once) {
            if ($success) { exit 0 }
            exit 1
        }
        if ($success) { Start-Sleep -Seconds 10 }
        else { Start-Sleep -Seconds 30 }
    } while ($true)
} finally {
    $lock.Dispose()
}
