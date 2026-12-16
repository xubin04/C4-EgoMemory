param(
    [string]$PosterId = "6b20e24412d5bcf5bfbe319d",
    [string]$ReportId = "6b20e33012d5bcf5bfbe9cfd",
    [switch]$Pull,
    [string]$CommitMessage = "Sync deliverables from C4-EgoMemory local repo"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$MirrorRoot = Join-Path $RepoRoot ".overleaf_git"
New-Item -ItemType Directory -Force $MirrorRoot | Out-Null

function Sync-OneOverleafProject {
    param(
        [string]$Name,
        [string]$ProjectId,
        [string]$SourceDir,
        [string[]]$Files,
        [bool]$PullMode
    )

    $RemoteUrl = "https://git@git.overleaf.com/$ProjectId"
    $CloneDir = Join-Path $MirrorRoot $Name

    Write-Host "`n=== [$Name] ($RemoteUrl) ===" -ForegroundColor Cyan

    if (-not (Test-Path (Join-Path $CloneDir ".git"))) {
        if (Test-Path $CloneDir) { Remove-Item -Recurse -Force $CloneDir }
        git clone $RemoteUrl $CloneDir
        if ($LASTEXITCODE -ne 0) { throw "git clone failed for $Name" }
        $Branch = (git -C $CloneDir rev-parse --abbrev-ref HEAD).Trim()
    } else {
        $Branch = (git -C $CloneDir rev-parse --abbrev-ref HEAD).Trim()
        git -C $CloneDir pull --ff-only origin $Branch
        if ($LASTEXITCODE -ne 0) { throw "git pull --ff-only failed for $Name" }
    }

    if ($PullMode) {
        foreach ($f in $Files) {
            $src = Join-Path $CloneDir $f
            if (Test-Path $src) {
                Copy-Item $src (Join-Path $SourceDir $f) -Force
            }
        }
        $figTarget = Join-Path $SourceDir "figures"
        New-Item -ItemType Directory -Force $figTarget | Out-Null
        Get-ChildItem (Join-Path $CloneDir "figures\*") -Include *.pdf, *.png -ErrorAction SilentlyContinue | ForEach-Object {
            Copy-Item $_.FullName (Join-Path $figTarget $_.Name) -Force
        }
        Write-Host "Pulled Overleaf edits into $SourceDir" -ForegroundColor Green
        return
    }

    # Push mode: keep Overleaf git history intact; remove template main.tex if not in $Files (e.g. poster.tex)
    if ($Files -notcontains "main.tex") {
        $boiler = Join-Path $CloneDir "main.tex"
        if (Test-Path $boiler) { Remove-Item $boiler -Force }
    }

    foreach ($f in $Files) {
        Copy-Item (Join-Path $SourceDir $f) (Join-Path $CloneDir $f) -Force
    }

    $figDir = Join-Path $CloneDir "figures"
    New-Item -ItemType Directory -Force $figDir | Out-Null
    $localFigs = Get-ChildItem (Join-Path $SourceDir "figures\*") -Include *.pdf, *.png -ErrorAction SilentlyContinue
    $keepNames = @($localFigs | ForEach-Object { $_.Name })
    Get-ChildItem (Join-Path $figDir "*") -Include *.pdf, *.png -ErrorAction SilentlyContinue | ForEach-Object {
        if ($keepNames -notcontains $_.Name) { Remove-Item $_.FullName -Force }
    }
    $localFigs | ForEach-Object {
        Copy-Item $_.FullName (Join-Path $figDir $_.Name) -Force
    }

    git -C $CloneDir add -A
    $pending = git -C $CloneDir status --porcelain
    if ($pending) {
        git -C $CloneDir commit -m $CommitMessage
        if ($LASTEXITCODE -ne 0) { throw "git commit failed for $Name" }
    }
    git -C $CloneDir push origin $Branch
    if ($LASTEXITCODE -ne 0) { throw "git push failed for $Name" }
    Write-Host "Pushed $Name cleanly to Overleaf ($Branch)!" -ForegroundColor Green
}

Sync-OneOverleafProject `
    -Name "poster" `
    -ProjectId $PosterId `
    -SourceDir (Join-Path $RepoRoot "deliverables\poster") `
    -Files @("poster.tex") `
    -PullMode $Pull.IsPresent

Sync-OneOverleafProject `
    -Name "report" `
    -ProjectId $ReportId `
    -SourceDir (Join-Path $RepoRoot "deliverables\report") `
    -Files @("main.tex", "neurips_2026.sty", "references.bib") `
    -PullMode $Pull.IsPresent
