param(
    [Parameter(Mandatory = $true)]
    [string]$ArchivePath
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath $ArchivePath)) {
    throw "Dataset archive not found: $ArchivePath"
}
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Expand-Archive -LiteralPath $ArchivePath -DestinationPath $repoRoot -Force
Write-Host "Confirmed face crops and annotations extracted into $repoRoot\dataset"
Write-Host "Review the identity folders, then run: git add dataset/known_faces dataset/annotations dataset/DATASET_STATUS.txt"
