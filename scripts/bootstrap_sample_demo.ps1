param(
    [switch]$StartCompose,
    [switch]$RunEval
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$CommonPython = Join-Path $PSScriptRoot "common_python.ps1"
. $CommonPython
$PythonExe = Resolve-RepoPython -RepoRoot $RepoRoot

Push-Location $RepoRoot
try {
    if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
        Copy-Item ".env.example" ".env"
        Write-Host "Created .env from .env.example. Review credentials before using a production database."
    }

    if ($StartCompose) {
        Write-Host "Starting local Postgres + pgvector with Docker Compose..."
        docker compose up -d
    }

    Write-Host "Ingesting the checked-in structured sample..."
    & $PythonExe -m ragkb.cli ingest --input ".\data\hf_ragppi_sample\ragppi_ingest.csv"

    Write-Host "Ingesting the checked-in methodology document sample..."
    & $PythonExe -m ragkb.cli ingest --input ".\data\sample\fbtp_methodology_sample.docx"

    if ($RunEval) {
        Write-Host "Running the lightweight offline eval..."
        & $PythonExe ".\scripts\run_default_eval.py"
        & $PythonExe ".\scripts\build_eval_slice_summary.py"
    }

    Write-Host ""
    Write-Host "Sample demo bootstrap finished."
    Write-Host "Next suggested command:"
    Write-Host "  python -m ragkb.cli ask --question `"What is a knottin?`""
} finally {
    Pop-Location
}
