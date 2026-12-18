param(
  [string]$PythonExe = "..\.venv\Scripts\python.exe",
  [string]$InputCsv = "..\data\hf_ragppi_sample\ragppi_ingest.csv",
  [string]$EvalConfig = "..\configs\ragppi_sample_eval.yaml"
)

$ErrorActionPreference = "Stop"

$scriptRoot = Resolve-Path $PSScriptRoot
$repoRoot = Resolve-Path (Join-Path $scriptRoot "..")
$pythonPath = Resolve-Path (Join-Path $scriptRoot $PythonExe)
$inputPath = Resolve-Path (Join-Path $scriptRoot $InputCsv)
$evalPath = Resolve-Path (Join-Path $scriptRoot $EvalConfig)

if (-not $env:EMBEDDING_PROVIDER) { $env:EMBEDDING_PROVIDER = "local_hash" }
if (-not $env:ANSWER_MODE) { $env:ANSWER_MODE = "extractive" }
if (-not $env:PGCONNECT_TIMEOUT) { $env:PGCONNECT_TIMEOUT = "5" }

Write-Host "Using Python:" $pythonPath
Write-Host "Input CSV:" $inputPath
Write-Host "Eval config:" $evalPath

Write-Host "Step 1/2: ingest sample data"
& $pythonPath -m ragkb.cli ingest --input $inputPath
if ($LASTEXITCODE -ne 0) {
  throw "Ingest failed with exit code $LASTEXITCODE"
}

Write-Host "Step 2/2: run offline eval"
& $pythonPath -m ragkb.cli eval --config $evalPath
if ($LASTEXITCODE -ne 0) {
  throw "Eval failed with exit code $LASTEXITCODE"
}

Write-Host "RAGPPI sample flow completed."
