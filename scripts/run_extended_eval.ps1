param(
  [switch]$Bootstrap,
  [Parameter(ValueFromRemainingArguments = $true)]
  [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$commonPython = Join-Path $PSScriptRoot "common_python.ps1"
. $commonPython
$venvPython = Join-Path $repoRoot ".venv\Scripts\python.exe"
$bootstrapScript = Join-Path $PSScriptRoot "bootstrap_local_env.ps1"

if ($Bootstrap -or -not (Test-Path $venvPython)) {
  & $bootstrapScript
  if ($LASTEXITCODE -ne 0) {
    throw "Bootstrap failed with exit code $LASTEXITCODE"
  }
}

$pythonExe = Resolve-RepoPython -RepoRoot $repoRoot
$env:PGHOST = "127.0.0.1"
$env:RERANKER_ENABLED = "0"
$env:ANSWER_MODE = "extractive"

& $pythonExe (Join-Path $PSScriptRoot "run_extended_eval.py") @ExtraArgs
if ($LASTEXITCODE -ne 0) {
  throw "Extended eval failed with exit code $LASTEXITCODE"
}
