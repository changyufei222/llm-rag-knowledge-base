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

$venvPython = Resolve-RepoPython -RepoRoot $repoRoot

& $venvPython (Join-Path $PSScriptRoot "run_default_eval.py") @ExtraArgs
if ($LASTEXITCODE -ne 0) {
  throw "Default eval failed with exit code $LASTEXITCODE"
}
