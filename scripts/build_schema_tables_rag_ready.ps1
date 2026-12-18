param(
  [string]$SchemaDir = "<local_path_removed>\总表\normalized\schema_tables",
  [string]$OutputDir = "<local_path_removed>\总表\normalized\rag_ready"
)

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$workspaceRoot = Resolve-Path (Join-Path $repoRoot "..")
$pythonExe = Join-Path $workspaceRoot "fbtp-mcp-rag-server\.venv\Scripts\python.exe"

Set-Location $repoRoot
$env:PYTHONPATH = "src"

& $pythonExe (Join-Path $PSScriptRoot 'build_schema_tables_rag_ready.py') --schema-dir $SchemaDir --output-dir $OutputDir
