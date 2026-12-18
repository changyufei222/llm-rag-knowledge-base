param(
  [string]$SchemaDir = "<local_path_removed>\总表\normalized\schema_tables",
  [int]$BatchSize = 1,
  [int]$Limit = 0
)

$ErrorActionPreference = "Stop"

function Convert-ToWslPath {
  param([string]$Path)

  $resolved = (Resolve-Path $Path).Path
  if ($resolved -match '^(?<drive>[A-Za-z]):\\(?<rest>.*)$') {
    $drive = $Matches['drive'].ToLowerInvariant()
    $rest = ($Matches['rest'] -replace '\\', '/')
    return "/mnt/$drive/$rest"
  }
  throw "Could not convert path to WSL path: $resolved"
}

$scriptPath = Convert-ToWslPath (Join-Path $PSScriptRoot 'ingest_schema_tables_wsl.sh')
$schemaWsl = Convert-ToWslPath $SchemaDir
$limitArg = if ($Limit -gt 0) { "LIMIT=$Limit" } else { "" }
wsl bash -lc "$limitArg BATCH_SIZE=$BatchSize bash '$scriptPath' '$schemaWsl'"
