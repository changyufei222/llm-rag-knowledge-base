$ErrorActionPreference = 'Stop'

function Assert-Contains {
    param(
        [string]$Path,
        [string]$Pattern,
        [string]$Message
    )

    $content = Get-Content -Raw $Path
    if ($content -notmatch $Pattern) {
        throw "$Message`nPath: $Path`nExpected pattern: $Pattern"
    }
}

$scriptsDir = Split-Path -Parent $PSScriptRoot
$wslScript = Join-Path $scriptsDir 'ingest_schema_tables_wsl.sh'
$psScript = Join-Path $scriptsDir 'ingest_schema_tables_wsl.ps1'

if (-not (Test-Path $wslScript)) {
    throw "Missing ingest script: $wslScript"
}

Assert-Contains $wslScript 'schema_tables' 'WSL schema ingest script should target schema_tables by default.'
Assert-Contains $wslScript 'EMBEDDING_PROVIDER' 'WSL schema ingest script should set real embedding env vars.'
Assert-Contains $psScript 'ingest_schema_tables_wsl\.sh' 'PowerShell schema ingest wrapper should call the WSL shell script.'

Write-Host 'schema_ingest_script_tests: PASS'
