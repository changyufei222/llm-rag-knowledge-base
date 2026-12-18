function Test-PythonExecutableUsable {
  param(
    [Parameter(Mandatory = $true)]
    [string]$PythonExe
  )

  try {
    $null = & $PythonExe -c "import sys; print(sys.executable)" 2>$null
    return $LASTEXITCODE -eq 0
  } catch {
    return $false
  }
}

function Resolve-RepoPython {
  param(
    [Parameter(Mandatory = $true)]
    [string]$RepoRoot
  )

  $candidates = @(
    (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
    "python"
  )

  foreach ($candidate in $candidates) {
    if ($candidate -eq "python") {
      if (Test-PythonExecutableUsable -PythonExe $candidate) {
        return $candidate
      }
      continue
    }

    if ((Test-Path $candidate) -and (Test-PythonExecutableUsable -PythonExe $candidate)) {
      return $candidate
    }
  }

  throw "Could not resolve a usable Python executable for repo: $RepoRoot"
}
