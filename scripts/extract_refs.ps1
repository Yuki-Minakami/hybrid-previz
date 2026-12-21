<#
.SYNOPSIS
    Portable PowerShell wrapper for Route 1 bundled local CV/3D math reference extraction.
    Delegates to extract_refs.py with zero hardcoded paths and no LOCAL_BAIMO_ROOT required.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Job,

    [string]$PythonExe,

    [string]$CacheDir,

    [switch]$SkipValidate
)

$ErrorActionPreference = "Stop"

$Wrapper = Join-Path $PSScriptRoot "extract_refs.py"
if (-not (Test-Path -LiteralPath $Wrapper -PathType Leaf)) {
    throw "Missing wrapper script: $Wrapper"
}

$Runner = if ($PythonExe -and (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    $PythonExe
} elseif ($env:LOCAL_BAIMO_PYTHON -and (Test-Path -LiteralPath $env:LOCAL_BAIMO_PYTHON -PathType Leaf)) {
    $env:LOCAL_BAIMO_PYTHON
} else {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $cmd) { $cmd = Get-Command python3 -ErrorAction SilentlyContinue }
    if (-not $cmd) { throw "Python not found on PATH. Pass -PythonExe or set LOCAL_BAIMO_PYTHON." }
    $cmd.Source
}

$ArgsList = @($Wrapper, "--job", $Job)
if ($PythonExe)    { $ArgsList += @("--python", $PythonExe) }
if ($CacheDir)     { $ArgsList += @("--cache-dir", $CacheDir) }
if ($SkipValidate) { $ArgsList += "--skip-validate" }

& $Runner @ArgsList
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
