$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$venvPython = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        throw "Python 3.11 is required to build Zimbo."
    }
    $baseVersion = & $pythonCommand.Source -c "import sys; print('%d.%d' % sys.version_info[:2])"
    if ($LASTEXITCODE -ne 0 -or $baseVersion -ne "3.11") {
        throw "Python 3.11 is required to build Zimbo; found Python $baseVersion."
    }
    & $pythonCommand.Source -m venv (Join-Path $root ".venv")
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the local build environment."
    }
}

$venvVersion = & $venvPython -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ($LASTEXITCODE -ne 0 -or $venvVersion -ne "3.11") {
    throw "The local build environment must use Python 3.11; found Python $venvVersion."
}

& $venvPython -m pip install -r (Join-Path $root "requirements-gui.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Could not install the GUI build requirements."
}

& $venvPython -m PyInstaller --noconfirm --clean (Join-Path $root "Zimbo.spec")
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed to build Zimbo."
}

Write-Host "Built: $(Join-Path $root 'dist\Zimbo\Zimbo.exe')"
