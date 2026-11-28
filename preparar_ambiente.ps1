param([string]$PythonPath = '')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$rnaPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $rnaPython)) {
    if ($PythonPath) {
        & $PythonPath -m venv .venv
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.12 -m venv .venv
    } else {
        python -m venv .venv
    }
    if ($LASTEXITCODE -ne 0) { throw 'Instale Python 3.12 ou informe -PythonPath com o caminho do executavel.' }
}
& $rnaPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Falha na instalacao das bibliotecas.' }
& $rnaPython scripts/bootstrap_assets.py
if ($LASTEXITCODE -ne 0) { throw 'Falha no download dos dados/modelo. Confira sua conexao.' }
Write-Output 'Ambiente pronto. Execute .\executar.ps1'
