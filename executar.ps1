param(
    [ValidateSet('prepare','train','llm','analyze','report','slides','all','predict','audit','test')]
    [string]$Etapa = 'all',
    [string]$Texto = ''
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$rnaPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $rnaPython)) {
    throw 'Ambiente ausente. Execute .\preparar_ambiente.ps1 antes.'
}
if ($Etapa -eq 'test') {
    & $rnaPython -m pytest tests -q
} elseif ($Etapa -eq 'predict') {
    & $rnaPython run.py predict --text $Texto
} else {
    & $rnaPython run.py $Etapa
}
if ($LASTEXITCODE -ne 0) { throw "A etapa $Etapa encerrou com codigo $LASTEXITCODE" }
