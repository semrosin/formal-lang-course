$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
function Invoke-Checked {
    $exe, $params = $args
    $params = @($params)
    & $exe @params
    if ($LASTEXITCODE -ne 0) { throw "$exe failed ($LASTEXITCODE)" }
}
$uv = ".cache\bootstrap\Scripts\uv.exe"
if (!(Test-Path $uv)) {
    Invoke-Checked python -m venv .cache/bootstrap
    Invoke-Checked .cache/bootstrap/Scripts/python.exe -m pip install uv==0.14.0
}
foreach ($envPath in @('.venv-task5', '.cache/flpq')) {
    $pythonPath = "$envPath/Scripts/python.exe"
    if (!(Test-Path $pythonPath)) { Invoke-Checked $uv venv --python 3.12 $envPath }
    $lock = if ($envPath -eq '.venv-task5') {'requirements'} else {'download'}
    Invoke-Checked $uv pip sync --python $pythonPath "project/task5/$lock.txt"
}
Invoke-Checked .cache/flpq/Scripts/python.exe project/task5/download.py
Invoke-Checked .venv-task5/Scripts/python.exe -m project.task5.data
