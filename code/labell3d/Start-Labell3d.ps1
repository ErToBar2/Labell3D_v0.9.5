param([int]$Port = 0, [switch]$NoBrowser, [string]$Project = '')
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path (Split-Path $PSScriptRoot)
$taskPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath (Join-Path (Split-Path $taskRoot) 'Environments\labell3d\Scripts\python.exe')) {
    $taskPython = Join-Path (Split-Path $taskRoot) 'Environments\labell3d\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $taskPython)) { $taskPython = 'python' }
$taskArguments = @((Join-Path $PSScriptRoot 'Start-Labell3d.py'), '--port', $Port)
if ($NoBrowser) { $taskArguments += '--no-browser' }
if ($Project) { $taskArguments += @('--project', $Project) }
& $taskPython @taskArguments
exit $LASTEXITCODE
