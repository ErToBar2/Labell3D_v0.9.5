param([Parameter(ValueFromRemainingArguments=$true)][string[]]$ForwardArguments)
$ErrorActionPreference='Stop'
$collection=[System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$application=Join-Path $collection 'Standalone/Labell3D-0.9.5'
$launcher=Join-Path $application 'Start Labell3d.bat'
$snapshot=Join-Path $PSScriptRoot 'project-status.labell3d.json'
if (-not (Test-Path -LiteralPath $snapshot -PathType Leaf)) {
    throw "The saved project is missing: $snapshot. Extract every ZIP part for this bridge into the same collection folder."
}
if (-not (Test-Path -LiteralPath $launcher -PathType Leaf)) {
    throw "Labell3D is not extracted at the expected location: $launcher. Extract Labell3D-0.9.5-part001.zip into '$collection'. The archive already contains Standalone/Labell3D-0.9.5; do not extract it inside another Standalone folder. Keep Standalone beside the BR-01 through BR-05 folders. Then run this launcher again. Python 3.12 and internet access are required for first setup. See the collection README.txt."
}
& $launcher --project $snapshot @ForwardArguments
exit $LASTEXITCODE
