"""Project-local Windows entry points, independent of dataset export.

Keep paths in UTF-8 JSON rather than embedding them in cmd.exe source. This
preserves Unicode paths and the interpreter/dependency environment of headless
runs, including projects and application code on different drives.
"""
from pathlib import Path
import os
import subprocess
import sys
from urllib.parse import urlsplit

from project import atomic_json, read_json, within


POWERSHELL = r'''param(
    [ValidateSet('viewer', 'review')][string]$Mode = 'viewer',
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$ForwardArguments
)
$ErrorActionPreference = 'Stop'
try {
    $runtime = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'launcher-runtime.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    function Resolve-LauncherPath([string]$Value) {
        if ([System.IO.Path]::IsPathRooted($Value)) { return $Value }
        return [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot $Value))
    }
    $publication = Join-Path $PSScriptRoot 'project-status.labell3d.json'
    if ($runtime.application) {
        $application = Resolve-LauncherPath $runtime.application
        $starter = Join-Path $application 'Start Labell3d.bat'
        if (-not (Test-Path -LiteralPath $starter -PathType Leaf)) {
            throw 'Extract the shared Standalone/Labell3D-0.9.5 archive beside UBID-ER-3D before opening a bridge.'
        }
        if (-not (Test-Path -LiteralPath $publication -PathType Leaf)) {
            throw 'The bridge publication snapshot is missing. Extract all ZIP parts into the same directory.'
        }
        & $starter --project $publication @ForwardArguments
        exit $LASTEXITCODE
    }
    $code = Resolve-LauncherPath $runtime.code
    if ($env:LABELL3D_HOME) { $code = Join-Path $env:LABELL3D_HOME 'code' }
    if (-not (Test-Path -LiteralPath (Join-Path $code 'labell3d') -PathType Container)) {
        throw 'Labell3d code was moved. Set LABELL3D_HOME to the application folder and try again.'
    }
    $candidates = @($env:LABELL3D_PYTHON, (Resolve-LauncherPath $runtime.python),
                    (Join-Path (Split-Path $code) '.venv\Scripts\python.exe'), 'python')
    $python = $null
    foreach ($candidate in $candidates) {
        if (-not $candidate) { continue }
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { $python = $candidate; break }
        $command = Get-Command -Name $candidate -CommandType Application -ErrorAction SilentlyContinue
        if ($command) { $python = $command.Source; break }
    }
    if (-not $python) { throw 'Python is unavailable. Set LABELL3D_PYTHON to the installed environment.' }
    $paths = @($code)
    foreach ($entry in $runtime.pythonPath) {
        $resolved = Resolve-LauncherPath $entry
        if (Test-Path -LiteralPath $resolved -PathType Container) { $paths += $resolved }
    }
    if ($env:PYTHONPATH) { $paths += $env:PYTHONPATH }
    $env:PYTHONPATH = ($paths | Select-Object -Unique) -join [System.IO.Path]::PathSeparator
    $env:PYTHONUTF8 = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    $project = $PSScriptRoot
    $publication = Join-Path $PSScriptRoot 'project-status.labell3d.json'
    if (Test-Path -LiteralPath $publication -PathType Leaf) { $project = $publication; $Mode = 'viewer' }
    & $python -X utf8 -m labell3d $Mode --project $project @ForwardArguments
    exit $LASTEXITCODE
} catch {
    Write-Error $_ -ErrorAction Continue
    exit 1
}
'''


def _path_from(root, path):
    path = Path(path).resolve()
    try:
        return os.path.relpath(path, root)
    except ValueError:  # Separate Windows drives have no relative path.
        return str(path)


def write_project_launchers(root):
    root = Path(root).resolve()
    if (root / 'project-status.labell3d.json').is_file() and not (root / 'project.labell3d.json').exists():
        return write_publication_launchers(root)
    code = Path(__file__).resolve().parents[2]
    paths = list(dict.fromkeys(str(Path(p).resolve()) for p in
                              os.environ.get('PYTHONPATH', '').split(os.pathsep) if p))
    paths = [p for p in paths if Path(p) != code]
    atomic_json(root / 'launcher-runtime.json', dict(
        schema='labell3d.launcher-runtime.v1', code=_path_from(root, code),
        python=_path_from(root, sys.executable),
        pythonPath=[_path_from(root, p) for p in paths]))
    _write_entry_points(root)


def write_publication_launchers(root):
    """Publication layout: one shared app beside the UBID-ER-3D collection."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / 'launcher-runtime.json', dict(
        schema='labell3d.launcher-runtime.v1',
        application='../../../Standalone/Labell3D-0.9.5'))
    _write_entry_points(root)


def _write_entry_points(root):
    (root / 'Open Labell3d.ps1').write_text(POWERSHELL, encoding='utf-8', newline='\r\n')
    for name, mode in [('Open Labell3d.bat', 'viewer'), ('Open Reviewer.bat', 'review'),
                       ('Open Labell3d.cmd', 'viewer')]:
        text = ('@echo off\nsetlocal\n'
                'powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass '
                '-File "%~dp0Open Labell3d.ps1" -Mode ' + mode + ' %*\n'
                'set "LABELL3D_EXIT=%ERRORLEVEL%"\n'
                'if not "%LABELL3D_EXIT%"=="0" if not defined LABELL3D_NO_PAUSE pause\n'
                'exit /b %LABELL3D_EXIT%\n')
        (root / name).write_text(text, encoding='ascii', newline='\r\n')


def reviewer_command(project, port=0, no_browser=False):
    """Open the latest completed processing result in its appropriate reviewer."""
    app = Path(__file__).resolve().parents[1]
    if getattr(project,'publication',False):
        return [sys.executable,str(app/'local/server.py'),'--project',str(project.file),'--port',str(port)]+(['--no-browser'] if no_browser else [])
    jobs = []
    for result_path in (project.root / 'jobs').glob('*/result.json'):
        status = result_path.parent / 'status.json'
        if not status.is_file() or read_json(status).get('status') != 'complete':
            continue
        result = read_json(result_path)
        spec = result_path.parent / 'job.json'
        operation = read_json(spec).get('operation') if spec.is_file() else None
        if result.get('parentJob') or operation in ('dataset', 'dataset-delivery', 'publication-dataset'):
            continue
        if result.get('prediction3d') or result.get('runs'):
            jobs.append((result_path.parent.name, result))
    job_name, result = max(jobs, default=('', {}), key=lambda item: item[0])
    if result.get('prediction3d'):
        command = prediction_review_command(project, job_name, result, port)
    else:
        command = [sys.executable, str(app / 'local/server.py'), '--project', str(project.root), '--port', str(port)]
    if no_browser:
        command.append('--no-browser')
    return command

def prediction_review_command(project, job_name, result, port=0):
    review = (project.root / result['prediction3d']['review']).resolve()
    if not within(review, project.root) or not review.is_file():
        raise ValueError('The completed prediction review file is missing from this project.')
    return [sys.executable, '-m', 'labell3d.prediction_viewer', '--project', str(project.root),
            '--job', job_name, '--port', str(port)]


def open_prediction_review(project, job):
    """Prepare the selected run in its own viewer process and return its ready URL."""
    from loopback import project_key, read_service_status
    if read_json(job / 'status.json').get('status') != 'complete':
        raise ValueError('Finish prediction processing before opening its 3D review.')
    result = read_json(job / 'result.json')
    if not result.get('prediction3d'):
        raise ValueError('Choose a completed 3D prediction run.')
    command = prediction_review_command(project, job.name, result) + ['--no-browser']
    code = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (code, os.environ.get('PYTHONPATH')))),
               PYTHONIOENCODING='utf-8')
    log_path = job / 'prediction-viewer.log'
    with log_path.open('a', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, env=env,
                                   text=True, encoding='utf-8', errors='replace',
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        with process.stdout as output:
            for line in output:
                if line.startswith('http://127.0.0.1:'):
                    url = line.strip()
                    status = read_service_status(urlsplit(url).port, '/api/v3/status', timeout=10)
                    if status.get('job') == job.name and status.get('project_key') == project_key(project.root):
                        return url
                    raise ValueError('The prediction viewer opened a different project or run.')
                log.write(line)
        process.wait()
    raise ValueError(f'The prediction viewer could not start. See {log_path}.')
