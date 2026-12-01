@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
if defined LABELL3D_PYTHON goto explicit_environment
if exist "%~dp0..\Environments\labell3d\Scripts\python.exe" goto shared_environment
set "NUMBA_CACHE_DIR=%~dp0.venv\cache\numba"
if exist ".venv\Scripts\python.exe" goto check_install
echo Setting up Labell3d. Python 3.12 and internet access are required for first setup.
where py >nul 2>nul
if not errorlevel 1 (
  py -3.12 -m venv ".venv"
) else (
  python -c "import sys; assert sys.version_info[:2] == (3,12), 'Python 3.12 is required'"
  if errorlevel 1 goto python_missing
  python -m venv ".venv"
)
if errorlevel 1 goto python_missing
:check_install
call :verify_install >nul 2>nul
if not errorlevel 1 goto run
echo Installing or repairing the shared Labell3d dependencies...
".venv\Scripts\python.exe" -I -B -c "import pip,sys,subprocess; args=[sys.executable,'-m','pip','install','--upgrade','pip']; args+=(['--use-feature=truststore'] if tuple(map(int,pip.__version__.split('.')[:2]))<(24,2) else []); sys.exit(subprocess.call(args))"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -I -B -m pip install -r "%~dp0requirements-release-lock.txt"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -I -B -m pip install --no-deps -e .
if errorlevel 1 goto failed
call :verify_install
if errorlevel 1 goto failed
:run
set "PYTHONPATH=%~dp0code;%PYTHONPATH%"
".venv\Scripts\python.exe" -m labell3d viewer %*
if errorlevel 1 goto failed
exit /b 0
:python_missing
echo Install Python 3.12 from python.org, then start this file again.
if not defined LABELL3D_NO_PAUSE pause
exit /b 1
:failed
echo Labell3d could not start. Read the message above and see README.md.
if not defined LABELL3D_NO_PAUSE pause
exit /b 1

:verify_install
rem Isolated Python ignores source-tree metadata exposed through PYTHONPATH.
rem Check runtime imports and dependency versions, not just Labell3d's version.
".venv\Scripts\python.exe" -I -B -c "from importlib.metadata import version; assert version('labell3d') == '0.9.5'; import numpy,PIL,yaml,shapely,cv2,moderngl,glcontext,scipy,numba,psutil,openpyxl"
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -I -B -m pip check
exit /b %ERRORLEVEL%

:shared_environment
set "PYTHONPATH=%~dp0code;%PYTHONPATH%"
"%~dp0..\Environments\labell3d\Scripts\python.exe" -B -m labell3d viewer %*
exit /b %ERRORLEVEL%

:explicit_environment
if not exist "%LABELL3D_PYTHON%" (
  echo LABELL3D_PYTHON does not point to an existing Python interpreter.
  goto failed
)
set "PYTHONPATH=%~dp0code;%PYTHONPATH%"
"%LABELL3D_PYTHON%" -B -m labell3d viewer %*
exit /b %ERRORLEVEL%
