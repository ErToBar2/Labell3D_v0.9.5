@echo off
setlocal DisableDelayedExpansion
set "PYTHONDONTWRITEBYTECODE=1"
set "LABELL3D_ENTRY=viewer"
if /I "%~1"=="benchmark-project" set "LABELL3D_ENTRY="
if /I "%~1"=="benchmark-bundle" set "LABELL3D_ENTRY="
if /I "%~1"=="benchmark-export" set "LABELL3D_ENTRY="
if /I "%~1"=="benchmark-pack" set "LABELL3D_ENTRY="
if /I "%~1"=="benchmark-score" set "LABELL3D_ENTRY="
if /I "%~1"=="benchmark-project" (
  echo.
  echo   Labell3D 0.9.5   /   BR-05 surface benchmark
  echo   -------------------------------------------
  echo   Checking the Python environment...
)
if defined LABELL3D_PYTHON goto explicit_environment
set "NUMBA_CACHE_DIR=%~dp0.venv\cache\numba"
if exist "%~dp0.venv\Scripts\python.exe" goto existing_environment
echo First setup requires 64-bit Python 3.12 and internet access.
call "%~dp0Python312.cmd"
if errorlevel 1 goto python_missing
echo Creating the Labell3D environment...
"%BR05_PYTHON%" %BR05_SELECTOR% -I -B -m venv "%~dp0.venv"
if errorlevel 1 (
  echo Python 3.12 was found, but could not create the environment. Check write access and disk space.
  goto failed
)
goto check_install

:existing_environment
"%~dp0.venv\Scripts\python.exe" -I -B -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if errorlevel 1 (
  echo The existing Labell3D .venv is broken or uses the wrong Python version.
  echo Rename the .venv folder next to this launcher and try again.
  goto failed
)
:check_install
call :verify_install >nul 2>nul
if not errorlevel 1 goto run
echo First setup or repair may take several minutes.
echo   [1/3] Updating the Python installer...
"%~dp0.venv\Scripts\python.exe" -I -B -c "import pip,sys,subprocess; args=[sys.executable,'-m','pip','install','--quiet','--upgrade','pip']; args+=(['--use-feature=truststore'] if tuple(map(int,pip.__version__.split('.')[:2]))<(24,2) else []); sys.exit(subprocess.call(args))"
if errorlevel 1 goto failed
echo   [2/3] Installing the required packages...
"%~dp0.venv\Scripts\python.exe" -I -B -m pip install --quiet -r "%~dp0requirements.txt"
if errorlevel 1 goto failed
echo   [3/3] Installing and verifying Labell3D...
"%~dp0.venv\Scripts\python.exe" -I -B -m pip install --quiet --no-deps -e "%~dp0."
if errorlevel 1 goto failed
call :verify_install
if errorlevel 1 goto failed
:run
set "PYTHONPATH=%~dp0code;%PYTHONPATH%"
"%~dp0.venv\Scripts\python.exe" -m labell3d %LABELL3D_ENTRY% %*
if errorlevel 1 goto failed
exit /b 0
:python_missing
if /I "%~1"=="benchmark-project" exit /b 1
if not defined LABELL3D_NO_PAUSE pause
exit /b 1
:failed
if not defined LABELL3D_ENTRY exit /b 1
echo Labell3d could not start. Read the message above and see README.md.
if not defined LABELL3D_NO_PAUSE pause
exit /b 1

:verify_install
rem Isolated Python ignores source-tree metadata exposed through PYTHONPATH.
rem Check runtime imports and dependency versions, not just Labell3d's version.
"%~dp0.venv\Scripts\python.exe" -I -B -c "import sys; from pathlib import Path; from importlib.metadata import version; pins=[line.split('==') for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]; assert version('labell3d') == '0.9.5' and all(version(name) == pin for name,pin in pins); import numpy,PIL,yaml,shapely,cv2,moderngl,glcontext,scipy,numba,psutil,openpyxl" "%~dp0requirements.txt"
if errorlevel 1 exit /b 1
"%~dp0.venv\Scripts\python.exe" -I -B -m pip check
exit /b %ERRORLEVEL%

:explicit_environment
if not exist "%LABELL3D_PYTHON%" (
  echo LABELL3D_PYTHON does not point to an existing Python interpreter.
  goto failed
)
set "PYTHONPATH=%~dp0code;%PYTHONPATH%"
"%LABELL3D_PYTHON%" -B -m labell3d %LABELL3D_ENTRY% %*
exit /b %ERRORLEVEL%
