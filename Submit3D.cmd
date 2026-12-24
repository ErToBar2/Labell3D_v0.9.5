@echo off
setlocal DisableDelayedExpansion
rem Keep the caller's working directory, including when launched by absolute path.
set "BR05_APP="
for %%D in (
  "%~dp0."
  "%~dp0Labell3D-0.9.5"
  "%~dp0Standalone\Labell3D-0.9.5"
  "%~dp0Standalone\Standalone\Labell3D-0.9.5"
  "%~dp0Labell3D-0.9.5-br05\Standalone\Labell3D-0.9.5"
  "%~dp0Standalone\Labell3D-0.9.5-br05\Standalone\Labell3D-0.9.5"
) do if not defined BR05_APP if exist "%%~fD\Python312.cmd" set "BR05_APP=%%~fD"
if not defined BR05_APP goto incomplete
if not exist "%~dp0Submit3D.py" goto incomplete
call "%BR05_APP%\Python312.cmd"
if errorlevel 1 exit /b 1
"%BR05_PYTHON%" %BR05_SELECTOR% -I -B "%~dp0Submit3D.py" %*
exit /b %ERRORLEVEL%

:incomplete
echo Extract the entire Labell3D benchmark ZIP together, including Submit3D.py and Standalone.
echo You can run Submit3D.cmd by its full path from your workspace.
exit /b 1
