@echo off
rem Called inside the launcher's setlocal DisableDelayedExpansion scope.
rem Return a verified interpreter and optional py selector to the caller.
set "BR05_PYTHON="
set "BR05_SELECTOR="
set "PYLAUNCHER_ALLOW_INSTALL="
set "PYLAUNCHER_ALWAYS_INSTALL="
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
call :detect
if defined BR05_PYTHON exit /b 0

echo.
echo Labell3D needs 64-bit Python 3.12. Other versions can stay installed.
set "BR05_WINGET="
for %%W in (winget.exe) do set "BR05_WINGET=%%~$PATH:W"
if not defined BR05_WINGET (
  echo Windows Package Manager ^(WinGet^) is unavailable.
  goto manual
)
echo WinGet can download Python.Python.3.12 from python.org for this user.
echo This keeps your current PATH and file associations. Internet access is required.
set "BR05_ANSWER="
set /p "BR05_ANSWER=Install 64-bit Python 3.12 now? [y/N] "
rem Delayed expansion treats the reply as data even if it contains shell syntax.
setlocal EnableDelayedExpansion
if /i "!BR05_ANSWER!"=="y" goto approved
if /i "!BR05_ANSWER!"=="yes" goto approved
endlocal
echo Installation skipped.
goto manual

:approved
endlocal
echo Installing Python 3.12 for your Windows account...
"%BR05_WINGET%" install --id Python.Python.3.12 --exact --source winget --scope user --architecture x64 --override "/passive InstallAllUsers=0 PrependPath=0 AppendPath=0 Include_launcher=0 AssociateFiles=0 Include_test=0"
set "BR05_INSTALL_CODE=%ERRORLEVEL%"
call :detect
if defined BR05_PYTHON exit /b 0
echo Could not verify 64-bit Python 3.12 after WinGet finished ^(exit %BR05_INSTALL_CODE%^).

:manual
echo Download the Windows installer ^(64-bit^) from
echo https://www.python.org/downloads/release/python-31210/
echo Install Python 3.12, then run the same command again.
exit /b 1

:detect
rem Check known locations first. The per-user installer works without reopening PowerShell.
for %%P in (
  "%~dp0.venv\Scripts\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python312-64\python.exe"
  "%ProgramFiles%\Python312\python.exe"
) do if exist "%%~P" (
  set "BR05_PYTHON=%%~P"
  call :verify
  if not errorlevel 1 exit /b 0
)
rem Only ask py for 3.12 when it already lists that runtime.
for %%P in (py.exe) do set "BR05_PYTHON=%%~$PATH:P"
if defined BR05_PYTHON (
  "%BR05_PYTHON%" -0p 2>nul | "%SystemRoot%\System32\findstr.exe" /L /C:"3.12" >nul
  if not errorlevel 1 (
    set "BR05_SELECTOR=-3.12"
    call :verify
    if not errorlevel 1 exit /b 0
    set "BR05_SELECTOR="
  )
)
rem Skip the Microsoft Store placeholder. Do not execute files from the workspace.
for %%P in (python3.12.exe python.exe) do if not "%%~$PATH:P"=="" if /i not "%%~$PATH:P"=="%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe" (
  set "BR05_PYTHON=%%~$PATH:P"
  call :verify
  if not errorlevel 1 exit /b 0
)
set "BR05_PYTHON="
exit /b 1

:verify
"%BR05_PYTHON%" %BR05_SELECTOR% -I -B -c "import sys, venv; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32 else 1)" >nul 2>nul
exit /b %ERRORLEVEL%
