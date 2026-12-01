@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0Open BR-05_Labell3D.ps1" %*
set "LABELL3D_EXIT=%ERRORLEVEL%"
if not "%LABELL3D_EXIT%"=="0" if not defined LABELL3D_NO_PAUSE pause
exit /b %LABELL3D_EXIT%
