@echo off
if exist "%~dp0..\..\..\Environments\labell3d\Scripts\python.exe" (
 "%~dp0..\..\..\Environments\labell3d\Scripts\python.exe" "%~dp0Start-Labell3d.py" %*
 exit /b
)
if exist "%~dp0..\..\.venv\Scripts\python.exe" (
 "%~dp0..\..\.venv\Scripts\python.exe" "%~dp0Start-Labell3d.py" %*
) else (
 python "%~dp0Start-Labell3d.py" %*
)
