@echo off
setlocal
if not exist "%~dp0Files\Runtime\pythonw.exe" (
  echo Extract the entire ZIP and keep the Files folder next to this launcher.
  pause
  exit /b 1
)
start "" /D "%~dp0." "%~dp0Files\Runtime\pythonw.exe" "%~dp0Files\start_app.py"
